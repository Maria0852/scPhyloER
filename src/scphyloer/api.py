from __future__ import annotations

import contextlib
import io
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from scipy import sparse

from .model import ScPhyloERModel


def denoise(
    adata,
    lineage_tree_key: str = "node_id",
    group_key: str | None = None,
    copy: bool = True,
    epochs: int = 100,
    seed: int = 0,
    *,
    device: str | None = None,
):
    """Recover expression with scPhyloER.

    Supply a child-to-parent map in adata.uns. The convenience interface can
    use numeric time columns from adata.obs and an explicit group_key.

    The returned AnnData stores nonnegative, count-like expression in .X,
    the static lineage condition in .obsm["X_scphyloer_tree_condition"], and
    settings and mask diagnostics in .uns["scphyloer"]. Set device="cpu" to
    fit on CPU or leave device=None for automatic selection.
    """

    if lineage_tree_key not in adata.obs:
        raise KeyError(f"adata.obs[{lineage_tree_key!r}] is required for scPhyloER lineage denoising.")
    if group_key is not None and group_key not in adata.obs:
        raise KeyError(f"adata.obs[{group_key!r}] is required when group_key is provided.")

    target = adata.copy() if copy else adata
    counts = _to_dense_float32(target.X)
    node_labels = _obs_to_string_array(target.obs[lineage_tree_key], expected_size=target.n_obs)
    node_ids, parent_lookup = _build_node_ids_and_parent_lookup(target, node_labels, lineage_tree_key=lineage_tree_key)
    time_values = _infer_time_values(target)
    group_labels = (
        _obs_to_string_array(target.obs[group_key], expected_size=target.n_obs)
        if group_key is not None
        else None
    )

    model = ScPhyloERModel(
        hidden_dim=256,
        latent_dim=16,
        tree_condition_dim=32,
        tree_message_layers=2,
        epochs=int(epochs),
        lr=2e-4,
        weight_decay=1e-4,
        batch_size=512,
        observed_nonzero_weight=1.0,
        observed_zero_weight=0.02,
        internal_mask_weight=3.0,
        self_mask_fraction=0.35,
        tree_smoothness_weight=0.1,
        positive_recovery_weight=1.0,
        zero_preservation_weight=0.5,
        technical_dropout_weight=0.0,
        boundary_preservation_weight=0.5,
        group_detection_low_threshold=0.05,
        node_detection_low_threshold=0.05,
        dropout_detection_high_threshold=0.25,
        boundary_marker_top_k=25,
        zero_margin=0.15,
        seed=int(seed),
        device=device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"),
    )

    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(
            counts,
            clone_labels=node_labels,
            time=time_values,
            edge_transport_node_ids=node_ids,
            parent_lookup=parent_lookup,
            group_labels=group_labels,
        )

    denoised = np.asarray(model.denoised_, dtype=np.float32)
    target.X = np.clip(denoised, a_min=0.0, a_max=None)
    target.uns["scphyloer"] = {
        "method": "scPhyloER",
        "technical_name": "zero-aware TMP-VAE",
        "lineage_tree_key": lineage_tree_key,
        "group_key": group_key,
        "epochs": int(epochs),
        "seed": int(seed),
        "mask_diagnostics": dict(model.training_summary_),
    }
    latent = model.get_latent("shared")
    if latent is not None:
        target.obsm["X_scphyloer_tree_condition"] = np.asarray(latent, dtype=np.float32)
    return target


def _to_dense_float32(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    counts = np.asarray(matrix, dtype=np.float32)
    if counts.ndim != 2:
        raise ValueError("adata.X must be a 2D cell-by-gene matrix.")
    return np.clip(counts, a_min=0.0, a_max=None)


def _obs_to_string_array(values: Any, expected_size: int) -> np.ndarray:
    array = np.asarray(values.astype(str) if hasattr(values, "astype") else values, dtype=object).reshape(-1)
    if array.shape[0] != expected_size:
        raise ValueError("lineage tree obs vector length does not match adata.n_obs.")
    cleaned = np.asarray([str(value).strip() for value in array], dtype=object)
    missing = np.asarray([value == "" or value.lower() in {"nan", "none", "<na>"} for value in cleaned], dtype=bool)
    if np.any(missing):
        raise ValueError(f"{int(missing.sum())} cells have missing lineage tree ids.")
    return cleaned


def _infer_time_values(adata) -> np.ndarray | None:
    for key in ("dev_time", "developmental_time", "time_point", "time", "pseudotime"):
        if key not in adata.obs:
            continue
        values = adata.obs[key]
        try:
            return values.to_numpy(dtype=np.float32)
        except (TypeError, ValueError):
            continue
    return None


def _build_node_ids_and_parent_lookup(adata, cell_nodes: np.ndarray, lineage_tree_key: str) -> tuple[np.ndarray, np.ndarray]:
    parent_map = _parent_map_from_uns(adata.uns, lineage_tree_key=lineage_tree_key)
    if parent_map:
        return _node_ids_from_parent_map(cell_nodes, parent_map)
    return _node_ids_from_prefixes(cell_nodes)


def _parent_map_from_uns(uns: Mapping[str, Any], lineage_tree_key: str) -> dict[str, str]:
    candidate_keys = (
        f"{lineage_tree_key}_parent_map",
        f"{lineage_tree_key}_parents",
        "parent_map",
        "lineage_parent_map",
        "tree_parent_map",
    )
    for key in candidate_keys:
        value = uns.get(key)
        if isinstance(value, Mapping):
            return {str(child): str(parent) for child, parent in value.items()}

    lookup_keys = (
        f"{lineage_tree_key}_parent_lookup",
        "parent_lookup",
        "lineage_parent_lookup",
        "tree_parent_lookup",
    )
    node_keys = (f"{lineage_tree_key}_nodes", "tree_nodes", "lineage_nodes", "nodes")
    nodes = None
    for key in node_keys:
        if key in uns:
            nodes = np.asarray(uns[key], dtype=object).astype(str)
            break
    if nodes is None:
        return {}
    for key in lookup_keys:
        if key not in uns:
            continue
        lookup = np.asarray(uns[key]).reshape(-1)
        if lookup.shape[0] != nodes.shape[0]:
            continue
        parent_map: dict[str, str] = {}
        for idx, node in enumerate(nodes.tolist()):
            parent_value = lookup[idx]
            if np.issubdtype(np.asarray(parent_value).dtype, np.integer):
                parent_idx = int(parent_value)
                parent_map[str(node)] = str(nodes[parent_idx]) if 0 <= parent_idx < nodes.shape[0] else str(node)
            else:
                parent_map[str(node)] = str(parent_value)
        return parent_map
    return {}


def _node_ids_from_parent_map(cell_nodes: np.ndarray, parent_map: Mapping[str, str]) -> tuple[np.ndarray, np.ndarray]:
    all_nodes = set(str(node) for node in cell_nodes.tolist())
    all_nodes.update(str(node) for node in parent_map.keys())
    all_nodes.update(str(node) for node in parent_map.values())
    nodes = np.asarray(sorted(all_nodes), dtype=object)
    node_to_index = {node: idx for idx, node in enumerate(nodes.tolist())}
    parent_lookup = np.arange(nodes.shape[0], dtype=np.int64)
    for child, parent in parent_map.items():
        child_idx = node_to_index.get(str(child))
        parent_idx = node_to_index.get(str(parent))
        if child_idx is not None and parent_idx is not None:
            parent_lookup[child_idx] = parent_idx
    node_ids = np.asarray([node_to_index[str(node)] for node in cell_nodes.tolist()], dtype=np.int64)
    return node_ids, parent_lookup


def _node_ids_from_prefixes(cell_nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nodes = np.asarray(sorted(set(str(node) for node in cell_nodes.tolist())), dtype=object)
    node_to_index = {node: idx for idx, node in enumerate(nodes.tolist())}
    parent_lookup = np.arange(nodes.shape[0], dtype=np.int64)
    for idx, node in enumerate(nodes.tolist()):
        for prefix_length in range(len(node) - 1, 0, -1):
            parent_idx = node_to_index.get(node[:prefix_length])
            if parent_idx is not None:
                parent_lookup[idx] = parent_idx
                break
    node_ids = np.asarray([node_to_index[str(node)] for node in cell_nodes.tolist()], dtype=np.int64)
    return node_ids, parent_lookup
