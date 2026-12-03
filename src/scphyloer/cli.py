from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import anndata as ad
import numpy as np
import torch
import yaml
from scipy import sparse

from .api import _node_ids_from_parent_map, _parent_map_from_uns
from .defaults import DEFAULT_MODEL
from .lineage import validate_parent_map
from .model import ScPhyloERModel, _normalize_mask_node_mode
from .topology_forced import BaseTopologyForcedModel


def load_model_config(path):
    cfg = {} if path is None else yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict) or set(cfg) - {"model"}:
        raise ValueError("Config must contain only a 'model' mapping.")
    model = cfg.get("model", {})
    if not isinstance(model, dict):
        raise ValueError("'model' must be a mapping.")
    _normalize_mask_node_mode(model)
    allowed = {"kl_weight"}
    for cls in (ScPhyloERModel, BaseTopologyForcedModel):
        allowed.update(k for k, p in inspect.signature(cls.__init__).parameters.items()
                       if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and k != "self")
    unknown = set(model) - allowed
    if unknown:
        raise ValueError(f"Unrecognized or inactive model parameters: {sorted(unknown)}")
    return {**DEFAULT_MODEL, **model}


def main(argv=None):
    p = argparse.ArgumentParser(description="Fit scPhyloER to a native expression AnnData file.")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, help="Optional YAML file with model overrides.")
    p.add_argument("--node-key", default="node_id")
    p.add_argument("--parents", type=Path, help="Explicit child-to-parent JSON, or use adata.uns parent map.")
    p.add_argument("--layer", help="Read a counts layer instead of .X.")
    p.add_argument("--time-key", help="Explicit numeric time covariate; absent means all-zero time.")
    p.add_argument("--group-key", help="Optional grouping used to build detection masks.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, help="Override the config, e.g. 2 for a smoke fit.")
    p.add_argument("--device", choices=["cpu", "cuda"])
    a = p.parse_args(argv)
    sidecar = a.output.with_suffix(".run.json")
    if a.output.exists() or sidecar.exists():
        p.error("Output or run record exists; use a new output path.")
    cfg = load_model_config(a.config)
    cfg["seed"] = a.seed
    if a.epochs is not None:
        cfg["epochs"] = a.epochs
    if cfg["epochs"] <= 0:
        p.error("epochs must be positive")
    if a.device is not None:
        cfg["device"] = a.device
    data = ad.read_h5ad(a.input)
    matrix = data.X if a.layer is None else data.layers[a.layer]
    x = np.asarray(matrix.toarray() if sparse.issparse(matrix) else matrix, np.float32)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all() or np.any(x < 0):
        p.error("Expression must be a finite, nonnegative, nonempty cell-by-gene matrix.")
    if a.node_key not in data.obs or data.obs[a.node_key].isna().any():
        p.error("Every cell needs a nonmissing lineage node ID.")
    nodes = data.obs[a.node_key].astype(str).to_numpy()
    parents = (json.loads(a.parents.read_text()) if a.parents is not None
               else _parent_map_from_uns(data.uns, a.node_key))
    parents = validate_parent_map(nodes, parents)
    node_ids, lookup = _node_ids_from_parent_map(nodes, parents)
    time = None if a.time_key is None else data.obs[a.time_key].to_numpy(dtype=np.float32)
    if time is not None and not np.isfinite(time).all():
        p.error("The time covariate must be numeric and finite.")
    groups = None
    if a.group_key is not None:
        if data.obs[a.group_key].isna().any():
            p.error("Group labels contain missing values.")
        groups = data.obs[a.group_key].astype(str).to_numpy()
    model = ScPhyloERModel(**cfg)
    model.fit(x, time=time, edge_transport_node_ids=node_ids,
              parent_lookup=lookup, group_labels=groups)
    y = np.asarray(model.denoised_, np.float32)
    if y.shape != x.shape or not np.isfinite(y).all() or np.any(y < 0):
        raise RuntimeError("scPhyloER produced an invalid output.")
    data.X = y
    condition = model.get_latent("shared")
    if condition is not None:
        data.obsm["X_scphyloer_tree_condition"] = condition
    record = {"method": "scPhyloER", "model": cfg, "shape": list(x.shape),
              "node_key": a.node_key, "time_key": a.time_key, "group_key": a.group_key,
              "layer": a.layer, "external_mask_fraction": 0,
              "torch_version": torch.__version__, "training_summary": model.training_summary_}
    data.uns["scphyloer_run_json"] = json.dumps(record, sort_keys=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(a.output)
    sidecar.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved {a.output} ({x.shape[0]} cells, {x.shape[1]} genes)")


if __name__ == "__main__":
    main()
