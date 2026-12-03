from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .topology_forced import BaseTopologyForcedModel, MLP


def _normalize_mask_node_mode(config: dict[str, Any]) -> None:
    """Accept the key used by frozen configurations and data bundles."""
    legacy_key = "biozero_mask_node_mode"
    if legacy_key in config:
        mode = config.pop(legacy_key)
        if "mask_node_mode" in config and str(config["mask_node_mode"]).lower() != str(mode).lower():
            raise ValueError("Conflicting values for mask_node_mode.")
        config.setdefault("mask_node_mode", mode)
    if "mask_node_mode" in config and str(config["mask_node_mode"]).lower() not in {"tree", "off"}:
        raise ValueError("mask_node_mode must be 'tree' or 'off'.")


@dataclass
class ScPhyloERMasks:
    biological_zero: np.ndarray
    technical_dropout_candidate: np.ndarray
    dropout_target: np.ndarray
    boundary_zero: np.ndarray


class ScPhyloERModel(BaseTopologyForcedModel):
    """scPhyloER: zero-aware TMP-VAE for lineage-aware denoising.

    scPhyloER is the paper-facing method built on the TMP-VAE topology
    conditioner. It preserves the production LineageConditionedModel defaults
    while adding biological-zero and boundary-zero constraints for a single
    denoised expression output. Mean-target technical-dropout recovery is off
    by default; an explicit nonzero weight supports historical V1 experiments.
    """

    summary_prefix = "scphyloer_tmpvae"

    def __init__(
        self,
        *args: Any,
        positive_recovery_weight: float = 1.0,
        zero_preservation_weight: float = 1.0,
        technical_dropout_weight: float = 0.0,
        boundary_preservation_weight: float = 0.5,
        group_detection_low_threshold: float = 0.05,
        node_detection_low_threshold: float = 0.05,
        dropout_detection_high_threshold: float = 0.25,
        boundary_marker_top_k: int = 25,
        zero_margin: float = 0.15,
        tree_condition_mode: str = "hard",
        tree_condition_alpha: float = 1.0,
        tree_condition_gate_init: float = 0.0,
        tree_condition_gate_l1_weight: float = 0.0,
        tree_condition_seed_reset: bool = False,
        mask_node_mode: str | None = None,
        **kwargs: Any,
    ) -> None:
        if mask_node_mode is not None:
            kwargs["mask_node_mode"] = mask_node_mode
        _normalize_mask_node_mode(kwargs)
        self.mask_node_mode = str(kwargs.pop("mask_node_mode", "tree")).lower()
        super().__init__(*args, **kwargs)
        self.positive_recovery_weight = float(positive_recovery_weight)
        self.zero_preservation_weight = float(zero_preservation_weight)
        self.technical_dropout_weight = float(technical_dropout_weight)
        self.boundary_preservation_weight = float(boundary_preservation_weight)
        self.group_detection_low_threshold = float(group_detection_low_threshold)
        self.node_detection_low_threshold = float(node_detection_low_threshold)
        self.dropout_detection_high_threshold = float(dropout_detection_high_threshold)
        self.boundary_marker_top_k = int(boundary_marker_top_k)
        self.zero_margin = float(zero_margin)
        self.tree_condition_mode = str(tree_condition_mode).lower()
        valid_tree_condition_modes = {
            "hard",
            "scaled",
            "residual",
            "learned_gate",
            "global_token",
            "self_loop",
            "node_id",
            "global_pool",
        }
        if self.tree_condition_mode not in valid_tree_condition_modes:
            raise ValueError(
                "tree_condition_mode must be one of: "
                + ", ".join(sorted(valid_tree_condition_modes))
            )
        self.tree_condition_alpha = float(tree_condition_alpha)
        if not 0.0 <= self.tree_condition_alpha <= 1.0:
            raise ValueError("tree_condition_alpha must be in [0, 1].")
        self.tree_condition_gate_init = float(tree_condition_gate_init)
        self.tree_condition_gate_l1_weight = float(tree_condition_gate_l1_weight)
        self.tree_condition_seed_reset = bool(tree_condition_seed_reset)
        self.tree_condition_gate_logit_: torch.nn.Parameter | None = None

    def fit(
        self,
        X,
        clone_labels=None,
        time=None,
        masked_entry_mask: np.ndarray | None = None,
        edge_transport_node_ids: np.ndarray | None = None,
        parent_lookup: np.ndarray | None = None,
        group_labels: np.ndarray | None = None,
        **_: object,
    ):
        del clone_labels
        self._set_seed()
        prepared = self._prepare(X, time, masked_entry_mask, edge_transport_node_ids)
        n_cells, n_genes = prepared.counts.shape
        self.n_genes_ = n_genes
        self.gene_mean_ = prepared.target.mean(axis=0, keepdims=True).astype(np.float32)
        self.gene_std_ = np.clip(prepared.target.std(axis=0, keepdims=True), 0.1, None).astype(np.float32)
        bio_masks = self._build_masks(
            counts=prepared.counts,
            log_target=prepared.target,
            group_labels=group_labels,
            node_ids=prepared.node_ids if self.mask_node_mode == "tree" else None,
        )
        if prepared.heldout_mask is not None:
            heldout = np.asarray(prepared.heldout_mask, dtype=bool)
            bio_masks.biological_zero[heldout] = False
            bio_masks.technical_dropout_candidate[heldout] = False
            bio_masks.boundary_zero[heldout] = False
        prepared.target[:] = ((prepared.target - self.gene_mean_) / self.gene_std_).astype(np.float32)
        self._build_networks(n_genes=n_genes, parent_lookup=parent_lookup, node_ids=prepared.node_ids)

        optimizer = torch.optim.AdamW(list(self.parameters_()), lr=self.lr, weight_decay=self.weight_decay)
        amp_enabled = self.use_amp and self.device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        target = torch.as_tensor(prepared.target, dtype=torch.float32, device=self.device)
        observed = torch.as_tensor(prepared.observed_mask, dtype=torch.bool, device=self.device)
        heldout = torch.as_tensor(prepared.heldout_mask, dtype=torch.bool, device=self.device) if prepared.heldout_mask is not None else None
        biological_zero = torch.as_tensor(bio_masks.biological_zero, dtype=torch.bool, device=self.device)
        boundary_zero = torch.as_tensor(bio_masks.boundary_zero, dtype=torch.bool, device=self.device)
        technical_dropout = dropout_target = None
        if self.technical_dropout_weight != 0.0:
            technical_dropout = torch.as_tensor(bio_masks.technical_dropout_candidate, dtype=torch.bool, device=self.device)
            standardized_dropout_target = ((bio_masks.dropout_target - self.gene_mean_) / self.gene_std_).astype(np.float32)
            dropout_target = torch.as_tensor(standardized_dropout_target, dtype=torch.float32, device=self.device)
        time_tensor = torch.as_tensor(prepared.time[:, None], dtype=torch.float32, device=self.device)
        library_log = self._standardized_library_log(prepared.library_size)
        node_tensor = torch.as_tensor(prepared.node_ids, dtype=torch.long, device=self.device) if prepared.node_ids is not None else None
        zero_value = torch.as_tensor(((0.0 - self.gene_mean_) / self.gene_std_).astype(np.float32), dtype=torch.float32, device=self.device)
        train_indices = self._training_indices(n_cells)

        final_loss = float("nan")
        final_terms: dict[str, float] = {}
        for _epoch in range(self.epochs):
            self.train_mode()
            for batch_np in self._iter_batches(train_indices):
                batch = torch.as_tensor(batch_np, dtype=torch.long, device=self.device)
                target_batch = target.index_select(0, batch)
                obs = observed.index_select(0, batch)
                internal_mask = (torch.rand_like(target_batch) < self.self_mask_fraction) & obs
                condition = torch.where(internal_mask, zero_value.expand_as(target_batch), target_batch)
                condition_obs = obs & ~internal_mask
                weights = torch.where(
                    obs,
                    torch.full_like(target_batch, self.observed_nonzero_weight),
                    torch.full_like(target_batch, self.observed_zero_weight),
                )
                weights = torch.where(
                    internal_mask,
                    torch.full_like(target_batch, self.internal_mask_weight * self.positive_recovery_weight),
                    weights,
                )
                if heldout is not None:
                    weights = torch.where(heldout.index_select(0, batch), torch.zeros_like(weights), weights)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    pred, aux = self._predict_batch(
                        condition=condition,
                        observed_mask=condition_obs,
                        target=target_batch,
                        time=time_tensor.index_select(0, batch),
                        library_log=library_log.index_select(0, batch),
                        node_ids=node_tensor.index_select(0, batch) if node_tensor is not None else None,
                    )
                    recon = ((pred - target_batch) ** 2 * weights).sum() / weights.sum().clamp_min(1.0)
                    bz = biological_zero.index_select(0, batch)
                    boundary = boundary_zero.index_select(0, batch)
                    zero_loss = self._zero_preservation_loss(pred, zero_value, bz)
                    technical_loss = pred.new_zeros(())
                    if technical_dropout is not None and dropout_target is not None:
                        tech = technical_dropout.index_select(0, batch)
                        dt = dropout_target.index_select(0, batch)
                        technical_loss = self._masked_mse(pred, dt, tech)
                    boundary_loss = self._zero_preservation_loss(pred, zero_value, boundary)
                    loss = recon + self.zero_preservation_weight * zero_loss
                    if self.technical_dropout_weight != 0.0:
                        loss = loss + self.technical_dropout_weight * technical_loss
                    loss = (
                        loss
                        + self.boundary_preservation_weight * boundary_loss
                        + self._auxiliary_loss(aux)
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                final_loss = float(loss.detach().cpu().item())
                final_terms = {
                    "reconstruction": float(recon.detach().cpu().item()),
                    "zero_preservation": float(zero_loss.detach().cpu().item()),
                    "technical_dropout": float(technical_loss.detach().cpu().item()),
                    "boundary_preservation": float(boundary_loss.detach().cpu().item()),
                }

        self.fitted_ = True
        self.masks_ = bio_masks
        self.denoised_ = self.denoise(prepared.counts, time=prepared.time, edge_transport_node_ids=prepared.node_ids)
        self.recon_mean_ = self.denoised_.astype(np.float32, copy=True)
        self.tree_condition_latent_ = self._tree_condition_numpy(prepared.node_ids)
        self.training_summary_ = self._build_training_summary(final_loss, final_terms, prepared.counts, self.denoised_, bio_masks)
        return self

    def _build_networks(self, n_genes: int, parent_lookup: np.ndarray | None, node_ids: np.ndarray | None) -> None:
        super()._build_networks(n_genes=n_genes, parent_lookup=parent_lookup, node_ids=node_ids)
        if self.tree_conditioner_ is not None and self.tree_condition_mode == "learned_gate":
            self.tree_condition_gate_logit_ = torch.nn.Parameter(
                torch.as_tensor(self.tree_condition_gate_init, dtype=torch.float32, device=self.device)
            )
        else:
            self.tree_condition_gate_logit_ = None
        if self.tree_condition_seed_reset:
            torch.manual_seed(self.seed + 104729)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed + 104729)
        input_dim = n_genes * 2 + self.tree_condition_dim + 2
        self.encoder_ = MLP(input_dim, self.hidden_dim, self.latent_dim * 2).to(self.device)
        self.decoder_ = MLP(self.latent_dim + self.tree_condition_dim + 2, self.hidden_dim, n_genes).to(self.device)

    def parameters_modules_(self) -> list[torch.nn.Module]:
        modules: list[torch.nn.Module] = [self.encoder_, self.decoder_]
        if self.tree_conditioner_ is not None:
            modules.append(self.tree_conditioner_)
        return modules

    def parameters_(self):
        params = []
        for module in self.parameters_modules_():
            params.extend(module.parameters())
        if self.tree_condition_gate_logit_ is not None:
            params.append(self.tree_condition_gate_logit_)
        return params

    def _predict_batch(self, condition, observed_mask, target, time, library_log, node_ids):
        del target
        tree = self._tree_condition(node_ids, condition.shape[0])
        enc = self.encoder_(torch.cat([condition, observed_mask.float(), tree, time, library_log], dim=1))
        mu, logvar = enc.chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.encoder_.training else mu
        pred = self.decoder_(torch.cat([z, tree, time, library_log], dim=1))
        return pred, {
            "kl": 0.5 * torch.mean(torch.exp(logvar) + mu**2 - 1.0 - logvar),
            "tree_smoothness": (
                self._tree_smoothness_loss()
                if self.tree_smoothness_weight > 0.0
                else torch.zeros((), dtype=torch.float32, device=self.device)
            ),
            "tree_condition_gate_l1": self._tree_condition_gate_l1_loss(),
        }

    def _tree_condition(self, node_ids: torch.Tensor | None, n: int) -> torch.Tensor:
        if self.tree_conditioner_ is None or node_ids is None:
            return super()._tree_condition(node_ids, n)
        if self.tree_condition_mode == "node_id":
            return self.tree_conditioner_.node_embedding(node_ids)
        if self.tree_condition_mode == "self_loop":
            return self._self_loop_node_conditions().index_select(0, node_ids)
        if self.tree_condition_mode == "global_pool":
            pooled = self._self_loop_node_conditions().mean(dim=0, keepdim=True)
            return pooled.expand(n, -1)
        if self.tree_condition_mode == "global_token":
            token = self.tree_conditioner_.node_embedding.weight[0:1]
            for layer in self.tree_conditioner_.layers:
                token = F.silu(layer(token))
            return token.expand(n, -1)

        tree = super()._tree_condition(node_ids, n)
        if self.tree_condition_mode == "hard":
            return tree
        if self.tree_condition_mode == "scaled":
            return self.tree_condition_alpha * tree
        if self.tree_condition_mode == "residual":
            raw = self.tree_conditioner_.node_embedding(node_ids)
            alpha = self.tree_condition_alpha
            return (1.0 - alpha) * raw + alpha * tree
        if self.tree_condition_mode == "learned_gate":
            if self.tree_condition_gate_logit_ is None:
                return tree
            return torch.sigmoid(self.tree_condition_gate_logit_) * tree
        return tree

    def _self_loop_node_conditions(self) -> torch.Tensor:
        """Transform each node independently without reading any graph edge."""
        h = self.tree_conditioner_.node_embedding.weight
        for layer in self.tree_conditioner_.layers:
            h = F.silu(layer(h))
        return h

    def _tree_condition_numpy(self, node_ids: np.ndarray | None) -> np.ndarray | None:
        if self.tree_conditioner_ is None or node_ids is None:
            return None
        self.eval_mode()
        with torch.no_grad():
            node_tensor = torch.as_tensor(node_ids, dtype=torch.long, device=self.device)
            return self._tree_condition(node_tensor, node_tensor.shape[0]).cpu().numpy().astype(np.float32)

    def _tree_condition_gate_l1_loss(self) -> torch.Tensor:
        if self.tree_condition_gate_logit_ is None or self.tree_condition_gate_l1_weight <= 0.0:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        return self.tree_condition_gate_l1_weight * torch.sigmoid(self.tree_condition_gate_logit_)

    def effective_tree_condition_alpha(self) -> float:
        if self.tree_conditioner_ is None:
            return 0.0
        if self.tree_condition_mode in {"hard", "global_token", "self_loop", "node_id", "global_pool"}:
            return 1.0
        if self.tree_condition_mode == "scaled":
            return float(self.tree_condition_alpha)
        if self.tree_condition_mode == "residual":
            return float(self.tree_condition_alpha)
        if self.tree_condition_mode == "learned_gate" and self.tree_condition_gate_logit_ is not None:
            with torch.no_grad():
                return float(torch.sigmoid(self.tree_condition_gate_logit_).detach().cpu().item())
        return 0.0

    def _zero_preservation_loss(self, pred: torch.Tensor, zero_value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not torch.any(mask):
            return torch.zeros((), dtype=torch.float32, device=self.device)
        excess = F.relu(pred - zero_value.expand_as(pred) - self.zero_margin)
        return (excess[mask] ** 2).mean()

    def _masked_mse(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not torch.any(mask):
            return torch.zeros((), dtype=torch.float32, device=self.device)
        return ((pred[mask] - target[mask]) ** 2).mean()

    def _build_masks(
        self,
        counts: np.ndarray,
        log_target: np.ndarray,
        group_labels: np.ndarray | None,
        node_ids: np.ndarray | None,
    ) -> ScPhyloERMasks:
        counts = np.asarray(counts, dtype=np.float32)
        observed = counts > 0.0
        n_cells, n_genes = counts.shape
        group_det = np.zeros((n_cells, n_genes), dtype=np.float32)
        group_mean = np.zeros((n_cells, n_genes), dtype=np.float32)
        if group_labels is not None:
            labels = np.asarray(group_labels, dtype=object).astype(str)
            for label in np.unique(labels):
                idx = labels == label
                if not np.any(idx):
                    continue
                group_det[idx] = observed[idx].mean(axis=0, keepdims=True)
                group_mean[idx] = log_target[idx].mean(axis=0, keepdims=True)
        else:
            group_det[:] = observed.mean(axis=0, keepdims=True)
            group_mean[:] = log_target.mean(axis=0, keepdims=True)

        node_det = np.zeros((n_cells, n_genes), dtype=np.float32)
        node_mean = np.zeros((n_cells, n_genes), dtype=np.float32)
        if node_ids is not None:
            nodes = np.asarray(node_ids, dtype=np.int64)
            for node in np.unique(nodes):
                idx = nodes == node
                if not np.any(idx):
                    continue
                node_det[idx] = observed[idx].mean(axis=0, keepdims=True)
                node_mean[idx] = log_target[idx].mean(axis=0, keepdims=True)
        else:
            node_det[:] = observed.mean(axis=0, keepdims=True)
            node_mean[:] = log_target.mean(axis=0, keepdims=True)

        zeros = ~observed
        biological_zero = zeros & (group_det <= self.group_detection_low_threshold) & (node_det <= self.node_detection_low_threshold)
        technical_dropout = zeros & (
            (group_det >= self.dropout_detection_high_threshold) | (node_det >= self.dropout_detection_high_threshold)
        )
        dropout_target = np.maximum(group_mean, node_mean).astype(np.float32)
        boundary_zero = biological_zero.copy()
        if group_labels is not None and self.boundary_marker_top_k > 0:
            boundary_zero |= self._boundary_zero_mask(observed, group_det, group_labels)
        return ScPhyloERMasks(
            biological_zero=biological_zero.astype(bool, copy=False),
            technical_dropout_candidate=technical_dropout.astype(bool, copy=False),
            dropout_target=dropout_target,
            boundary_zero=boundary_zero.astype(bool, copy=False),
        )

    def _boundary_zero_mask(self, observed: np.ndarray, group_det: np.ndarray, group_labels: np.ndarray) -> np.ndarray:
        labels = np.asarray(group_labels, dtype=object).astype(str)
        unique = np.unique(labels)
        if unique.size < 2:
            return np.zeros_like(observed, dtype=bool)
        markers_by_group: dict[str, np.ndarray] = {}
        global_det = observed.mean(axis=0)
        for label in unique:
            idx = labels == label
            if not np.any(idx):
                continue
            score = observed[idx].mean(axis=0) - global_det
            top_k = min(self.boundary_marker_top_k, score.shape[0])
            if top_k <= 0:
                continue
            markers_by_group[label] = np.argpartition(score, -top_k)[-top_k:]
        boundary = np.zeros_like(observed, dtype=bool)
        for label, genes in markers_by_group.items():
            off_cells = labels != label
            if not np.any(off_cells):
                continue
            boundary[np.ix_(off_cells, genes)] |= ~observed[np.ix_(off_cells, genes)]
        del group_det
        return boundary

    def _build_training_summary(
        self,
        final_loss: float,
        final_terms: dict[str, float],
        counts: np.ndarray,
        denoised: np.ndarray,
        masks: ScPhyloERMasks,
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "scphyloer_tmpvae_final_loss": final_loss,
            "scphyloer_tmpvae_epochs": self.epochs,
            "scphyloer_tmpvae_max_train_cells": self.max_train_cells,
            "scphyloer_tmpvae_use_tree_condition": bool(getattr(self, "tree_conditioner_", None) is not None),
            "scphyloer_positive_recovery_weight": self.positive_recovery_weight,
            "scphyloer_zero_preservation_weight": self.zero_preservation_weight,
            "scphyloer_technical_dropout_weight": self.technical_dropout_weight,
            "scphyloer_technical_dropout_enabled": self.technical_dropout_weight != 0.0,
            "scphyloer_boundary_preservation_weight": self.boundary_preservation_weight,
            "scphyloer_tree_condition_mode": self.tree_condition_mode,
            "scphyloer_tree_condition_alpha": self.effective_tree_condition_alpha(),
            "scphyloer_mask_node_mode": self.mask_node_mode,
        }
        for key, value in final_terms.items():
            summary[f"scphyloer_loss_{key}"] = value
        n_entries = float(counts.size)
        summary["scphyloer_biological_zero_fraction"] = float(masks.biological_zero.sum() / n_entries)
        summary["scphyloer_technical_dropout_candidate_fraction"] = float(masks.technical_dropout_candidate.sum() / n_entries)
        summary["scphyloer_boundary_zero_fraction"] = float(masks.boundary_zero.sum() / n_entries)
        summary.update(self._mask_output_stats("scphyloer_biological_zero", denoised, masks.biological_zero))
        summary.update(self._mask_output_stats("scphyloer_technical_dropout_candidate", denoised, masks.technical_dropout_candidate))
        summary.update(self._mask_output_stats("scphyloer_boundary_zero", denoised, masks.boundary_zero))
        return summary

    def _mask_output_stats(self, prefix: str, denoised: np.ndarray, mask: np.ndarray) -> dict[str, float | None]:
        if not np.any(mask):
            return {f"{prefix}_mean_denoised": None, f"{prefix}_fraction_gt_0p1": None}
        values = np.asarray(denoised, dtype=np.float32)[mask]
        return {
            f"{prefix}_mean_denoised": float(np.mean(values)),
            f"{prefix}_fraction_gt_0p1": float(np.mean(values > 0.1)),
        }
