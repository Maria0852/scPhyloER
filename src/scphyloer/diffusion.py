from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def log_normalize_counts(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float32)
    library = np.clip(counts.sum(axis=1, keepdims=True), 1.0, None)
    return np.log1p((counts / library) * 1e4).astype(np.float32)


@dataclass
class DiffusionPrepared:
    counts: np.ndarray
    log_expression: np.ndarray
    target: np.ndarray
    observed_mask: np.ndarray
    heldout_mask: np.ndarray | None
    library_size: np.ndarray
    time: np.ndarray
    node_ids: np.ndarray | None


class SinusoidalStepEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, step: torch.Tensor, max_steps: int) -> torch.Tensor:
        half = max(1, self.dim // 2)
        scale = math.log(10000.0) / max(1, half - 1)
        frequencies = torch.exp(torch.arange(half, device=step.device, dtype=torch.float32) * -scale)
        angles = (step.float().unsqueeze(1) / max(1, max_steps - 1)) * frequencies.unsqueeze(0)
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
        if embedding.shape[1] < self.dim:
            embedding = F.pad(embedding, (0, self.dim - embedding.shape[1]))
        return embedding[:, : self.dim]


class TreeConditioner(nn.Module):
    def __init__(self, n_nodes: int, condition_dim: int, parent_lookup: np.ndarray, n_layers: int = 2) -> None:
        super().__init__()
        self.node_embedding = nn.Embedding(int(n_nodes), int(condition_dim))
        self.layers = nn.ModuleList([nn.Linear(int(condition_dim), int(condition_dim)) for _ in range(int(n_layers))])
        parent = np.asarray(parent_lookup, dtype=np.int64)
        if parent.shape[0] != n_nodes:
            raise ValueError("parent_lookup length must match n_nodes.")
        parent = np.clip(parent, 0, n_nodes - 1)
        self.register_buffer("parent_lookup", torch.as_tensor(parent, dtype=torch.long), persistent=False)

    def forward(self) -> torch.Tensor:
        h = self.node_embedding.weight
        parent = self.parent_lookup
        n_nodes = h.shape[0]
        for layer in self.layers:
            parent_msg = h.index_select(0, parent)

            child_sum = torch.zeros_like(h)
            child_sum.index_add_(0, parent, h)
            child_count = torch.zeros(n_nodes, 1, dtype=h.dtype, device=h.device)
            child_count.index_add_(0, parent, torch.ones(n_nodes, 1, dtype=h.dtype, device=h.device))
            child_mean = child_sum / child_count.clamp_min(1.0)

            sibling_sum = child_sum.index_select(0, parent)
            sibling_count = child_count.index_select(0, parent)
            sibling_mean = sibling_sum / sibling_count.clamp_min(1.0)

            h = F.silu(layer((h + parent_msg + child_mean + sibling_mean) * 0.25))
        return h


class ExpressionDenoiser(nn.Module):
    def __init__(
        self,
        n_genes: int,
        condition_dim: int,
        hidden_dim: int,
        step_embedding_dim: int,
        time_embedding_dim: int,
    ) -> None:
        super().__init__()
        self.step_embedding = SinusoidalStepEmbedding(step_embedding_dim)
        self.time_embedding = nn.Sequential(
            nn.Linear(1, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )
        input_dim = int(n_genes) * 3 + int(condition_dim) + int(step_embedding_dim) + int(time_embedding_dim) + 1
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, n_genes),
        )

    def forward(
        self,
        noisy_expression: torch.Tensor,
        condition_expression: torch.Tensor,
        observed_mask: torch.Tensor,
        tree_condition: torch.Tensor,
        time: torch.Tensor,
        library_log: torch.Tensor,
        step: torch.Tensor,
        max_steps: int,
    ) -> torch.Tensor:
        step_embedding = self.step_embedding(step=step, max_steps=max_steps)
        time_embedding = self.time_embedding(time)
        return self.network(
            torch.cat(
                [
                    noisy_expression,
                    condition_expression,
                    observed_mask.float(),
                    tree_condition,
                    time_embedding,
                    library_log,
                    step_embedding,
                ],
                dim=1,
            )
        )


class LineageConditionalDiffusionModel:
    def __init__(
        self,
        hidden_dim: int = 512,
        tree_condition_dim: int = 64,
        tree_message_layers: int = 2,
        step_embedding_dim: int = 32,
        time_embedding_dim: int = 16,
        epochs: int = 100,
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        diffusion_steps: int = 100,
        sampling_steps: int = 25,
        self_mask_fraction: float = 0.15,
        observed_nonzero_weight: float = 1.0,
        observed_zero_weight: float = 0.05,
        internal_mask_weight: float = 2.0,
        max_train_cells: int = 0,
        use_tree_condition: bool = True,
        use_amp: bool = True,
        seed: int = 0,
        device: str | None = None,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.tree_condition_dim = int(tree_condition_dim)
        self.tree_message_layers = int(tree_message_layers)
        self.step_embedding_dim = int(step_embedding_dim)
        self.time_embedding_dim = int(time_embedding_dim)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.diffusion_steps = int(diffusion_steps)
        self.sampling_steps = int(sampling_steps)
        self.self_mask_fraction = float(self_mask_fraction)
        self.observed_nonzero_weight = float(observed_nonzero_weight)
        self.observed_zero_weight = float(observed_zero_weight)
        self.internal_mask_weight = float(internal_mask_weight)
        self.max_train_cells = int(max_train_cells)
        self.use_tree_condition = bool(use_tree_condition)
        self.use_amp = bool(use_amp)
        self.seed = int(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fitted_ = False

    def fit(
        self,
        X,
        clone_labels=None,
        time=None,
        masked_entry_mask: np.ndarray | None = None,
        edge_transport_node_ids: np.ndarray | None = None,
        parent_lookup: np.ndarray | None = None,
        **_: object,
    ):
        del clone_labels
        self._set_seed()
        prepared = self._prepare(
            X=X,
            time=time,
            masked_entry_mask=masked_entry_mask,
            edge_transport_node_ids=edge_transport_node_ids,
        )
        n_cells, n_genes = prepared.counts.shape
        self.n_genes_ = n_genes
        self.gene_mean_ = prepared.log_expression.mean(axis=0, keepdims=True).astype(np.float32)
        self.gene_std_ = np.clip(prepared.log_expression.std(axis=0, keepdims=True), 0.1, None).astype(np.float32)
        prepared.target[:] = ((prepared.log_expression - self.gene_mean_) / self.gene_std_).astype(np.float32)

        self.denoiser_ = ExpressionDenoiser(
            n_genes=n_genes,
            condition_dim=self.tree_condition_dim,
            hidden_dim=self.hidden_dim,
            step_embedding_dim=self.step_embedding_dim,
            time_embedding_dim=self.time_embedding_dim,
        ).to(self.device)
        self.tree_conditioner_ = None
        if self.use_tree_condition and edge_transport_node_ids is not None and parent_lookup is not None:
            self.tree_conditioner_ = TreeConditioner(
                n_nodes=int(np.asarray(parent_lookup).shape[0]),
                condition_dim=self.tree_condition_dim,
                parent_lookup=np.asarray(parent_lookup, dtype=np.int64),
                n_layers=self.tree_message_layers,
            ).to(self.device)
            self.edge_transport_node_ids_ = np.asarray(edge_transport_node_ids, dtype=np.int64).copy()
            self.parent_lookup_ = np.asarray(parent_lookup, dtype=np.int64).copy()
        else:
            self.edge_transport_node_ids_ = None
            self.parent_lookup_ = None

        betas = torch.linspace(1e-4, 2e-2, self.diffusion_steps, dtype=torch.float32, device=self.device)
        alphas = 1.0 - betas
        self.alpha_bars_ = torch.cumprod(alphas, dim=0)

        parameters = list(self.denoiser_.parameters())
        if self.tree_conditioner_ is not None:
            parameters.extend(self.tree_conditioner_.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.weight_decay)
        amp_enabled = self.use_amp and self.device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        target = torch.as_tensor(prepared.target, dtype=torch.float32, device=self.device)
        observed_mask = torch.as_tensor(prepared.observed_mask, dtype=torch.bool, device=self.device)
        heldout_mask = (
            torch.as_tensor(prepared.heldout_mask, dtype=torch.bool, device=self.device)
            if prepared.heldout_mask is not None
            else None
        )
        time_tensor = torch.as_tensor(prepared.time[:, None], dtype=torch.float32, device=self.device)
        library_log = self._standardized_library_log(prepared.library_size)
        node_tensor = (
            torch.as_tensor(prepared.node_ids, dtype=torch.long, device=self.device)
            if prepared.node_ids is not None
            else None
        )
        zero_value = torch.as_tensor(((0.0 - self.gene_mean_) / self.gene_std_).astype(np.float32), device=self.device)
        train_indices = self._training_indices(n_cells)

        final_loss = float("nan")
        for _epoch in range(self.epochs):
            self.denoiser_.train()
            if self.tree_conditioner_ is not None:
                self.tree_conditioner_.train()
            for batch_np in self._iter_batches(train_indices):
                batch = torch.as_tensor(batch_np, dtype=torch.long, device=self.device)
                x0 = target.index_select(0, batch)
                obs = observed_mask.index_select(0, batch)
                condition_expression = x0.clone()
                internal_mask = (torch.rand_like(condition_expression) < self.self_mask_fraction) & obs
                condition_expression = torch.where(internal_mask, zero_value.expand_as(condition_expression), condition_expression)
                condition_obs = obs & ~internal_mask

                step = torch.randint(0, self.diffusion_steps, (batch.shape[0],), device=self.device)
                alpha_bar = self.alpha_bars_.index_select(0, step).unsqueeze(1)
                noise = torch.randn_like(x0)
                noisy = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * noise
                tree_condition = self._batch_tree_condition(node_tensor=node_tensor, batch=batch, n=batch.shape[0])

                weights = torch.where(
                    obs,
                    torch.full_like(x0, self.observed_nonzero_weight),
                    torch.full_like(x0, self.observed_zero_weight),
                )
                weights = torch.where(internal_mask, torch.full_like(x0, self.internal_mask_weight), weights)
                if heldout_mask is not None:
                    weights = torch.where(heldout_mask.index_select(0, batch), torch.zeros_like(weights), weights)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    predicted = self.denoiser_(
                        noisy_expression=noisy,
                        condition_expression=condition_expression,
                        observed_mask=condition_obs,
                        tree_condition=tree_condition,
                        time=time_tensor.index_select(0, batch),
                        library_log=library_log.index_select(0, batch),
                        step=step,
                        max_steps=self.diffusion_steps,
                    )
                    loss = ((predicted - noise) ** 2 * weights).sum() / weights.sum().clamp_min(1.0)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                final_loss = float(loss.detach().cpu().item())

        self.training_summary_ = {
            "diffusion_final_loss": final_loss,
            "diffusion_epochs": self.epochs,
            "diffusion_steps": self.diffusion_steps,
            "diffusion_sampling_steps": self.sampling_steps,
            "diffusion_max_train_cells": self.max_train_cells,
            "diffusion_use_tree_condition": bool(self.tree_conditioner_ is not None),
        }
        self.fitted_ = True
        self.denoised_ = self.denoise(prepared.counts, time=prepared.time, edge_transport_node_ids=prepared.node_ids)
        self.recon_mean_ = self.denoised_.astype(np.float32, copy=True)
        self.tree_condition_latent_ = self._tree_condition_numpy(prepared.node_ids)
        return self

    def denoise(self, X, clone_labels=None, time=None, edge_transport_node_ids: np.ndarray | None = None):
        del clone_labels
        if not self.fitted_:
            raise RuntimeError("LineageConditionalDiffusionModel must be fitted before denoise().")
        prepared = self._prepare(
            X=X,
            time=time,
            masked_entry_mask=None,
            edge_transport_node_ids=edge_transport_node_ids
            if edge_transport_node_ids is not None
            else getattr(self, "edge_transport_node_ids_", None),
        )
        target_condition = ((prepared.log_expression - self.gene_mean_) / self.gene_std_).astype(np.float32)
        condition = torch.as_tensor(target_condition, dtype=torch.float32, device=self.device)
        observed_mask = torch.as_tensor(prepared.observed_mask, dtype=torch.bool, device=self.device)
        time_tensor = torch.as_tensor(prepared.time[:, None], dtype=torch.float32, device=self.device)
        library_log = self._standardized_library_log(prepared.library_size)
        node_tensor = (
            torch.as_tensor(prepared.node_ids, dtype=torch.long, device=self.device)
            if prepared.node_ids is not None
            else None
        )

        outputs: list[np.ndarray] = []
        self.denoiser_.eval()
        if self.tree_conditioner_ is not None:
            self.tree_conditioner_.eval()
        with torch.no_grad():
            for batch_np in self._iter_batches(np.arange(prepared.counts.shape[0], dtype=np.int64)):
                batch = torch.as_tensor(batch_np, dtype=torch.long, device=self.device)
                sample = torch.randn(batch.shape[0], self.n_genes_, dtype=torch.float32, device=self.device)
                condition_batch = condition.index_select(0, batch)
                obs_batch = observed_mask.index_select(0, batch)
                time_batch = time_tensor.index_select(0, batch)
                library_batch = library_log.index_select(0, batch)
                tree_condition = self._batch_tree_condition(node_tensor=node_tensor, batch=batch, n=batch.shape[0])
                for step_idx, next_idx in self._sampling_schedule():
                    step = torch.full((batch.shape[0],), step_idx, device=self.device, dtype=torch.long)
                    predicted_noise = self.denoiser_(
                        noisy_expression=sample,
                        condition_expression=condition_batch,
                        observed_mask=obs_batch,
                        tree_condition=tree_condition,
                        time=time_batch,
                        library_log=library_batch,
                        step=step,
                        max_steps=self.diffusion_steps,
                    )
                    alpha_bar = self.alpha_bars_[step_idx]
                    pred_x0 = (sample - torch.sqrt(1.0 - alpha_bar) * predicted_noise) / torch.sqrt(alpha_bar)
                    if next_idx < 0:
                        sample = pred_x0
                    else:
                        next_alpha_bar = self.alpha_bars_[next_idx]
                        sample = torch.sqrt(next_alpha_bar) * pred_x0 + torch.sqrt(1.0 - next_alpha_bar) * predicted_noise
                outputs.append(sample.cpu().numpy().astype(np.float32))
        standardized = np.vstack(outputs)
        log_expression = standardized * self.gene_std_ + self.gene_mean_
        return self._log_to_count_like(log_expression, prepared.library_size)

    def get_latent(self, kind: str = "shared") -> np.ndarray | None:
        if kind == "shared":
            return getattr(self, "tree_condition_latent_", None)
        return None

    def get_gates(self) -> dict[str, np.ndarray]:
        return {}

    def _prepare(
        self,
        X,
        time,
        masked_entry_mask: np.ndarray | None,
        edge_transport_node_ids: np.ndarray | None,
    ) -> DiffusionPrepared:
        counts = np.asarray(X, dtype=np.float32)
        log_expression = log_normalize_counts(counts)
        target = np.zeros_like(log_expression, dtype=np.float32)
        observed_mask = counts > 0.0
        heldout = None if masked_entry_mask is None else np.asarray(masked_entry_mask, dtype=bool)
        if heldout is not None and heldout.shape != counts.shape:
            raise ValueError("masked_entry_mask shape must match X.")
        if time is None:
            time_values = np.zeros(counts.shape[0], dtype=np.float32)
        else:
            try:
                time_values = np.asarray(time, dtype=np.float32)
            except (TypeError, ValueError):
                _, encoded = np.unique(np.asarray(time, dtype=object).astype(str), return_inverse=True)
                time_values = encoded.astype(np.float32)
        if time_values.size != counts.shape[0]:
            raise ValueError("time length must match number of cells.")
        finite = np.isfinite(time_values)
        if not finite.all():
            time_values = np.where(finite, time_values, np.nanmedian(time_values[finite]) if finite.any() else 0.0)
        span = float(np.max(time_values) - np.min(time_values)) if time_values.size else 0.0
        time_values = ((time_values - np.min(time_values)) / span).astype(np.float32) if span > 0 else np.zeros_like(time_values)
        node_ids = None if edge_transport_node_ids is None else np.asarray(edge_transport_node_ids, dtype=np.int64)
        if node_ids is not None and node_ids.shape[0] != counts.shape[0]:
            raise ValueError("edge_transport_node_ids length must match number of cells.")
        return DiffusionPrepared(
            counts=counts,
            log_expression=log_expression,
            target=target,
            observed_mask=observed_mask,
            heldout_mask=heldout,
            library_size=np.clip(counts.sum(axis=1, keepdims=True), 1.0, None).astype(np.float32),
            time=time_values,
            node_ids=node_ids,
        )

    def _batch_tree_condition(self, node_tensor: torch.Tensor | None, batch: torch.Tensor, n: int) -> torch.Tensor:
        if self.tree_conditioner_ is None or node_tensor is None:
            return torch.zeros(n, self.tree_condition_dim, dtype=torch.float32, device=self.device)
        all_conditions = self.tree_conditioner_()
        return all_conditions.index_select(0, node_tensor.index_select(0, batch))

    def _tree_condition_numpy(self, node_ids: np.ndarray | None) -> np.ndarray | None:
        if self.tree_conditioner_ is None or node_ids is None:
            return None
        self.tree_conditioner_.eval()
        with torch.no_grad():
            all_conditions = self.tree_conditioner_()
            node_tensor = torch.as_tensor(node_ids, dtype=torch.long, device=self.device)
            return all_conditions.index_select(0, node_tensor).cpu().numpy().astype(np.float32)

    def _standardized_library_log(self, library_size: np.ndarray) -> torch.Tensor:
        library = np.log1p(np.asarray(library_size, dtype=np.float32))
        if not hasattr(self, "library_mean_"):
            self.library_mean_ = library.mean(axis=0, keepdims=True).astype(np.float32)
            self.library_std_ = np.clip(library.std(axis=0, keepdims=True), 0.1, None).astype(np.float32)
        standardized = (library - self.library_mean_) / self.library_std_
        return torch.as_tensor(standardized.astype(np.float32), dtype=torch.float32, device=self.device)

    def _training_indices(self, n_cells: int) -> np.ndarray:
        indices = np.arange(n_cells, dtype=np.int64)
        if self.max_train_cells > 0 and n_cells > self.max_train_cells:
            rng = np.random.default_rng(self.seed)
            indices = np.sort(rng.choice(indices, size=self.max_train_cells, replace=False)).astype(np.int64)
        return indices

    def _iter_batches(self, indices: np.ndarray):
        batch_size = self.batch_size if self.batch_size > 0 else indices.shape[0]
        for start in range(0, indices.shape[0], batch_size):
            yield indices[start : start + batch_size]

    def _sampling_schedule(self) -> list[tuple[int, int]]:
        steps = np.linspace(0, self.diffusion_steps - 1, num=min(self.sampling_steps, self.diffusion_steps), dtype=np.int64)
        steps = np.unique(steps)
        pairs: list[tuple[int, int]] = []
        for idx in range(len(steps) - 1, -1, -1):
            current = int(steps[idx])
            next_idx = int(steps[idx - 1]) if idx > 0 else -1
            pairs.append((current, next_idx))
        return pairs

    def _log_to_count_like(self, log_expression: np.ndarray, library_size: np.ndarray) -> np.ndarray:
        log_expression = np.clip(np.asarray(log_expression, dtype=np.float32), 0.0, 20.0)
        counts = np.expm1(log_expression) * np.asarray(library_size, dtype=np.float32) / 1e4
        counts = np.nan_to_num(counts, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(counts, 0.0, None).astype(np.float32)

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
