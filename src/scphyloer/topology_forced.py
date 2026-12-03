from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .diffusion import TreeConditioner, log_normalize_counts


@dataclass
class TopologyPrepared:
    counts: np.ndarray
    target: np.ndarray
    observed_mask: np.ndarray
    heldout_mask: np.ndarray | None
    time: np.ndarray
    library_size: np.ndarray
    node_ids: np.ndarray | None


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, n_layers: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dim = input_dim
        for _ in range(max(1, n_layers)):
            layers.extend([nn.Linear(dim, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim)])
            dim = hidden_dim
        layers.append(nn.Linear(dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BaseTopologyForcedModel:
    summary_prefix = "topology_forced"

    def __init__(
        self,
        hidden_dim: int = 256,
        latent_dim: int = 16,
        tree_condition_dim: int = 32,
        tree_message_layers: int = 2,
        epochs: int = 100,
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        self_mask_fraction: float = 0.25,
        observed_nonzero_weight: float = 1.0,
        observed_zero_weight: float = 0.05,
        internal_mask_weight: float = 3.0,
        tree_prior_weight: float = 0.5,
        tree_smoothness_weight: float = 0.1,
        max_train_cells: int = 0,
        use_tree_condition: bool = True,
        use_amp: bool = True,
        seed: int = 0,
        device: str | None = None,
        **kwargs,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.tree_condition_dim = int(tree_condition_dim)
        self.tree_message_layers = int(tree_message_layers)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.self_mask_fraction = float(self_mask_fraction)
        self.observed_nonzero_weight = float(observed_nonzero_weight)
        self.observed_zero_weight = float(observed_zero_weight)
        self.internal_mask_weight = float(internal_mask_weight)
        self.tree_prior_weight = float(tree_prior_weight)
        self.tree_smoothness_weight = float(tree_smoothness_weight)
        self.max_train_cells = int(max_train_cells)
        self.use_tree_condition = bool(use_tree_condition)
        self.use_amp = bool(use_amp)
        self.seed = int(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extra_kwargs = kwargs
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
        prepared = self._prepare(X, time, masked_entry_mask, edge_transport_node_ids)
        n_cells, n_genes = prepared.counts.shape
        self.n_genes_ = n_genes
        self.gene_mean_ = prepared.target.mean(axis=0, keepdims=True).astype(np.float32)
        self.gene_std_ = np.clip(prepared.target.std(axis=0, keepdims=True), 0.1, None).astype(np.float32)
        prepared.target[:] = ((prepared.target - self.gene_mean_) / self.gene_std_).astype(np.float32)
        self._build_networks(n_genes=n_genes, parent_lookup=parent_lookup, node_ids=prepared.node_ids)

        params = list(self.parameters_())
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        amp_enabled = self.use_amp and self.device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        target = torch.as_tensor(prepared.target, dtype=torch.float32, device=self.device)
        observed = torch.as_tensor(prepared.observed_mask, dtype=torch.bool, device=self.device)
        heldout = torch.as_tensor(prepared.heldout_mask, dtype=torch.bool, device=self.device) if prepared.heldout_mask is not None else None
        time_tensor = torch.as_tensor(prepared.time[:, None], dtype=torch.float32, device=self.device)
        library_log = self._standardized_library_log(prepared.library_size)
        node_tensor = torch.as_tensor(prepared.node_ids, dtype=torch.long, device=self.device) if prepared.node_ids is not None else None
        zero_value = torch.as_tensor(((0.0 - self.gene_mean_) / self.gene_std_).astype(np.float32), device=self.device)
        train_indices = self._training_indices(n_cells)

        final_loss = float("nan")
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
                weights = torch.where(internal_mask, torch.full_like(target_batch, self.internal_mask_weight), weights)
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
                    loss = recon + self._auxiliary_loss(aux)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                final_loss = float(loss.detach().cpu().item())

        self.training_summary_ = {
            f"{self.summary_prefix}_final_loss": final_loss,
            f"{self.summary_prefix}_epochs": self.epochs,
            f"{self.summary_prefix}_max_train_cells": self.max_train_cells,
            f"{self.summary_prefix}_use_tree_condition": bool(getattr(self, "tree_conditioner_", None) is not None),
        }
        self.fitted_ = True
        self.denoised_ = self.denoise(prepared.counts, time=prepared.time, edge_transport_node_ids=prepared.node_ids)
        self.recon_mean_ = self.denoised_.astype(np.float32, copy=True)
        self.tree_condition_latent_ = self._tree_condition_numpy(prepared.node_ids)
        return self

    def denoise(self, X, clone_labels=None, time=None, edge_transport_node_ids: np.ndarray | None = None):
        del clone_labels
        if not self.fitted_:
            raise RuntimeError(f"{type(self).__name__} must be fitted before denoise().")
        prepared = self._prepare(
            X,
            time,
            masked_entry_mask=None,
            edge_transport_node_ids=edge_transport_node_ids
            if edge_transport_node_ids is not None
            else getattr(self, "edge_transport_node_ids_", None),
        )
        standardized = ((prepared.target - self.gene_mean_) / self.gene_std_).astype(np.float32)
        condition = torch.as_tensor(standardized, dtype=torch.float32, device=self.device)
        observed = torch.as_tensor(prepared.observed_mask, dtype=torch.bool, device=self.device)
        time_tensor = torch.as_tensor(prepared.time[:, None], dtype=torch.float32, device=self.device)
        library_log = self._standardized_library_log(prepared.library_size)
        node_tensor = torch.as_tensor(prepared.node_ids, dtype=torch.long, device=self.device) if prepared.node_ids is not None else None
        outputs = []
        self.eval_mode()
        with torch.no_grad():
            for batch_np in self._iter_batches(np.arange(prepared.counts.shape[0], dtype=np.int64)):
                batch = torch.as_tensor(batch_np, dtype=torch.long, device=self.device)
                pred, _ = self._predict_batch(
                    condition=condition.index_select(0, batch),
                    observed_mask=observed.index_select(0, batch),
                    target=None,
                    time=time_tensor.index_select(0, batch),
                    library_log=library_log.index_select(0, batch),
                    node_ids=node_tensor.index_select(0, batch) if node_tensor is not None else None,
                )
                outputs.append(pred.cpu().numpy().astype(np.float32))
        standardized_out = np.vstack(outputs)
        log_expression = standardized_out * self.gene_std_ + self.gene_mean_
        return self._log_to_count_like(log_expression, prepared.library_size)

    def get_latent(self, kind: str = "shared") -> np.ndarray | None:
        if kind == "shared":
            return getattr(self, "tree_condition_latent_", None)
        return None

    def get_gates(self) -> dict[str, np.ndarray]:
        return {}

    def parameters_(self):
        raise NotImplementedError

    def train_mode(self) -> None:
        for module in self.parameters_modules_():
            module.train()

    def eval_mode(self) -> None:
        for module in self.parameters_modules_():
            module.eval()

    def parameters_modules_(self) -> list[nn.Module]:
        raise NotImplementedError

    def _build_networks(self, n_genes: int, parent_lookup: np.ndarray | None, node_ids: np.ndarray | None) -> None:
        self.n_genes_ = n_genes
        self.tree_conditioner_ = None
        self.node_embedding_ = None
        if self.use_tree_condition and parent_lookup is not None and node_ids is not None:
            self.tree_conditioner_ = TreeConditioner(
                n_nodes=int(np.asarray(parent_lookup).shape[0]),
                condition_dim=self.tree_condition_dim,
                parent_lookup=np.asarray(parent_lookup, dtype=np.int64),
                n_layers=self.tree_message_layers,
            ).to(self.device)
            self.edge_transport_node_ids_ = np.asarray(node_ids, dtype=np.int64).copy()
            self.parent_lookup_ = np.asarray(parent_lookup, dtype=np.int64).copy()
        else:
            self.edge_transport_node_ids_ = None
            self.parent_lookup_ = None

    def _predict_batch(self, condition, observed_mask, target, time, library_log, node_ids):
        raise NotImplementedError

    def _auxiliary_loss(self, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        loss = torch.zeros((), dtype=torch.float32, device=self.device)
        if "tree_prior" in aux:
            loss = loss + self.tree_prior_weight * aux["tree_prior"]
        if "tree_smoothness" in aux:
            loss = loss + self.tree_smoothness_weight * aux["tree_smoothness"]
        if "kl" in aux:
            loss = loss + float(self.extra_kwargs.get("kl_weight", 1e-3)) * aux["kl"]
        if "tree_condition_gate_l1" in aux:
            loss = loss + aux["tree_condition_gate_l1"]
        return loss

    def _prepare(self, X, time, masked_entry_mask, edge_transport_node_ids) -> TopologyPrepared:
        counts = np.asarray(X, dtype=np.float32)
        target = log_normalize_counts(counts)
        observed_mask = counts > 0.0
        heldout = None if masked_entry_mask is None else np.asarray(masked_entry_mask, dtype=bool)
        if heldout is not None and heldout.shape != counts.shape:
            raise ValueError("masked_entry_mask shape must match X.")
        time_values = normalized_time(time, counts.shape[0])
        node_ids = None if edge_transport_node_ids is None else np.asarray(edge_transport_node_ids, dtype=np.int64)
        if node_ids is not None and node_ids.shape[0] != counts.shape[0]:
            raise ValueError("edge_transport_node_ids length must match number of cells.")
        return TopologyPrepared(
            counts=counts,
            target=target,
            observed_mask=observed_mask,
            heldout_mask=heldout,
            time=time_values,
            library_size=np.clip(counts.sum(axis=1, keepdims=True), 1.0, None).astype(np.float32),
            node_ids=node_ids,
        )

    def _tree_condition(self, node_ids: torch.Tensor | None, n: int) -> torch.Tensor:
        if self.tree_conditioner_ is None or node_ids is None:
            return torch.zeros(n, self.tree_condition_dim, dtype=torch.float32, device=self.device)
        return self.tree_conditioner_().index_select(0, node_ids)

    def _tree_condition_numpy(self, node_ids: np.ndarray | None) -> np.ndarray | None:
        if self.tree_conditioner_ is None or node_ids is None:
            return None
        self.eval_mode()
        with torch.no_grad():
            node_tensor = torch.as_tensor(node_ids, dtype=torch.long, device=self.device)
            return self.tree_conditioner_().index_select(0, node_tensor).cpu().numpy().astype(np.float32)

    def _tree_smoothness_loss(self) -> torch.Tensor:
        if getattr(self, "tree_conditioner_", None) is None:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        h = self.tree_conditioner_()
        parent = self.tree_conditioner_.parent_lookup
        return F.mse_loss(h, h.index_select(0, parent))

    def _standardized_library_log(self, library_size: np.ndarray) -> torch.Tensor:
        library = np.log1p(np.asarray(library_size, dtype=np.float32))
        if not hasattr(self, "library_mean_"):
            self.library_mean_ = library.mean(axis=0, keepdims=True).astype(np.float32)
            self.library_std_ = np.clip(library.std(axis=0, keepdims=True), 0.1, None).astype(np.float32)
        return torch.as_tensor(((library - self.library_mean_) / self.library_std_).astype(np.float32), dtype=torch.float32, device=self.device)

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

    def _log_to_count_like(self, log_expression: np.ndarray, library_size: np.ndarray) -> np.ndarray:
        counts = np.expm1(np.clip(np.asarray(log_expression, dtype=np.float32), 0.0, 20.0)) * np.asarray(library_size, dtype=np.float32) / 1e4
        return np.clip(np.nan_to_num(counts, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None).astype(np.float32)

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)


class TreePriorVAEModel(BaseTopologyForcedModel):
    summary_prefix = "tree_prior_vae"

    def _build_networks(self, n_genes: int, parent_lookup: np.ndarray | None, node_ids: np.ndarray | None) -> None:
        super()._build_networks(n_genes=n_genes, parent_lookup=parent_lookup, node_ids=node_ids)
        input_dim = n_genes * 2 + self.tree_condition_dim + 2
        self.encoder_ = MLP(input_dim, self.hidden_dim, self.latent_dim * 2).to(self.device)
        self.decoder_ = MLP(self.latent_dim + self.tree_condition_dim + 2, self.hidden_dim, n_genes).to(self.device)
        n_nodes = int(np.asarray(parent_lookup).shape[0]) if parent_lookup is not None else 1
        self.node_prior_ = nn.Embedding(n_nodes, self.latent_dim).to(self.device)

    def parameters_modules_(self) -> list[nn.Module]:
        modules = [self.encoder_, self.decoder_, self.node_prior_]
        if self.tree_conditioner_ is not None:
            modules.append(self.tree_conditioner_)
        return modules

    def parameters_(self):
        params = []
        for module in self.parameters_modules_():
            params.extend(module.parameters())
        return params

    def _predict_batch(self, condition, observed_mask, target, time, library_log, node_ids):
        tree = self._tree_condition(node_ids, condition.shape[0])
        enc = self.encoder_(torch.cat([condition, observed_mask.float(), tree, time, library_log], dim=1))
        mu, logvar = enc.chunk(2, dim=1)
        if self.encoder_.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        pred = self.decoder_(torch.cat([z, tree, time, library_log], dim=1))
        aux = {"kl": 0.5 * torch.mean(torch.exp(logvar) + mu**2 - 1.0 - logvar), "tree_smoothness": self._tree_smoothness_loss()}
        if node_ids is not None:
            node_prior = self.node_prior_(node_ids)
            aux["tree_prior"] = F.mse_loss(mu, node_prior)
        return pred, aux


class TreeGMRFNBFactorModel(BaseTopologyForcedModel):
    summary_prefix = "tree_gmrf_nb"

    def _build_networks(self, n_genes: int, parent_lookup: np.ndarray | None, node_ids: np.ndarray | None) -> None:
        super()._build_networks(n_genes=n_genes, parent_lookup=parent_lookup, node_ids=node_ids)
        n_nodes = int(np.asarray(parent_lookup).shape[0]) if parent_lookup is not None else 1
        self.node_factor_ = nn.Embedding(n_nodes, self.latent_dim).to(self.device)
        self.cell_residual_ = MLP(n_genes * 2 + 2, self.hidden_dim, self.latent_dim).to(self.device)
        self.decoder_ = nn.Linear(self.latent_dim + self.tree_condition_dim + 2, n_genes).to(self.device)

    def parameters_modules_(self) -> list[nn.Module]:
        modules = [self.node_factor_, self.cell_residual_, self.decoder_]
        if self.tree_conditioner_ is not None:
            modules.append(self.tree_conditioner_)
        return modules

    def parameters_(self):
        params = []
        for module in self.parameters_modules_():
            params.extend(module.parameters())
        return params

    def _predict_batch(self, condition, observed_mask, target, time, library_log, node_ids):
        if node_ids is None:
            node_factor = torch.zeros(condition.shape[0], self.latent_dim, device=self.device)
        else:
            node_factor = self.node_factor_(node_ids)
        residual = 0.1 * self.cell_residual_(torch.cat([condition, observed_mask.float(), time, library_log], dim=1))
        tree = self._tree_condition(node_ids, condition.shape[0])
        pred = self.decoder_(torch.cat([node_factor + residual, tree, time, library_log], dim=1))
        aux = {"tree_smoothness": self._tree_smoothness_loss()}
        if node_ids is not None:
            parent = self.parent_lookup_
            parent_tensor = torch.as_tensor(parent, dtype=torch.long, device=self.device)
            all_factors = self.node_factor_.weight
            aux["tree_prior"] = F.mse_loss(all_factors, all_factors.index_select(0, parent_tensor))
        return pred, aux


class TopologyOnlyMaskedGeneModel(BaseTopologyForcedModel):
    summary_prefix = "topology_only_masked_gene"

    def _build_networks(self, n_genes: int, parent_lookup: np.ndarray | None, node_ids: np.ndarray | None) -> None:
        super()._build_networks(n_genes=n_genes, parent_lookup=parent_lookup, node_ids=node_ids)
        self.decoder_ = MLP(self.tree_condition_dim + 2, self.hidden_dim, n_genes).to(self.device)

    def parameters_modules_(self) -> list[nn.Module]:
        modules = [self.decoder_]
        if self.tree_conditioner_ is not None:
            modules.append(self.tree_conditioner_)
        return modules

    def parameters_(self):
        params = []
        for module in self.parameters_modules_():
            params.extend(module.parameters())
        return params

    def _predict_batch(self, condition, observed_mask, target, time, library_log, node_ids):
        del condition, observed_mask, target
        tree = self._tree_condition(node_ids, time.shape[0])
        pred = self.decoder_(torch.cat([tree, time, library_log], dim=1))
        return pred, {"tree_smoothness": self._tree_smoothness_loss()}


class BranchGatedMoEVAEModel(BaseTopologyForcedModel):
    summary_prefix = "branch_gated_moe_vae"

    def __init__(self, *args, n_experts: int = 4, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_experts = int(n_experts)

    def _build_networks(self, n_genes: int, parent_lookup: np.ndarray | None, node_ids: np.ndarray | None) -> None:
        super()._build_networks(n_genes=n_genes, parent_lookup=parent_lookup, node_ids=node_ids)
        self.encoder_ = MLP(n_genes * 2 + self.tree_condition_dim + 2, self.hidden_dim, self.latent_dim * 2).to(self.device)
        self.experts_ = nn.ModuleList(
            [MLP(self.latent_dim + self.tree_condition_dim + 2, self.hidden_dim, n_genes) for _ in range(self.n_experts)]
        ).to(self.device)
        self.gate_ = MLP(self.tree_condition_dim + 2, self.hidden_dim, self.n_experts).to(self.device)

    def parameters_modules_(self) -> list[nn.Module]:
        modules: list[nn.Module] = [self.encoder_, self.experts_, self.gate_]
        if self.tree_conditioner_ is not None:
            modules.append(self.tree_conditioner_)
        return modules

    def parameters_(self):
        params = []
        for module in self.parameters_modules_():
            params.extend(module.parameters())
        return params

    def _predict_batch(self, condition, observed_mask, target, time, library_log, node_ids):
        tree = self._tree_condition(node_ids, condition.shape[0])
        enc = self.encoder_(torch.cat([condition, observed_mask.float(), tree, time, library_log], dim=1))
        mu, logvar = enc.chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.encoder_.training else mu
        expert_input = torch.cat([z, tree, time, library_log], dim=1)
        expert_outputs = torch.stack([expert(expert_input) for expert in self.experts_], dim=1)
        gate = torch.softmax(self.gate_(torch.cat([tree, time, library_log], dim=1)), dim=1)
        pred = torch.sum(expert_outputs * gate.unsqueeze(-1), dim=1)
        entropy = -torch.mean(torch.sum(gate * torch.log(gate.clamp_min(1e-6)), dim=1))
        return pred, {
            "kl": 0.5 * torch.mean(torch.exp(logvar) + mu**2 - 1.0 - logvar),
            "tree_smoothness": self._tree_smoothness_loss(),
            "tree_prior": -0.01 * entropy,
        }


def normalized_time(time, n_cells: int) -> np.ndarray:
    if time is None:
        return np.zeros(n_cells, dtype=np.float32)
    try:
        values = np.asarray(time, dtype=np.float32)
    except (TypeError, ValueError):
        _, encoded = np.unique(np.asarray(time, dtype=object).astype(str), return_inverse=True)
        values = encoded.astype(np.float32)
    if values.shape[0] != n_cells:
        raise ValueError("time length must match number of cells.")
    finite = np.isfinite(values)
    if not finite.all():
        values = np.where(finite, values, np.nanmedian(values[finite]) if finite.any() else 0.0)
    span = float(np.max(values) - np.min(values)) if values.size else 0.0
    return ((values - np.min(values)) / span).astype(np.float32) if span > 0 else np.zeros_like(values)
