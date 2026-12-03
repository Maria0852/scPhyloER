# scPhyloER

scPhyloER uses lineage information to recover sparse single-cell RNA expression while constraining unsupported activation of zero entries.

## Install

From the repository root, create the Python 3.11 environment and install scPhyloER with Conda. Its Python dependencies are declared in `pyproject.toml`.

```bash
conda env create -f environment.yml
conda activate scphyloer
```

With an existing Python 3.11 or newer, you can also install with pip.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Run a small example

Generate synthetic counts and an explicit lineage map, then fit the model on a CPU with the built-in defaults.

```bash
python example.py
scphyloer-denoise \
  --input outputs/toy/input.h5ad \
  --parents outputs/toy/parents.json \
  --epochs 2 --seed 42 --device cpu \
  --output outputs/toy/recovered.h5ad
```

## Use your data

Provide an AnnData file with cells as rows, genes as columns, finite nonnegative counts in `.X`, and each cell's lineage node in `.obs["node_id"]`. Supply a child-to-parent map in `.uns["node_id_parent_map"]` or pass it as a JSON file to the CLI with `--parents`. Roots point to themselves. Supply counts before log normalization.

```python
import anndata as ad
from scphyloer import denoise

adata = ad.read_h5ad("input.h5ad")
result = denoise(adata, lineage_tree_key="node_id", epochs=100, seed=42, device="cpu")
result.write_h5ad("recovered.h5ad")
```

The Python API writes recovered expression to `.X`, the static lineage condition to `.obsm["X_scphyloer_tree_condition"]`, and run diagnostics to `.uns["scphyloer"]`. The CLI writes its run settings to a `.run.json` file. Use `scphyloer-denoise --help` for options, including `--layer` for a counts layer on the CLI.

The software is distributed under the [MIT license](LICENSE).
