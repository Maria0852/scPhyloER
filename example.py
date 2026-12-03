"""Generate a small synthetic example; this is not a paper dataset."""
from pathlib import Path
import argparse
import json
import anndata as ad
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("outputs/toy"))
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if any((a.output_dir / n).exists() for n in ["input.h5ad", "parents.json"]):
        p.error("Toy files already exist; use a new output directory.")
    rng = np.random.default_rng(42)
    means = np.array([[5, 4, 0.2, 0.2, 2, 0.1], [0.2, 0.2, 5, 4, 0.1, 2]])
    nodes = np.repeat(["A", "B"], 16)
    x = rng.poisson(means[np.repeat([0, 1], 16)]).astype(np.float32)
    obs = pd.DataFrame({"node_id": nodes}, index=[f"cell_{i}" for i in range(32)])
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(6)])
    data = ad.AnnData(X=x, obs=obs, var=var)
    data.uns["node_id_parent_map"] = {"root": "root", "A": "root", "B": "root"}
    data.write_h5ad(a.output_dir / "input.h5ad")
    (a.output_dir / "parents.json").write_text(json.dumps(data.uns["node_id_parent_map"], indent=2)+"\n")
    print(a.output_dir / "input.h5ad")


if __name__ == "__main__":
    main()
