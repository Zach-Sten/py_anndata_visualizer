"""compute_stacked_bar: sample x category counts for the composition plot."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import anndata as ad
from py_anndata_visualizer.tools.composition_functions import compute_stacked_bar


def _adata():
    obs = pd.DataFrame({
        "sample": ["s1"] * 4 + ["s2"] * 3 + ["s3"] * 1,
        "ctype": ["T", "T", "B", "B", "T", "B", "B", np.nan],
        "score": np.arange(8, dtype=float),
    }, index=[f"c{i}" for i in range(8)])
    return ad.AnnData(np.zeros((8, 1), dtype=np.float32), obs=obs)


def test_counts_match_crosstab():
    res = compute_stacked_bar({"column": "ctype"}, adata=_adata(), __sample_id__="sample")
    assert res["type"] == "stacked_bar_result"
    assert res["samples"] == ["s1", "s2"]                # s3 only has an NaN category -> dropped
    assert res["categories"] == ["B", "T"]
    assert res["counts"] == [[2, 2], [2, 1]]             # [category][sample]
    assert res["dropped_cells"] == 1 and res["total_cells"] == 7
    json.dumps(res)                                      # JSON-safe


def test_errors():
    a = _adata()
    assert compute_stacked_bar({"column": "nope"}, adata=a, __sample_id__="sample")["type"] == "error"
    assert compute_stacked_bar({}, adata=a, __sample_id__="sample")["type"] == "error"
    assert compute_stacked_bar({"column": "ctype"}, adata=a, __sample_id__=None)["type"] == "error"
    assert compute_stacked_bar({"column": "ctype"}, adata=None, __sample_id__="sample")["type"] == "error"


def test_continuous_column_rejected():
    n = 300
    a = ad.AnnData(np.zeros((n, 1), dtype=np.float32),
                   obs=pd.DataFrame({"sample": ["s"] * n, "val": np.random.default_rng(0).normal(size=n)},
                                    index=[f"c{i}" for i in range(n)]))
    res = compute_stacked_bar({"column": "val"}, adata=a, __sample_id__="sample")
    assert res["type"] == "error" and "continuous" in res["message"]


def test_sample_level_metadata_only():
    a = _adata()
    a.obs["patient"] = ["p1"] * 4 + ["p2"] * 4          # constant within each sample
    a.obs["tissue"] = ["lung"] * 7 + ["liver"]           # s3 only; kept samples s1,s2 constant
    a.obs["mixed"] = ["a", "b"] * 4                      # varies within sample -> excluded
    res = compute_stacked_bar({"column": "ctype"}, adata=a, __sample_id__="sample")
    meta = res["sample_meta"]
    assert meta["patient"] == ["p1", "p2"]
    assert meta["tissue"] == ["lung", "lung"]
    assert "mixed" not in meta and "score" not in meta
    assert "sample" not in meta and "ctype" not in meta
    json.dumps(res)
