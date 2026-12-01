"""
Composition (stacked bar) data: how many cells of each Color-By category are in each sample.
"""

from typing import Dict

import numpy as np
import pandas as pd

_MAX_CATEGORIES = 100


def compute_stacked_bar(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Cross-tabulate the sample column (rows of the plot) against a categorical obs column.

    Expects data keys:
        - column: categorical obs column currently used for Color By
    The sample column is the active sample_id.

    Returns counts as counts[category][sample] (plain ints) so the JS side can draw
    either raw counts or per-sample fractions.
    """
    if adata is None:
        return {"type": "error", "message": "No adata object available"}

    column = data.get("column")
    if not column or column not in adata.obs.columns:
        return {"type": "error", "message": "Color by a categorical obs column first, then plot composition."}
    sample_col = __sample_id__
    if not sample_col or sample_col not in adata.obs.columns:
        return {"type": "error", "message": "No sample column set — choose one under 'Sample Column'."}

    cvals = adata.obs[column]
    if (pd.api.types.is_numeric_dtype(cvals) and not pd.api.types.is_bool_dtype(cvals)
            and not isinstance(cvals.dtype, pd.CategoricalDtype) and cvals.nunique() > _MAX_CATEGORIES):
        return {"type": "error", "message": f"'{column}' looks continuous — pick a categorical column."}

    s_cat = adata.obs[sample_col].astype("category")
    c_cat = cvals.astype("category")
    ns, nc = len(s_cat.cat.categories), len(c_cat.cat.categories)
    if nc > _MAX_CATEGORIES:
        return {"type": "error", "message": f"'{column}' has {nc} categories (max {_MAX_CATEGORIES} for a stacked bar)."}

    sc = s_cat.cat.codes.to_numpy().astype(np.int64)
    cc = c_cat.cat.codes.to_numpy().astype(np.int64)
    ok = (sc >= 0) & (cc >= 0)                       # drop cells with a missing sample or category
    table = np.bincount(sc[ok] * nc + cc[ok], minlength=ns * nc).reshape(ns, nc)   # [sample][category]

    keep_s = table.sum(axis=1) > 0
    keep_c = table.sum(axis=0) > 0
    table = table[keep_s][:, keep_c]
    samples = [str(x) for x in s_cat.cat.categories[keep_s]]
    categories = [str(x) for x in c_cat.cat.categories[keep_c]]
    if table.size == 0:
        return {"type": "error", "message": "No cells with both a sample and a category value."}

    # Sample-level metadata: obs columns that hold a single value within every sample
    # (patient, condition, tissue, ...). Exported alongside the counts in the CSV.
    kept = s_cat.cat.categories[keep_s]
    grp = adata.obs.groupby(s_cat, observed=True)
    sample_meta = {}
    for col in adata.obs.columns:
        if col in (sample_col, column):
            continue
        g = grp[col]
        if (g.nunique(dropna=True) > 1).any():
            continue
        first = g.first().reindex(kept)
        sample_meta[str(col)] = ["" if pd.isna(v) else str(v) for v in first]

    return {
        "type": "stacked_bar_result",
        "column": column,
        "sample_col": sample_col,
        "samples": samples,
        "categories": categories,
        "counts": table.T.astype(int).tolist(),      # [category][sample]
        "sample_meta": sample_meta,                  # {obs column: [value per sample]}
        "total_cells": int(table.sum()),
        "dropped_cells": int((~ok).sum()),
    }
