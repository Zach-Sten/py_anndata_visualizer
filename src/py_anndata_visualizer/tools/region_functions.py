"""
Region detection functions for the visualization interface.

Provides DBSCAN-based spatial clustering and alpha shape boundary
computation for defining regions from cell type selections.
"""

import base64
import json
import zlib
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


# =============================================================================
# Coordinate helpers
# =============================================================================

def _get_embedding_coords(adata, embedding: str = None):
    """
    Return (n_cells, 2) array for the requested embedding key.

    Resolution order:
      1. Try the key as-is in adata.obsm           (e.g. "spatial", "X_umap")
      2. Try with "X_" prepended                    (e.g. "layout" → "X_layout")
      3. Fall back to 'spatial' / 'X_spatial'

    Returns None if no valid key is found.
    """
    if embedding:
        if embedding in adata.obsm:
            return np.asarray(adata.obsm[embedding])[:, :2]
        xkey = embedding if embedding.startswith("X_") else "X_" + embedding
        if xkey in adata.obsm:
            return np.asarray(adata.obsm[xkey])[:, :2]
        print(f"[Regions] Embedding '{embedding}' not found in adata.obsm — falling back to spatial")

    for key in ["spatial", "X_spatial"]:
        if key in adata.obsm:
            return np.asarray(adata.obsm[key])[:, :2]
    return None


def _scratch(adata):
    """In-memory scratch space on the adata object. Never written to .h5ad."""
    return adata.__dict__.setdefault("_pyav_scratch", {})


def _cache_get(adata, key):
    """
    Live {region_name: int64 index array} dict held in memory (NOT in adata.uns, so it
    never bloats the .h5ad and is never JSON-encoded). A legacy JSON copy found in
    adata.uns is migrated into memory once and removed from uns.
    """
    sc = _scratch(adata)
    if key not in sc:
        d = {}
        raw = adata.uns.pop(key, None)
        if raw is not None:
            try:
                obj = json.loads(raw) if isinstance(raw, str) else raw
                d = {k: np.asarray(v, dtype=np.int64) for k, v in obj.items()}
            except Exception:
                d = {}
        sc[key] = d
    return sc[key]


def _cache_set(adata, key, mapping):
    _scratch(adata)[key] = {k: np.asarray(v, dtype=np.int64) for k, v in mapping.items()}
    adata.uns.pop(key, None)


def _first_nonempty(*cands):
    for c in cands:
        if c is not None and len(c) > 0:
            return np.asarray(c, dtype=np.int64)
    return np.empty(0, dtype=np.int64)


class _SpatialIndex:
    """Cells sorted by x, built once per coordinate array. A ring then costs
    O(log N + cells in its x-strip) instead of O(N)."""
    def __init__(self, coords):
        self.coords = coords                      # held so the cache key can't be recycled
        self.order = np.argsort(coords[:, 0], kind="stable")
        self.xs = np.ascontiguousarray(coords[self.order, 0], dtype=float)
        self.ys = np.ascontiguousarray(coords[self.order, 1], dtype=float)
        self.memo = {}                            # ring-digest -> int64 cell indices
        self.memo_size = 0

    def query_ring(self, verts):
        x0, y0 = verts.min(axis=0)
        x1, y1 = verts.max(axis=0)
        lo = np.searchsorted(self.xs, x0, side="left")
        hi = np.searchsorted(self.xs, x1, side="right")
        if hi <= lo:
            return np.empty(0, dtype=np.int64)
        ys = self.ys[lo:hi]
        keep = np.flatnonzero((ys >= y0) & (ys <= y1)) + lo
        if len(keep) == 0:
            return np.empty(0, dtype=np.int64)
        px, py = self.xs[keep], self.ys[keep]
        try:
            import shapely
            poly = shapely.Polygon(verts)
            if not poly.is_valid:
                raise ValueError("invalid polygon")   # even-odd matplotlib test instead
            inside = shapely.intersects_xy(poly, px, py)   # boundary counts as inside
        except Exception:
            from matplotlib.path import Path as MplPath
            inside = MplPath(verts).contains_points(np.c_[px, py])
        return self.order[keep[inside]]


def _get_spatial_index(adata, all_coords):
    """Per-adata cache (lives on the object, never written to h5ad). Rebuilt when the coord
    array is replaced (layout changes assign a new obsm array) or sampled values differ."""
    cache = adata.__dict__.setdefault("_pyav_spatial_cache", {}) if adata is not None else {}
    base = all_coords.base if all_coords.base is not None else all_coords
    key = (id(base), all_coords.shape)
    idx = cache.get(key)
    if idx is not None and len(all_coords):
        probe = np.linspace(0, len(all_coords) - 1, 16).astype(int)
        if not np.array_equal(idx.coords[probe], all_coords[probe]):
            idx = None                            # mutated in place
    if idx is None:
        cache.clear()                             # keep at most one embedding's index
        idx = cache[key] = _SpatialIndex(all_coords)
    return idx


def _cells_in_rings(all_coords, rings, adata=None):
    """
    Indices (sorted int64 array) of cells inside ANY ring. Uses a cached x-sorted spatial
    index plus a per-polygon memo, so repeated saves of unchanged regions are free and a
    first pass over hundreds of regions on millions of cells stays fast.
    """
    import hashlib
    index = _get_spatial_index(adata, all_coords)
    vlist = []
    h = hashlib.blake2b(digest_size=16)
    for ring in rings:
        if len(ring) < 3:
            continue
        try:
            v = np.asarray(ring, dtype=float)
        except Exception as e:
            print(f"[Regions] polygon test failed: {e}")
            continue
        vlist.append(v)
        h.update(v.tobytes()); h.update(b"|")
    digest = h.digest()
    hit = index.memo.get(digest)
    if hit is not None:
        return hit
    parts = []
    for v in vlist:
        try:
            r = index.query_ring(v)
            if len(r):
                parts.append(r)
        except Exception as e:
            print(f"[Regions] polygon test failed: {e}")
    out = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    if index.memo_size > 50_000_000:              # bound memory
        index.memo.clear(); index.memo_size = 0
    index.memo[digest] = out
    index.memo_size += len(out)
    return out


# =============================================================================
# Region Functions (DBSCAN + Alpha Shape)
# =============================================================================

def run_dbscan(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Run DBSCAN clustering one sample at a time, streaming progress back to JS.

    First call: supply column/category/eps/min_samples/embedding. Python
    determines the full sample list, processes the first sample, and returns a
    'dbscan_progress' response. JS fires continuation calls (continue=true)
    until Python returns a final 'dbscan_result'.

    Full cluster indices are cached in adata.uns['_dbscan_tmp'] — never sent
    through the bridge.
    """
    from sklearn.cluster import DBSCAN
    import json as _json

    if adata is None:
        return {"type": "error", "message": "No adata provided"}

    is_continuation = data.get("continue", False)

    # ── FRESH RUN: validate inputs and build the sample queue ──────────────────
    if not is_continuation:
        column = data.get("column", "")
        category = data.get("category", "")
        eps = float(data.get("eps", 30))
        min_samples = int(data.get("min_samples", 20))
        embedding = data.get("embedding", None)

        all_cells_mode = (column == "all_cells" or not column)

        if not all_cells_mode and (not column or column not in adata.obs.columns):
            return {"type": "error", "message": f"Column '{column}' not found in adata.obs"}
        if not all_cells_mode and not category:
            return {"type": "error", "message": "No category specified"}

        spatial = _get_embedding_coords(adata, embedding)
        if spatial is None:
            return {"type": "error", "message": "No spatial coordinates found"}

        if all_cells_mode:
            type_mask = np.ones(adata.n_obs, dtype=bool)
            category = "all_cells"
        else:
            obs_vals = adata.obs[column].astype(str).values
            type_mask = (obs_vals == str(category))
            if type_mask.sum() == 0:
                return {"type": "error", "message": f"No cells found for {column}='{category}'"}

        # JS-provided sample_id takes priority over the closure default (supports runtime switching)
        sample_col = data.get("sample_id") or __sample_id__
        if sample_col and sample_col in adata.obs.columns:
            sample_ids = adata.obs[sample_col].astype(str).values
        else:
            sample_col = None
            sample_ids = np.array(["all"] * adata.n_obs)

        pending_samples = np.unique(sample_ids[type_mask]).tolist()
        print(f"[Regions] DBSCAN starting: {len(pending_samples)} samples, embedding='{embedding}'")

        # Load any existing cluster cache so regions from prior runs survive
        _cache_get(adata, "_dbscan_tmp")   # migrates any legacy uns copy into memory
        adata.uns["_dbscan_state"] = _json.dumps({
            "pending": pending_samples,
            "params": {
                "column": column, "category": category,
                "eps": eps, "min_samples": min_samples,
                "embedding": embedding, "sample_col": sample_col,
                "all_cells_mode": all_cells_mode,
            },
            "total_samples": len(pending_samples),
            "done_count": 0,
            "noise_count": 0,
            "cluster_info": [],
        })

    # ── LOAD STATE ─────────────────────────────────────────────────────────────
    raw = adata.uns.get("_dbscan_state")
    if raw is None:
        return {"type": "error", "message": "No DBSCAN state — please re-run DBSCAN"}
    state = _json.loads(raw) if isinstance(raw, str) else raw
    p = state["params"]

    # Reload spatial coords and masks from adata (avoids storing large arrays)
    spatial = _get_embedding_coords(adata, p["embedding"])
    if spatial is None:
        return {"type": "error", "message": "No spatial coordinates found"}

    if p["all_cells_mode"]:
        type_mask = np.ones(adata.n_obs, dtype=bool)
    else:
        type_mask = (adata.obs[p["column"]].astype(str).values == str(p["category"]))

    sc = p.get("sample_col")
    sample_ids = (adata.obs[sc].astype(str).values
                  if sc and sc in adata.obs.columns
                  else np.array(["all"] * adata.n_obs))

    # ── PROCESS NEXT SAMPLE ────────────────────────────────────────────────────
    pending = state["pending"]
    sample = pending.pop(0)

    sample_mask = type_mask & (sample_ids == sample)
    global_indices = np.where(sample_mask)[0]

    sample_cluster_info = []
    sample_noise = 0

    cached = _cache_get(adata, "_dbscan_tmp")   # live dict, mutated in place

    if len(global_indices) >= p["min_samples"]:
        coords = spatial[global_indices]
        db = DBSCAN(eps=p["eps"], min_samples=p["min_samples"]).fit(coords)
        labels = db.labels_
        unique_labels = sorted(set(labels) - {-1})
        sample_noise = int((labels == -1).sum())

        print(f"[Regions] Sample '{sample}': {len(global_indices)} cells → "
              f"{len(unique_labels)} clusters, {sample_noise} noise")

        for label in unique_labels:
            name = f"{sample}_{label}_{p['category']}"
            cell_indices = global_indices[labels == label]
            cached[name] = cell_indices
            cx = float(spatial[cell_indices, 0].mean())
            cy = float(spatial[cell_indices, 1].mean())
            info = {"name": name, "count": len(cell_indices), "centroid_x": cx, "centroid_y": cy}
            sample_cluster_info.append(info)
            state["cluster_info"].append(info)
    else:
        print(f"[Regions] Skipping '{sample}': {len(global_indices)} cells < min_samples={p['min_samples']}")

    state["done_count"] += 1
    state["noise_count"] = state.get("noise_count", 0) + sample_noise
    state["pending"] = pending

    adata.uns["_dbscan_state"] = _json.dumps(state)

    # ── MORE SAMPLES REMAINING → progress response ─────────────────────────────
    if pending:
        return {
            "type": "dbscan_progress",
            "sample": sample,
            "clusters_this_sample": sample_cluster_info,
            "sample_idx": state["done_count"],
            "total_samples": state["total_samples"],
            "noise_this_sample": sample_noise,
        }

    # ── ALL DONE → final result ────────────────────────────────────────────────
    total_clusters = len(state["cluster_info"])
    if total_clusters == 0:
        return {
            "type": "error",
            "message": f"DBSCAN found no clusters. Try lowering eps or min_samples. "
                       f"({state['noise_count']} cells classified as noise)",
        }

    print(f"[Regions] DBSCAN complete: {total_clusters} clusters across "
          f"{state['total_samples']} samples (noise={state['noise_count']})")

    return {
        "type": "dbscan_result",
        "column": p["column"],
        "category": p["category"],
        "eps": p["eps"],
        "min_samples": p["min_samples"],
        "clusters": state["cluster_info"],
        "total_clusters": total_clusters,
        "noise_count": state["noise_count"],
    }


def compute_alpha_shapes(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Compute alpha shape boundaries for DBSCAN clusters.

    Expects data keys:
        - clusters: list of {name} — indices are looked up from adata.uns['_dbscan_tmp']
        - alpha: alpha parameter for alphashape (float).
                 Higher = tighter fit, lower = looser/more convex.

    Returns polygon vertices per cluster. Includes a capped sample of indices
    (≤ _MAX_CANVAS_INDICES) for centroid-tracking in the canvas; full indices
    are stored server-side in adata.uns['_dbscan_tmp'].
    """
    import json as _json
    import alphashape
    from shapely.geometry import Polygon, MultiPolygon

    _MAX_CANVAS_INDICES = 2000  # cap sent to JS for translateRegionPolygons

    if adata is None:
        return {"type": "error", "message": "No adata provided"}

    clusters_data = data.get("clusters", [])
    alpha_val = float(data.get("alpha", 0.05))
    embedding = data.get("embedding", None)

    if not clusters_data:
        return {"type": "error", "message": "No clusters provided"}

    # Load full indices from server-side cache
    cached_clusters = _cache_get(adata, "_dbscan_tmp")
    if not cached_clusters:
        return {"type": "error", "message": "No DBSCAN results cached — please re-run DBSCAN"}

    # Get coordinates for the active embedding
    spatial = _get_embedding_coords(adata, embedding)
    if spatial is None:
        return {"type": "error", "message": "No spatial coordinates found"}

    regions = []
    failed = []

    for cluster in clusters_data:
        name = cluster["name"]
        indices = cached_clusters.get(name)
        if indices is None:
            failed.append({"name": name, "reason": "Cluster not found in DBSCAN cache — re-run DBSCAN"})
            continue
        
        if len(indices) < 3:
            failed.append({"name": name, "reason": "Too few points (< 3)"})
            continue
        
        coords = spatial[indices]
        
        try:
            shape = alphashape.alphashape(coords, alpha_val)
            
            if shape is None or shape.is_empty:
                failed.append({"name": name, "reason": "Alpha shape is empty (try lower alpha)"})
                continue
            
            # Extract polygon(s) — could be Polygon or MultiPolygon
            polygons = []
            if isinstance(shape, Polygon):
                if shape.is_valid and not shape.is_empty:
                    # Exterior ring as list of [x, y]
                    exterior = list(shape.exterior.coords)
                    polygons.append(exterior)
                    # Include holes if any
                    for interior in shape.interiors:
                        polygons.append(list(interior.coords))
            elif isinstance(shape, MultiPolygon):
                for poly in shape.geoms:
                    if poly.is_valid and not poly.is_empty:
                        exterior = list(poly.exterior.coords)
                        polygons.append(exterior)
                        for interior in poly.interiors:
                            polygons.append(list(interior.coords))
            else:
                # LineString or other — skip
                failed.append({"name": name, "reason": f"Unexpected shape type: {type(shape).__name__}"})
                continue
            
            if not polygons:
                failed.append({"name": name, "reason": "No valid polygons extracted"})
                continue
            
            # Convert polygon coords to flat lists for JSON
            polygon_data = []
            for poly_coords in polygons:
                polygon_data.append([[float(x), float(y)] for x, y in poly_coords])

            # Capped evenly-spaced sample sent to JS for translateRegionPolygons.
            # IMPORTANT: centroid_x/y must be computed from canvas_indices, not
            # from all cells. translateRegionPolygons computes the centroid from
            # canvas_indices on the JS side; if the stored centroid was computed
            # from all cells the delta would be nonzero even on the same embedding,
            # shifting the polygon away from its cells.
            n = len(indices)
            if n > _MAX_CANVAS_INDICES:
                step = max(1, n // _MAX_CANVAS_INDICES)
                canvas_indices = indices[::step][:_MAX_CANVAS_INDICES]
                canvas_coords = spatial[canvas_indices]
            else:
                canvas_indices = indices
                canvas_coords = coords

            regions.append({
                "name": name,
                "indices": np.asarray(canvas_indices).tolist(),
                "count": n,
                "polygons": polygon_data,
                "centroid_x": float(canvas_coords[:, 0].mean()),
                "centroid_y": float(canvas_coords[:, 1].mean()),
            })
            
        except Exception as e:
            failed.append({"name": name, "reason": str(e)})
            continue
    
    if not regions and failed:
        fail_reasons = "; ".join(f"{f['name']}: {f['reason']}" for f in failed[:5])
        return {
            "type": "error",
            "message": f"All alpha shapes failed. {fail_reasons}. Try adjusting alpha."
        }
    
    print(f"[Regions] Alpha shapes: {len(regions)} succeeded, {len(failed)} failed (alpha={alpha_val})")
    if failed:
        for f in failed[:3]:
            print(f"  ⚠ {f['name']}: {f['reason']}")

    return {
        "type": "alpha_shapes",
        "regions": regions,
        "failed": failed,
        "alpha": alpha_val,
        "total_regions": len(regions),
    }


def save_region_masks(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Save region masks (polygon geometries + cell indices) to adata.uns['region_masks'].
    
    Expects data keys:
        - groups: dict of { groupName: { selections: [regionName, ...], expanded, visible } }
        - regions: dict of { regionName: { indices: [...], visible, tool } }
        - polygons: list of { name, polygons: [[[x,y],...]], centroid_x, centroid_y }
        - metadata: { column, fill_opacity }
    """
    if adata is None:
        return {"type": "error", "message": "No adata object available"}
    
    import json as _json

    # Data comes as a single JSON payload to avoid bridge serialization issues
    payload_str = data.get("payload", "{}")
    if isinstance(payload_str, str):
        try:
            payload = _json.loads(payload_str)
        except Exception as e:
            return {"type": "error", "message": f"Failed to parse region mask data: {e}"}
    else:
        payload = payload_str

    groups_data = payload.get("groups", {})
    regions_data = payload.get("regions", {})
    polygons_data = payload.get("polygons", [])
    metadata = payload.get("metadata", {})

    # Full indices live in memory (never adata.uns): prefer _sel_idx_cache_ (all cells in
    # polygon via PIP) over _dbscan_tmp (only the seed cell type used to compute the shape).
    sel_cache = _cache_get(adata, "_sel_idx_cache_")
    dbscan_cache = _cache_get(adata, "_dbscan_tmp")

    # Build a clean structure for storage
    masks_store = {
        "metadata": {
            "column": metadata.get("column"),
            "fill_opacity": metadata.get("fill_opacity", 0.1),
            "outline_weight": metadata.get("outline_weight", 2),
            "alpha": metadata.get("alpha", 0.05),
            "sample_id": __sample_id__,
            "embedding": data.get("embedding"),  # coordinate space the polygons were computed in
        },
        "groups": {},
        "regions": {},
    }

    for gname, gdata in groups_data.items():
        masks_store["groups"][gname] = {
            "selections": gdata.get("selections", []),
            "expanded": gdata.get("expanded", True),
            "visible": gdata.get("visible", True),
        }

    # Build a lookup from polygon name to polygon data
    poly_lookup = {}
    for p in polygons_data:
        poly_lookup[p["name"]] = {
            "polygons": p.get("polygons", []),
            "centroid_x": p.get("centroid_x"),
            "centroid_y": p.get("centroid_y"),
        }

    # Point-in-polygon: capture ALL cells inside each polygon boundary.
    # Done here at save time (not at alpha-shape time) so mask generation stays fast.
    embedding_key = data.get("embedding")
    all_coords = _get_embedding_coords(adata, embedding_key)
    if all_coords is not None:
        pip_cache = {}
        for pname, pdata in poly_lookup.items():
            rings = pdata.get("polygons", [])
            if not rings:
                continue
            hit = _cells_in_rings(all_coords, rings, adata)
            if len(hit):
                pip_cache[pname] = hit
        # Merge into the in-memory cache so save-to-obs also picks up the new values
        sel_cache.update(pip_cache)
    else:
        pip_cache = {}

    # Store regions with full indices (from cache) and polygon geometry
    for rname, rdata in regions_data.items():
        # Prefer PIP result (all cells in polygon) → DBSCAN seed cache → JS-side capped sample
        full_indices = _first_nonempty(pip_cache.get(rname), sel_cache.get(rname),
                                       dbscan_cache.get(rname), rdata.get("indices", []))
        region_entry = {
            "count": int(len(full_indices)),
            "visible": rdata.get("visible", True),
            "tool": rdata.get("tool", "region"),
        }
        # Indices that PIP derived from the polygon are NOT persisted: load re-derives them
        # (cached + fast), which keeps adata.uns / the .h5ad small. Regions without a
        # polygon-derived membership keep their explicit indices.
        if rname not in pip_cache:
            region_entry["indices"] = full_indices.tolist()
        # Attach polygon data if available
        if rname in poly_lookup:
            region_entry["polygons"] = poly_lookup[rname]["polygons"]
            region_entry["centroid_x"] = poly_lookup[rname]["centroid_x"]
            region_entry["centroid_y"] = poly_lookup[rname]["centroid_y"]

        masks_store["regions"][rname] = region_entry
    
    # Save to adata.uns as a JSON string (avoids h5ad ragged array issues with polygon data)
    adata.uns["region_masks"] = _json.dumps(masks_store)
    
    total_regions = len(masks_store["regions"])
    total_groups = len(masks_store["groups"])
    total_cells = sum(r.get("count", 0) for r in masks_store["regions"].values())
    
    print(f"[Regions] Saved {total_regions} region masks ({total_groups} groups, {total_cells} cells) to adata.uns['region_masks']")
    
    return {
        "type": "region_masks_saved",
        "uns_key": "region_masks",
        "total_regions": total_regions,
        "total_groups": total_groups,
        "total_cells": total_cells,
    }


def _detect_stored_embedding(polygons_for_canvas, full_indices, adata):
    """
    Heuristic: guess the embedding that stored polygon vertices are in by comparing
    the first polygon's centroid to the coordinate ranges of all obsm keys.
    Falls back to "spatial" if unable to determine.
    """
    if not polygons_for_canvas:
        return "spatial"

    # Pick a sample polygon centroid
    entry = polygons_for_canvas[0]
    if not entry.get("polygons"):
        return "spatial"
    verts = np.array(entry["polygons"][0])
    cx, cy = verts[:, 0].mean(), verts[:, 1].mean()

    best_key = "spatial"
    best_dist = float("inf")
    name = entry["name"]
    indices = full_indices.get(name, [])
    if len(indices) == 0:
        return "spatial"

    for key in adata.obsm.keys():
        coords = np.asarray(adata.obsm[key])
        if coords.ndim < 2 or coords.shape[1] < 2:
            continue
        idx_arr = np.asarray(indices[:500], dtype=int)
        idx_arr = idx_arr[idx_arr < coords.shape[0]]
        if idx_arr.size == 0:
            continue
        center = coords[idx_arr, :2].mean(axis=0)
        dist = (cx - center[0])**2 + (cy - center[1])**2
        if dist < best_dist:
            best_dist = dist
            best_key = key

    print(f"[Regions] Detected stored polygon embedding: '{best_key}' (centroid dist²={best_dist:.1f})")
    return best_key


def _transform_polygons_to_embedding(polygons_for_canvas, full_indices, adata,
                                      source_embedding, target_embedding):
    """
    Translate stored polygon vertices from source_embedding → target_embedding space.

    For each region, the per-region translation offset is:
        offset = mean(target_coords[indices]) - mean(source_coords[indices])
    This correctly handles any source/target embedding pair (spatial, layout, umap, etc.).
    If source == target, no transform is applied.
    """
    if source_embedding == target_embedding:
        return polygons_for_canvas

    source_coords = _get_embedding_coords(adata, source_embedding)
    target_coords = _get_embedding_coords(adata, target_embedding)

    if source_coords is None or target_coords is None:
        print(f"[Regions] Cannot transform polygons: missing '{source_embedding}' or '{target_embedding}' coords")
        return polygons_for_canvas

    n_cells = min(source_coords.shape[0], target_coords.shape[0])

    transformed = []
    for entry in polygons_for_canvas:
        name = entry["name"]
        indices = full_indices.get(name, [])
        if len(indices) == 0 or not entry.get("polygons"):
            transformed.append(entry)
            continue

        idx_arr = np.asarray(indices, dtype=int)
        idx_arr = idx_arr[idx_arr < n_cells]
        if idx_arr.size == 0:
            transformed.append(entry)
            continue

        src_center = source_coords[idx_arr].mean(axis=0)
        tg_center = target_coords[idx_arr].mean(axis=0)
        offset = tg_center - src_center

        new_polygons = []
        for ring in entry["polygons"]:
            new_ring = [[v[0] + float(offset[0]), v[1] + float(offset[1])] for v in ring]
            new_polygons.append(new_ring)

        transformed.append({
            **entry,
            "polygons": new_polygons,
            "centroid_x": float(tg_center[0]),
            "centroid_y": float(tg_center[1]),
        })

    return transformed


def load_region_masks(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Load region masks from adata.uns and return all at once.

    data["source"] picks the uns key; format is auto-detected by content.
    data["embedding"] is the current embedding key from JS (used to transform
    polygon vertices from spatial space into the current view's coordinate space).
    JS handles progressive rendering client-side for the progress bar.
    """
    import json as _json

    if adata is None:
        return {"type": "error", "message": "No adata object available"}

    source = data.get("source", "region_masks")
    embedding = data.get("embedding", None)  # current view's embedding key from JS
    raw = adata.uns.get(source)
    if raw is None:
        return {"type": "error", "message": f"No saved masks found in adata.uns['{source}']"}
    try:
        masks_store = _json.loads(raw) if isinstance(raw, str) else raw
    except Exception as e:
        return {"type": "error", "message": f"Failed to parse masks from '{source}': {e}"}

    _MAX_IDX = 2000  # cap per region sent to JS (keeps payload small)

    print(f"[Regions] Loading masks from adata.uns['{source}'] (embedding='{embedding}')")
    groups = masks_store.get("groups", {})

    if "selections" in masks_store:
        raw_items = masks_store.get("selections", {})
        full_indices = {n: np.asarray(s.get("indices", []), dtype=np.int64) for n, s in raw_items.items()}
        regions = {
            n: {"indices": idx[:_MAX_IDX].tolist(), "count": len(idx), "visible": True, "tool": "region"}
            for n, idx in full_indices.items()
        }
        polygons_for_canvas = []
        metadata = {"fill_opacity": 0.1}
    else:
        raw_regions = masks_store.get("regions", {})
        metadata = masks_store.get("metadata", {})
        full_indices = {}
        derive_coords = None
        for n, r in raw_regions.items():
            if "indices" in r:
                full_indices[n] = np.asarray(r["indices"], dtype=np.int64)
            elif r.get("polygons"):
                # Slim format: membership is derived from the polygon in the embedding it was drawn in
                if derive_coords is None:
                    derive_coords = _get_embedding_coords(adata, metadata.get("embedding"))
                full_indices[n] = (_cells_in_rings(derive_coords, r["polygons"], adata)
                                   if derive_coords is not None else np.empty(0, dtype=np.int64))
            else:
                full_indices[n] = np.empty(0, dtype=np.int64)
        regions = {
            n: {"indices": full_indices[n][:_MAX_IDX].tolist(), "count": len(full_indices[n]), "visible": r.get("visible", True), "tool": r.get("tool", "region")}
            for n, r in raw_regions.items()
        }
        polygons_for_canvas = [
            {"name": n, "polygons": r["polygons"],
             "centroid_x": r.get("centroid_x"), "centroid_y": r.get("centroid_y"),
             "indices": full_indices[n][:_MAX_IDX].tolist()}
            for n, r in raw_regions.items() if r.get("polygons")
        ]

    # Transform polygon vertices from stored embedding → current embedding if they differ
    stored_embedding = metadata.get("embedding") or _detect_stored_embedding(
        polygons_for_canvas, full_indices, adata
    )
    if embedding and stored_embedding and stored_embedding != embedding and polygons_for_canvas:
        print(f"[Regions] Transforming polygons: '{stored_embedding}' → '{embedding}'")
        polygons_for_canvas = _transform_polygons_to_embedding(
            polygons_for_canvas, full_indices, adata,
            source_embedding=stored_embedding,
            target_embedding=embedding,
        )

    # Cache full indices server-side (memory only) for save-to-obs operations
    _cache_set(adata, "_sel_idx_cache_", full_indices)

    total_regions = len(regions)
    total_groups = len(groups)
    print(f"[Regions] Loaded {total_regions} regions in {total_groups} groups")

    return {
        "type": "region_masks_loaded",
        "groups": groups,
        "regions": regions,
        "polygons": polygons_for_canvas,
        "metadata": metadata,
        "total_regions": total_regions,
        "total_groups": total_groups,
    }


def recompute_region_polygons(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Recompute alpha shape polygons for existing regions using current coordinates.
    
    Called when layout/embedding changes so region masks track their cells.
    
    Expects data keys:
        - regions: list of { name, indices } — the region cell indices
        - alpha: alpha parameter for alpha shapes
        - embedding: current embedding key (e.g., "spatial", "X_umap") or null for current
    """
    if adata is None:
        return {"type": "error", "message": "No adata object available"}
    
    from alphashape import alphashape as compute_alphashape
    from shapely.geometry import Polygon, MultiPolygon
    
    # Parse payload (same pattern as save)
    payload_str = data.get("payload", "{}")
    if isinstance(payload_str, str):
        import json as _json
        try:
            payload = _json.loads(payload_str)
        except Exception as e:
            return {"type": "error", "message": f"Failed to parse recompute data: {e}"}
    else:
        payload = payload_str
    
    regions_list = payload.get("regions", [])
    alpha_val = float(payload.get("alpha", 0.05))
    embedding = payload.get("embedding", None)
    
    # Get the coordinates from the current embedding
    if embedding and embedding in adata.obsm:
        spatial = np.array(adata.obsm[embedding])[:, :2]
    elif "spatial" in adata.obsm:
        spatial = np.array(adata.obsm["spatial"])[:, :2]
    elif "X_spatial" in adata.obsm:
        spatial = np.array(adata.obsm["X_spatial"])[:, :2]
    else:
        # Try the first available embedding
        for key in adata.obsm.keys():
            if adata.obsm[key].shape[1] >= 2:
                spatial = np.array(adata.obsm[key])[:, :2]
                break
        else:
            return {"type": "error", "message": "No valid coordinate embedding found"}
    
    print(f"[Regions] Recomputing {len(regions_list)} region polygons with alpha={alpha_val}")

    # Load full indices from caches — JS may send capped (2000) indices, but full set is better
    import json as _json
    full_idx_cache = {}
    for src_key in ("_sel_idx_cache_", "_dbscan_tmp"):
        full_idx_cache.update(_cache_get(adata, src_key))

    results = []
    failed = []

    for region in regions_list:
        name = region["name"]
        # Prefer full cached indices over the (possibly capped) JS-sent ones
        indices = _first_nonempty(full_idx_cache.get(name), region["indices"])

        if len(indices) < 3:
            failed.append({"name": name, "reason": f"Too few cells ({len(indices)})"})
            continue

        coords = spatial[indices]
        
        try:
            shape = compute_alphashape(coords, alpha=alpha_val)
            
            if shape is None or shape.is_empty:
                failed.append({"name": name, "reason": "Empty alpha shape"})
                continue
            
            polygons_list = []
            geoms = [shape] if isinstance(shape, Polygon) else (shape.geoms if isinstance(shape, MultiPolygon) else [])
            
            for geom in geoms:
                if isinstance(geom, Polygon) and not geom.is_empty:
                    exterior = list(geom.exterior.coords)
                    polygons_list.append([[float(x), float(y)] for x, y in exterior])
            
            if polygons_list:
                cx = float(coords[:, 0].mean())
                cy = float(coords[:, 1].mean())
                results.append({
                    "name": name,
                    "polygons": polygons_list,
                    "centroid_x": cx,
                    "centroid_y": cy,
                    "indices": np.asarray(indices).tolist(),
                })
            else:
                failed.append({"name": name, "reason": "No valid polygons"})
                
        except Exception as e:
            failed.append({"name": name, "reason": str(e)})
    
    print(f"[Regions] Recomputed: {len(results)} succeeded, {len(failed)} failed")
    
    return {
        "type": "region_polygons_recomputed",
        "regions": results,
        "failed": failed,
        "alpha": alpha_val,
        "total_regions": len(results),
    }


def recapture_region_cells(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Re-derive cell membership for loaded polygon masks using point-in-polygon testing.

    This is called after importing masks to find all cells whose coordinates fall
    within each stored polygon boundary in the current embedding coordinate space.
    Avoids recomputing alpha shapes from scratch.

    Expects data keys (JSON in data["payload"]):
        - polygons: list of { name, polygons: [[[x,y],...]] }
        - embedding: current embedding key (e.g., "X_TMA_grid", "spatial")
    """
    from matplotlib.path import Path as MplPath

    if adata is None:
        return {"type": "error", "message": "No adata object available"}

    import json as _json
    payload_str = data.get("payload", "{}")
    try:
        payload = _json.loads(payload_str) if isinstance(payload_str, str) else payload_str
    except Exception as e:
        return {"type": "error", "message": f"Failed to parse recapture payload: {e}"}

    polygons_list = payload.get("polygons", [])
    embedding = payload.get("embedding", None)

    if not polygons_list:
        return {"type": "error", "message": "No polygons provided for recapture"}

    coords = _get_embedding_coords(adata, embedding)
    if coords is None:
        return {"type": "error", "message": "No valid coordinate embedding found"}

    all_coords = coords  # shape (n_cells, 2)
    n_cells = all_coords.shape[0]

    print(f"[Regions] Recapturing cells for {len(polygons_list)} masks using embedding='{embedding}' ({n_cells} total cells)")

    results = {}
    failed = []

    for entry in polygons_list:
        name = entry.get("name", "")
        poly_rings = entry.get("polygons", [])  # list of rings, each a list of [x, y]

        if not poly_rings:
            failed.append({"name": name, "reason": "No polygon vertices"})
            continue

        # Union of all rings: a cell is "inside" if it's inside ANY ring
        indices = _cells_in_rings(all_coords, poly_rings, adata)
        count = len(indices)

        if count == 0:
            failed.append({"name": name, "reason": "No cells found within polygon"})
            continue

        cx = float(all_coords[indices, 0].mean())
        cy = float(all_coords[indices, 1].mean())
        results[name] = {
            "indices": indices.tolist(),
            "count": count,
            "centroid_x": cx,
            "centroid_y": cy,
        }

    # Update _sel_idx_cache_ with the newly recaptured full indices
    _cache_get(adata, "_sel_idx_cache_").update(
        {name: np.asarray(rd["indices"], dtype=np.int64) for name, rd in results.items()})

    print(f"[Regions] Recaptured: {len(results)} succeeded, {len(failed)} failed")

    return {
        "type": "region_cells_recaptured",
        "results": results,
        "failed": failed,
        "total_recaptured": len(results),
    }


# ────────────────────────────────────────────────────────────
#  Manual Selection Masks — save/load to adata.uns['manual_masks']
# ────────────────────────────────────────────────────────────

def save_manual_masks(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Save manual selection masks (cell indices per selection) to adata.uns['manual_masks'].
    Supports delta-encoded indices (compressed=true) for efficient widget bridge transport.
    """
    if adata is None:
        return {"type": "error", "message": "No adata object available"}
    
    payload_str = data.get("payload", "{}")
    print(f"[Manual] Raw payload length: {len(payload_str) if isinstance(payload_str, str) else 'not string'}")
    
    if isinstance(payload_str, str):
        import json as _json
        try:
            payload = _json.loads(payload_str)
        except Exception as e:
            return {"type": "error", "message": f"Failed to parse manual mask data: {e}"}
    else:
        payload = payload_str
    
    groups_data = payload.get("groups", {})
    selections_data = payload.get("selections", {})
    compressed = payload.get("compressed", False)
    
    print(f"[Manual] Parsed payload: {len(groups_data)} groups, {len(selections_data)} selections, compressed={compressed}")
    
    # Canvas's resolveEmbeddingKey() is authoritative — controls may have stale STATE.currentEmbedding
    canvas_embedding = data.get("embedding")
    payload_embedding = payload.get("embedding")
    saved_embedding = canvas_embedding or payload_embedding
    print(f"[Manual] save_manual_masks: canvas_emb='{canvas_embedding}', payload_emb='{payload_embedding}', stored='{saved_embedding}'")

    masks_store = {
        "metadata": {
            "sample_id": __sample_id__,
            "embedding": saved_embedding,
        },
        "groups": {},
        "selections": {},
    }
    
    for gname, gdata in groups_data.items():
        masks_store["groups"][gname] = {
            "selections": gdata.get("selections", []),
            "expanded": gdata.get("expanded", True),
        }
    
    for sname, sdata in selections_data.items():
        if compressed and "deltas" in sdata:
            # Decode delta-encoded indices
            deltas_str = sdata["deltas"]
            if deltas_str:
                # First delta is the absolute first index; the rest are diffs.
                deltas = [int(x) for x in deltas_str.split(",")]
                indices = []
                val = 0
                for i, d in enumerate(deltas):
                    val = d if i == 0 else val + d
                    indices.append(val)
            else:
                indices = []
        else:
            indices = sdata.get("indices", [])

        masks_store["selections"][sname] = {
            "indices": indices,
            "tool": (sdata.get("tool") or "polygon").replace("manual", "polygon"),
            "path": sdata.get("path", []),  # polygon path for layout tracking
        }
    
    import json as _json
    adata.uns["manual_masks"] = _json.dumps(masks_store)
    
    total_selections = len(masks_store["selections"])
    total_groups = len(masks_store["groups"])
    total_cells = sum(len(s.get("indices", [])) for s in masks_store["selections"].values())
    
    print(f"[Manual] Saved {total_selections} selections ({total_groups} groups, {total_cells} cells) to adata.uns['manual_masks']")
    
    return {
        "type": "manual_masks_saved",
        "uns_key": "manual_masks",
        "total_selections": total_selections,
        "total_groups": total_groups,
        "total_cells": total_cells,
    }


def load_manual_masks(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Load manual selection masks from adata.uns and return all at once.

    data["source"] picks the uns key; format is auto-detected by content.
    data["embedding"] is the current embedding key from JS — used to transform
    stored polygon paths to the current coordinate space.

    If the source is region_masks format (has "regions" key with polygon geometry),
    the stored polygons are translated source_embedding → current_embedding using
    per-region cell-index offsets. No convex hull computation is done.
    """
    import json as _json

    if adata is None:
        return {"type": "error", "message": "No adata object available"}

    source = data.get("source", "manual_masks")
    current_embedding = data.get("embedding", None)
    raw = adata.uns.get(source)
    if raw is None:
        return {"type": "error", "message": f"No saved masks found in adata.uns['{source}']"}
    try:
        masks_store = _json.loads(raw) if isinstance(raw, str) else raw
    except Exception as e:
        return {"type": "error", "message": f"Failed to parse masks from '{source}': {e}"}

    _MAX_IDX = 2000  # cap per selection sent to JS (keeps payload small)

    stored_embedding = masks_store.get("metadata", {}).get("embedding")
    print(f"[Manual] Loading masks from adata.uns['{source}'] "
          f"(stored_embedding='{stored_embedding}', current='{current_embedding}')")
    groups = masks_store.get("groups", {})

    # ── Detect format ─────────────────────────────────────────────────────────
    if "regions" in masks_store:
        # region_masks format: has polygon geometry per region
        raw_regions = masks_store.get("regions", {})
        full_indices = {n: r.get("indices", []) for n, r in raw_regions.items()}
        tool_map = {n: "polygon" for n in raw_regions}
        # Build polygon entries in the same shape _transform_polygons_to_embedding expects
        polygons_for_transform = [
            {"name": n, "polygons": r["polygons"],
             "centroid_x": r.get("centroid_x"), "centroid_y": r.get("centroid_y"),
             "indices": full_indices[n][:_MAX_IDX]}
            for n, r in raw_regions.items() if r.get("polygons")
        ]
        has_polygon_data = True
    else:
        raw_selections = masks_store.get("selections", {})
        full_indices = {n: s.get("indices", []) for n, s in raw_selections.items()}
        tool_map = {n: (s.get("tool") or "polygon").replace("manual", "polygon") for n, s in raw_selections.items()}
        # Extract saved polygon paths (saved since v2 of manual_masks format)
        saved_paths = {n: s["path"] for n, s in raw_selections.items() if s.get("path")}
        if saved_paths:
            polygons_for_transform = [
                {"name": n, "polygons": [path], "centroid_x": None, "centroid_y": None}
                for n, path in saved_paths.items()
            ]
            has_polygon_data = True
        else:
            polygons_for_transform = []
            has_polygon_data = False

    # ── Transform stored polygons to current embedding ────────────────────────
    path_map: Dict[str, list] = {}
    effective_path_embedding = stored_embedding  # coordinate space the path will be returned in
    if has_polygon_data and current_embedding and polygons_for_transform:
        if not stored_embedding:
            stored_embedding = _detect_stored_embedding(polygons_for_transform, full_indices, adata)
            effective_path_embedding = stored_embedding

        # Always verify the stored embedding by comparing polygon centroid to actual cell positions.
        # This catches masks saved with wrong metadata (e.g. path in posLayout coords but
        # stored_embedding='spatial' because STATE.currentEmbedding was stale at save time).
        detected_embedding = _detect_stored_embedding(polygons_for_transform, full_indices, adata)
        if detected_embedding != stored_embedding:
            # Check if they resolve to the same coordinate array (e.g. "spatial" vs "X_spatial")
            stored_coords = _get_embedding_coords(adata, stored_embedding)
            detected_coords = _get_embedding_coords(adata, detected_embedding)
            functionally_same = (
                stored_coords is not None and detected_coords is not None
                and stored_coords.shape == detected_coords.shape
                and np.allclose(stored_coords[:min(50, len(stored_coords))],
                                detected_coords[:min(50, len(detected_coords))], atol=1e-3)
            )
            if not functionally_same:
                print(f"[Manual] Metadata says embedding='{stored_embedding}' but centroid detection says '{detected_embedding}' — using detected")
                stored_embedding = detected_embedding
                effective_path_embedding = detected_embedding

        if stored_embedding != current_embedding:
            print(f"[Manual] Transforming polygon paths: '{stored_embedding}' → '{current_embedding}'")
            polygons_for_transform = _transform_polygons_to_embedding(
                polygons_for_transform, full_indices, adata,
                source_embedding=stored_embedding,
                target_embedding=current_embedding,
            )
            effective_path_embedding = current_embedding

        # Build path_map: first ring of each polygon as the editable path
        for entry in polygons_for_transform:
            if entry.get("polygons"):
                path_map[entry["name"]] = [[float(v[0]), float(v[1])]
                                            for v in entry["polygons"][0]]

    # Cache full indices server-side
    _cache_set(adata, "_sel_idx_cache_", full_indices)

    # Build selections for the JS payload.
    selections = {}
    for n, idx in full_indices.items():
        if n in path_map:
            # Include both path and ALL saved indices — JS uses indices directly (no batch capture)
            # and uses path only for drawing the polygon outline.
            # path_embedding tells JS what coordinate space the path is in so it can
            # transform it to the current embedding if needed.
            sel = {
                "indices": idx,
                "count": len(idx),
                "tool": tool_map[n],
                "path": path_map[n],
                "path_embedding": effective_path_embedding,
            }
        else:
            # No polygon stored — fall back to saved indices (no cap: need complete set)
            sel = {
                "indices": idx,
                "count": len(idx),
                "tool": tool_map[n],
            }
        selections[n] = sel

    total_selections = len(selections)
    total_groups = len(groups)
    print(f"[Manual] Loaded {total_selections} selections ({len(path_map)} with paths, "
          f"path_embedding='{effective_path_embedding}', current='{current_embedding}')")

    return {
        "type": "manual_masks_loaded",
        "groups": groups,
        "selections": selections,
        "total_selections": total_selections,
        "total_groups": total_groups,
    }


def transform_manual_paths(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Transform manual selection polygon paths from one embedding to another.

    Used when the user switches to a different layout/embedding and existing
    manual selection paths need to be repositioned to match the new coordinate space.

    Expects data keys:
        - selections: list of {name, path: [[x,y],...], tool, indices: [int,...]}
        - source_embedding: embedding key the paths are currently in
        - target_embedding: embedding key to transform paths into

    Returns:
        {type: "manual_paths_transformed", selections: [{name, path, tool}]}
    """
    if adata is None:
        return {"type": "error", "message": "No adata object available"}

    import json as _json

    raw = data.get("selections", [])
    if isinstance(raw, str):
        try:
            raw = _json.loads(raw)
        except Exception as e:
            return {"type": "error", "message": f"Failed to parse selections: {e}"}

    source_embedding = data.get("source_embedding")
    target_embedding = data.get("target_embedding")

    if not source_embedding or not target_embedding:
        return {"type": "error", "message": "source_embedding and target_embedding are required"}

    if source_embedding == target_embedding:
        return {
            "type": "manual_paths_transformed",
            "selections": [{"name": s["name"], "path": s["path"], "tool": s.get("tool", "polygon")} for s in raw],
        }

    # Wrap into the format _transform_polygons_to_embedding expects
    # polygons = list of {name, polygons: [[ring]], centroid_x, centroid_y}
    # full_indices = {name: [int, ...]}
    polygons_for_canvas = [
        {
            "name": s["name"],
            "polygons": [s["path"]],   # each path is a single ring
            "centroid_x": None,
            "centroid_y": None,
        }
        for s in raw
    ]
    full_indices = {s["name"]: s.get("indices", []) for s in raw}
    tool_map = {s["name"]: s.get("tool", "polygon") for s in raw}

    print(f"[Manual] Transforming {len(raw)} selection paths: '{source_embedding}' → '{target_embedding}'")
    transformed = _transform_polygons_to_embedding(
        polygons_for_canvas, full_indices, adata,
        source_embedding=source_embedding,
        target_embedding=target_embedding,
    )

    result_selections = []
    for entry in transformed:
        name = entry["name"]
        new_path = [[float(v[0]), float(v[1])] for v in entry["polygons"][0]] if entry.get("polygons") else []
        result_selections.append({"name": name, "path": new_path, "tool": tool_map.get(name, "polygon")})

    return {
        "type": "manual_paths_transformed",
        "selections": result_selections,
    }


def rename_region_mask(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Rename a region mask in all server-side caches so that save-to-obs and
    save-to-uns keep working after a JS-side rename.

    Expects data keys:
        - old_name: current (old) region name
        - new_name: desired new region name
    """
    import json as _json

    if adata is None:
        return {"type": "error", "message": "No adata object available"}

    old_name = data.get("old_name", "")
    new_name = data.get("new_name", "")

    if not old_name or not new_name or old_name == new_name:
        return {"type": "rename_region_mask_ok", "old_name": old_name, "new_name": new_name}

    # In-memory flat caches: {name: indices}
    for key in ("_dbscan_tmp", "_sel_idx_cache_"):
        cache = _cache_get(adata, key)
        if old_name in cache:
            cache[new_name] = cache.pop(old_name)

    # Patch region_masks uns store: regions dict is {name: {...}}
    raw_masks = adata.uns.get("region_masks")
    if raw_masks is not None:
        try:
            masks_store = _json.loads(raw_masks) if isinstance(raw_masks, str) else raw_masks
            regions = masks_store.get("regions", {})
            if old_name in regions:
                regions[new_name] = regions.pop(old_name)
                # Also update group membership
                for gdata in masks_store.get("groups", {}).values():
                    gdata["selections"] = [
                        new_name if s == old_name else s
                        for s in gdata.get("selections", [])
                    ]
                adata.uns["region_masks"] = _json.dumps(masks_store)
        except Exception:
            pass

    print(f"[RegionRename] '{old_name}' → '{new_name}' updated in server caches")
    return {"type": "rename_region_mask_ok", "old_name": old_name, "new_name": new_name}


def save_region_group_to_obs(data: Dict, adata=None, __sample_idx=None, __sample_id__=None, **kwargs) -> Dict:
    """
    Write a region group's cell assignments to adata.obs as a categorical column.

    Looks up full cell indices server-side (DBSCAN cache → region_masks fallback)
    so the JS-side 2000-cap on canvas_indices never truncates the result.

    Expects data keys:
        - group_name: name of the obs column to create
        - region_names: list of region names in the group
    """
    import json as _json

    if adata is None:
        return {"type": "error", "message": "No adata object available"}

    group_name = data.get("group_name", "")
    region_names = data.get("region_names", [])

    if not group_name:
        return {"type": "error", "message": "No group_name provided"}
    if not region_names:
        return {"type": "error", "message": "No region_names provided"}

    # Parse polygon geometry sent from JS (one entry per region in this group)
    raw_polygons = data.get("polygons", "[]")
    try:
        polygons_list = _json.loads(raw_polygons) if isinstance(raw_polygons, str) else (raw_polygons or [])
    except Exception:
        polygons_list = []
    poly_lookup = {p["name"]: p.get("polygons", []) for p in polygons_list}

    # Get embedding coordinates for point-in-polygon test
    embedding_key = data.get("embedding")
    all_coords = _get_embedding_coords(adata, embedding_key)

    # Fallback caches (only parsed if some region has no polygon geometry — they can be
    # tens of MB of JSON, so never parse them on the fast path).
    _fallback = {}

    def _fallback_indices(rname):
        if not _fallback:
            raw = adata.uns.get("region_masks")
            try:
                masks_store = (_json.loads(raw) if isinstance(raw, str) else raw) or {}
            except Exception:
                masks_store = {}
            _fallback["sel"] = _cache_get(adata, "_sel_idx_cache_")
            _fallback["db"] = _cache_get(adata, "_dbscan_tmp")
            _fallback["masks"] = {n: r.get("indices", []) for n, r in masks_store.get("regions", {}).items()}
        return _first_nonempty(_fallback["sel"].get(rname), _fallback["db"].get(rname),
                               _fallback["masks"].get(rname))

    n_cells = adata.n_obs
    codes = np.full(n_cells, -1, dtype=np.int32)
    labeled_names = list(dict.fromkeys(region_names))
    total_labeled = 0

    for rname in region_names:
        rings = poly_lookup.get(rname, [])
        indices = None

        # Primary: PIP against ALL cells using polygon geometry from JS
        if rings and all_coords is not None:
            hit = _cells_in_rings(all_coords, rings, adata)
            if len(hit):
                indices = hit

        # Fallbacks when no polygon geometry available
        if indices is None:
            indices = _fallback_indices(rname)

        if len(indices) == 0:
            print(f"[RegionToObs] Warning: no indices found for region '{rname}'")
            continue

        idx_arr = np.asarray(indices, dtype=np.int64)
        idx_arr = idx_arr[(idx_arr >= 0) & (idx_arr < n_cells)]
        codes[idx_arr] = labeled_names.index(rname)
        total_labeled += len(idx_arr)

    adata.obs[group_name] = pd.Categorical.from_codes(
        codes, categories=pd.Index(labeled_names, dtype=object)).remove_unused_categories()

    labeled_count = int((codes >= 0).sum())
    print(f"[RegionToObs] Saved '{group_name}' to adata.obs: {labeled_count} cells labeled across {len(region_names)} regions")

    return {
        "type": "region_group_obs_saved",
        "group_name": group_name,
        "labeled_cells": labeled_count,
        "region_count": len(region_names),
    }
