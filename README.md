# PyAV: Py AnnData Visualizer

An interactive viewer for AnnData objects that runs inside Jupyter. Inspired by Xenium Explorer, Napari, and CellxGene. Built to run in browser via Jupyter Notebooks.

<p align="center">
  <img src="img/demo_hc.gif" width="800">
</p>

## Install

```bash
conda create -n pyav python=3.10
conda activate pyav
mamba install -c conda-forge scanpy squidpy jupyterlab ipywidgets
pip install git+https://github.com/Zach-Sten/py_anndata_visualizer.git
```

## Quick start

To start, take any AnnData object with or without coordinates in `adata.obsm['spatial']`. Embeddings such as `X_umap` and `X_pca` are picked up if present.

```python
import scanpy as sc
import py_anndata_visualizer as pyav
adata = sc.read_h5ad("your_data.h5ad")
pyav.create_adata_interface(adata)
```

For a large dataset, subset to one tissue section first. See `example_notebook.ipynb` for a full example.

## Highlights

- **3D view**: press `O` to turn any 2D layout (spatial, UMAP, tSNE) into 3D with the stack tool. Embeddings with three or more dimensions use their first three.
- **Spatial heatmap ribbon**: add genes, click **+ Heatmap**, then **Edit Ribbon**. Click to set the start (S) and end (E), then drag the control points and width handles. A panel below the plot shows mean expression per bin along the ribbon (5 to 500 bins). Toggle cell categories to filter.
- **Stacked bar plots**: see the proportion of each Color By category in the loaded sample, and export the result.

## Getting started:

- **Color by annotations**: enter an `adata.obs` column (e.g. `cell_type`) and click Apply. Toggle categories in the legend. Colors can be saved back to `adata.uns`.
- **Color by gene**: type a gene name and click Add Gene. Drag genes into a group to color by their combined expression.
- **Switch layouts**: Spatial, UMAP, PCA, or any `adata.obsm` embedding. Press `O` for a 3D view.
- **Select cells**: lasso, rectangle, polygon, or circle. Group selections and save them as a new `adata.obs` column.
- **Regions**: outline large tissue areas from a cell type using DBSCAN clustering and alpha shapes.
- **Spatial heatmap**: draw a ribbon across the tissue to see how gene expression changes along it.
- **Stacked bar plots**: see the proportion of each category in the loaded sample.

## Controls

| Action | How |
|--------|-----|
| Zoom | Mouse wheel or trackpad pinch |
| Pan | Click and drag |
| Reset zoom | Double-click |
| Point size | Slider or `←` `→` |
| Rotate | Press `R`, move the mouse, click to lock. Press `R` twice to reset |
| 3D orbit | Press `O`. Press `O` again and double-click to reset |
| Export image | Camera button |

Only visible points can be selected, so hidden categories are skipped.

## Saving your work

| What | Where it is saved |
|------|-------------------|
| Color schemes | `adata.uns['{column}_colors']` |
| Custom layouts | `adata.obsm['X_{name}']` |
| Selection groups | `adata.obs['{group name}']` |
| Manual selections | `adata.uns['manual_masks']` |
| Region masks | `adata.uns['region_masks']` |

Each is saved with its own Save button in the sidebar. Changes live in your in-memory `adata`, so write it out with `adata.write_h5ad(...)` to keep them.

## Troubleshooting

- **Controls not loading or "model not found" errors**: restart the kernel, hard refresh the browser (Cmd+Shift+R), and re-run.
- **Slow with a big dataset**: cells load in chunks. Lower `chunk_size` in `create_adata_interface()`, or subset the data first.
- **Anything else**: pass `debug=True` and open the browser console (F12) to see logs.

## Known issues

- Region and manual masks don't follow cores when switching layouts.
- Chunk loading can stall on very large datasets.
- The heatmap can reappear when recoloring cells.
- The canvas sometimes needs a click at the bottom to fill the window.

## Contact

Questions or feedback: open a GitHub issue or email zach.stensland@ucsf.edu.
