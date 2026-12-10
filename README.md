# TRACE: a benchmark for V2X misbehavior detection

Code, per-run results and LaTeX source for the TRACE benchmark paper (under submission; please do not redistribute).

| Folder | Content |
|---|---|
| `code/` | `core.py` (node table, graph-context features, five split protocols, six detectors), `analyze.py` (all tables), `figs.py` (paper figures), job lists and run scripts for the 312 runs |
| `code/runs/` | per-run JSON results (metrics and timing) |
| `code/results/` | `tables.md` and `summary.json` used in the paper |
| `paper/` | Overleaf project (`main.tex` and section files, `references.bib`, figures) and the compiled PDF |
| `data/` | `download_data.sh`: where to get the inputs and a layout check. No data is stored in git. |

## Data

TRACE reads three cached window graphs from the AMIN pipeline, placed in `data/graphs/`:
`veremi_ext_1416_v2.pt`, `intas_urban_v2.pt`, `intas_highway_v2.pt` (about 0.9 GB together).
Copy them from `AMIN_data_graphs.zip` in the AMIN release, or rebuild them from VeReMi-Extension and
VeReMi NextGen with the AMIN code. Run `bash data/download_data.sh` for sources and a check.

## Running

```bash
git clone <AMIN repository>  ../AMIN      # GNN layers and metrics come from the amin package
export AMIN_DIR=../AMIN                    # default: ./amin_src (folder holding the amin package)
pip install -r ../AMIN/requirements.txt lightgbm
python code/run_all.py                     # 4 parallel CPU workers, writes code/out/ (any OS)
python code/analyze.py                     # tables -> code/results/
python code/figs.py                        # figures -> paper/figures/
```

Score files (`.npz`) are not in the repository because of their size; rerunning regenerates them.
