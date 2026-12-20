# TRACE: a leakage-aware benchmark for V2X misbehavior detection

Code, per-run results, multi-city simulation setup and LaTeX source for the paper
*TRACE: Benchmarking V2X Misbehavior Detectors Under Realistic Attacker Shares, Unseen Attacks and Unseen Cities*
(R. A. Ramadan, A. Heidari, R. Passerone; submitted to IEEE Transactions on Vehicular Technology). Please do not redistribute before publication.

| Folder | Content |
|---|---|
| `code/` | `core.py` (node table, graph-context features, split protocols, six detectors), `analyze.py` (tables), `figs.py` (figures), `run_all.py` and job lists for the VeReMi-Extension and VeReMi NextGen runs |
| `code/runs/`, `code/results/` | per-run JSON results; `tables.md` and `summary.json` used in the paper |
| `city/` | TRACE on the five simulated cities: `code/city_bench.py` (city, cross-city and pooled protocols, input variants), `analyze_city.py`, `make_city_tex.py`, job lists and run scripts; `runs/` per-run JSON; `results/` tables and summary |
| `simulations/` | Simulation setup as run: OMNeT++ scenario files and per-city configuration (`trace_scenarios/`), build and run tools (`tools/`), and `veins-f2md-trace.patch` (RSSI/SNR/CBR logging). SUMO 1.18.0, OMNeT++ 5.6.2, Veins 5.0 (veins-f2md 340e3cb), F2MD e8ac8c5 |
| `paper/` | Overleaf project (`main.tex`, section files, `references.bib`, `IEEEtran.cls`, figures, `supplement.tex`), the compiled paper and the compiled Supplementary Material |
| `data/` | `download_data.sh`: where to get the inputs and a layout check. No data is stored in git |

## Data

- VeReMi-Extension and VeReMi NextGen window graphs (`veremi_ext_1416_v2.pt`, `intas_urban_v2.pt`, `intas_highway_v2.pt`) go in `data/graphs/`; see `data/download_data.sh`.
- City window graphs (`{luxembourg,monaco,bologna,cologne,muscat}_{v2,v3}.pt`) go in `data/city_graphs/`. They are shared with reviewers on request, or rebuilt with `simulations/` (SUMO scenario inputs are the public LuST, MoST, Bologna and TAPASCologne scenarios; Muscat is built from OpenStreetMap with `simulations/tools/muscat_build.sh`).

## Running

```bash
git clone <AMIN repository> ../AMIN        # GNN layers and metrics come from the amin package
export AMIN_DIR=../AMIN                     # default: ./amin_src
pip install -r requirements.txt
python code/run_all.py                      # VeReMi runs (4 CPU workers) -> code/out/
python code/analyze.py && python code/figs.py
bash city/code/runall_city.sh               # city runs -> city/runs/ (also runall_enh*.sh, runall_muscat.sh)
python city/code/analyze_city.py && python city/code/make_city_tex.py
```

Score files (`.npz`) are not in git because of their size; rerunning regenerates them.

## PyCharm

Open the repository folder in PyCharm (File > Open). The `.idea/` folder adds seven run configurations: a quick check, all VeReMi runs, VeReMi tables and figures, city tables, city LaTeX tables and figure, and one city run. Set the project interpreter to an environment with `requirements.txt` installed, and point `AMIN_DIR` in the configurations at your AMIN clone if it is not in `./amin_src`.
