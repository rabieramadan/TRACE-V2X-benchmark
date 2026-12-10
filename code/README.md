# TRACE benchmark code

core.py     node table, graph-context features, the five split protocols, the six detectors (one job = protocol,model,seed)
analyze.py  all tables: protocols, NextGen, prevalence, per-attack, micro vs macro, leave-one-family-out, cost, run-level bootstrap, feature families
figs.py     paper figures from results/summary.json
jobs*.txt, runall*.sh  the exact job lists that produced the 312 runs (4 parallel CPU workers)
runs/       per-run JSON results (metrics, timing). Score files (.npz) are not included because of size; rerun to regenerate.
results/    tables.md and summary.json used in the paper

Inputs: the cached window graphs veremi_ext_1416_v2.pt, intas_urban_v2.pt and intas_highway_v2.pt from
AMIN_data_graphs.zip, and the AMIN code (amin/ package) on the Python path for the GNN layers and metrics.
