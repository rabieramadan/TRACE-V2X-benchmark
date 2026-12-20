# TRACE on the multi-city simulations

code/city_bench.py   protocols for city data (city:<c>, xcity:<c>, lofo:<fam> on pooled cities, random, pseudo, chrono)
                     and input variants (_rl no radio levels, _cn per-city normalization, _wn window-centred radio;
                     --feats mobility+crypto+protocol = no radio family). Reuses core.py (unchanged TRACE detectors).
code/analyze_city.py all tables -> results/tables.md and results/summary.json
code/make_city_tex.py LaTeX tables and fig_xcity.pdf for the paper
code/jobs_*.txt, runall_*.sh  exact job lists (4 parallel CPU workers)
out_city/            per-run JSON + score files (.npz). Names: c3 = 4 published cities v3 features, c2 = same v2,
                     c5 = 4 cities + Muscat v3, c6 = same v2; suffixes -rl, -cn, -wn, -mobility+crypto+protocol = input variants.
Inputs: graphs/{city}_{v2,v3}.pt in paper_package/trace_simulations/graphs/ and the AMIN code (amin/ package) with
the TRACE simulation patches (AMIN_TRACE_simulations.zip, amin_code/).
Muscat is an OpenStreetMap network (Ruwi) with synthetic randomTrips demand, not a published scenario.
