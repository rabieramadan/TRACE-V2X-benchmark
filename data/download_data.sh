#!/usr/bin/env bash
# TRACE reads three cached window graphs built by the AMIN pipeline:
#   data/graphs/veremi_ext_1416_v2.pt, data/graphs/intas_urban_v2.pt, data/graphs/intas_highway_v2.pt
# Option A (fast): unzip AMIN_data_graphs.zip from the AMIN release package and copy 4_data/data/graphs here.
# Option B (from raw data): download the raw datasets and build the graphs with the AMIN code.
set -u
D=$(cd "$(dirname "$0")" && pwd)
cat <<TXT
VeReMi-Extension : https://data.mendeley.com/datasets/k62n4z9gdz  (or Zenodo record 20090854)
VeReMi NextGen   : https://veremi-dataset.github.io/veremi-nextgen  (InTAS urban and highway scenarios)
Build the graphs : see the AMIN repository (data_scripts/README.md, rebuild the graphs from raw files by removing data.prebuilt_graphs from the AMIN configs)
TXT
echo; echo "Layout check in $D/graphs:"
for f in veremi_ext_1416_v2.pt intas_urban_v2.pt intas_highway_v2.pt; do
  if [ -f "$D/graphs/$f" ]; then echo "  [ok]      $f"; else echo "  [missing] $f"; fi
done
