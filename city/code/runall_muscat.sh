#!/bin/bash
cd "$(dirname "$0")"
mkdir -p ../logs
run() { n=$1; shift; d=$(cat d${n#c}.txt); tag=$(echo "$n $1" | tr ' :,' '___'); python -W ignore city_bench.py --data $d --name $n --jobs "$@" > ../logs/$tag.log 2>&1; echo "done $tag $(date +%H:%M)"; }
export -f run
cat jobs_muscat.txt | xargs -P 4 -L 1 bash -c 'run "$@"' _
echo ALLDONE2
