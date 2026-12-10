#!/bin/bash
cd "$(dirname "$0")"
mkdir -p logs
run() { d=$1; n=$2; shift 2; tag=$(echo "$n $1" | tr ' :,' '___'); python -W ignore core.py --data $d --name $n --jobs "$@" --out out > logs/$tag.log 2>&1; echo "done $tag"; }
export -f run
cat jobs.txt | xargs -P 4 -L 1 bash -c 'run "$@"' _
echo ALLDONE
