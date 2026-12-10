#!/bin/bash
cd "$(dirname "$0")"
while ! grep -q ALLDONE runall.out; do sleep 30; done
run() { d=$1; n=$2; shift 2; tag=$(echo "$n $2" | tr ' :,+' '____'); python -W ignore core.py --data $d --name $n "$@" --out out > logs/feat_$tag.log 2>&1; echo "done $tag"; }
export -f run
cat jobs2.txt | xargs -P 4 -L 1 bash -c 'run "$@"' _
echo ALLDONE2
