#!/bin/bash
# usage: amin_city.sh CITY  -> runs AMIN v3 then v2 on that city (skips finished ones)
cd /home/claude/amin_pkg/AMIN_package/3_pycharm/AMIN
for fs in v3 v2; do
  out=/home/claude/trace/amin_out/$1_$fs
  [ -f $out/results.md ] && continue
  /home/claude/venv/bin/python -m amin run --config /home/claude/trace/amin_configs/$1_$fs.yaml > /home/claude/trace/logs/amin_$1_$fs.log 2>&1
done
