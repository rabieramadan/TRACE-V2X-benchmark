#!/bin/bash
# Run AMIN configs one at a time, skipping finished ones and ones another queue has claimed.
# WAITPID=<pid>: start only after that process ends.
cd /home/claude/amin_pkg/AMIN_package/3_pycharm/AMIN
[ -n "$WAITPID" ] && while kill -0 $WAITPID 2>/dev/null; do sleep 30; done
for name in "$@"; do
  out=/home/claude/trace/amin_out/$name
  [ -f $out/results.md ] && continue
  mkdir -p /home/claude/trace/amin_out/.claims
  mkdir /home/claude/trace/amin_out/.claims/$name 2>/dev/null || continue   # atomic claim
  if [[ $name == cologne* || $name == loo* ]]; then
    while [ $(grep -l '"rc": 0' /home/claude/trace/runs/cologne/*/run.json 2>/dev/null | wc -l) -lt 20 ]; do sleep 60; done
  fi
  /home/claude/venv/bin/python -m amin run --config /home/claude/trace/amin_configs/$name.yaml > /home/claude/trace/logs/amin_$name.log 2>&1
done
