#!/bin/bash
cd /home/claude/trace/runs
for c in monaco luxembourg bologna cologne; do
  n=$(grep -l '"rc": 0' $c/*/run.json 2>/dev/null | wc -l); echo "$c $n/20"
done
uptime | sed 's/.*load/load/'
