#!/bin/bash
# Compress each finished run's f2md/ folder into f2md.zip (VeReMi JSON compresses ~10x), then remove the folder.
cd /home/claude/trace/runs
for d in */*/; do
  d=${d%/}
  [ -f $d/run.json ] && grep -q '"rc": 0' $d/run.json || continue
  [ -d $d/f2md ] || continue
  (cd $d && zip -q -r -1 f2md.zip.part f2md -i '*.json' && mv f2md.zip.part f2md.zip && rm -rf f2md) && echo packed $d
done
