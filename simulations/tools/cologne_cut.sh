#!/bin/bash
# Cut TAPASCologne (6-8 am) to the study area: ROI 12900,13700-14400,15200 plus 700 m buffer.
set -e
C=/home/claude/src/cologne/TAPASCologne-0.32.0
cd /home/claude/src/cologne/cut
python3 - <<'PY'
import re
src="/home/claude/src/cologne/TAPASCologne-0.32.0/cologne6to8.trips.xml"
with open(src) as f, open("trips_0630_0730.xml","w") as o:
    for line in f:
        m=re.search(r'depart="([0-9.]+)"',line)
        if m and "<trip" in line:
            d=float(m.group(1))
            if 23400<=d<=26400: o.write(line)
        elif "<trip" not in line:
            o.write(line)
PY
duarouter -n $C/cologne.net.xml --route-files trips_0630_0730.xml -a $C/vtypes.add.xml -o routes_0630_0730.rou.xml --ignore-errors --no-warnings --no-step-log --routing-threads 1 > duarouter.log 2>&1
netconvert -s $C/cologne.net.xml --keep-edges.in-boundary 12200,13000,15100,15900 --tls.discard-simple false -o cologne_cut.net.xml --no-warnings > netconvert.log 2>&1
SUMO_HOME=/usr/share/sumo python3 /usr/share/sumo/tools/route/cutRoutes.py cologne_cut.net.xml routes_0630_0730.rou.xml --routes-output cologne_cut.rou.xml --orig-net $C/cologne.net.xml --disconnected-action keep > cut.log 2>&1
echo done
