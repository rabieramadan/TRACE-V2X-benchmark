#!/bin/bash
# How the Muscat (Ruwi) scenario was built from the Geofabrik GCC extract (gcc-states-261216.osm.pbf)
set -e; export SUMO_HOME=/usr/share/sumo; cd /home/claude/src/muscat
osmium extract -b 58.38,23.55,58.62,23.64 gcc-states-261216.osm.pbf -o muscat_big.osm.pbf --overwrite
osmium extract -b 58.525,23.580,58.565,23.619 muscat_big.osm.pbf -o ruwi.osm --overwrite -s smart
osmium tags-filter ruwi.osm w/highway=motorway,motorway_link,trunk,trunk_link,primary,primary_link,secondary,secondary_link,tertiary,tertiary_link,unclassified,residential,living_street n/highway=traffic_signals -o roads.osm --overwrite
netconvert --osm-files roads.osm -o ruwi.net.xml --type-files $SUMO_HOME/data/typemap/osmNetconvert.typ.xml --keep-edges.in-geo-boundary 58.525,23.580,58.565,23.619 --geometry.remove --ramps.guess --junctions.join --tls.guess-signals --tls.discard-simple --tls.join --tls.default-type actuated --remove-edges.isolated --keep-edges.by-vclass passenger --output.street-names --output.original-names --no-warnings
polyconvert --net-file ruwi.net.xml --osm-files ruwi.osm --type-file $SUMO_HOME/data/typemap/osmPolyconvert.typ.xml -o ruwi.poly.xml --no-warnings
# ruwi_cut.poly.xml = ruwi.poly.xml without the 2 polygons that have more than 255 points (TraCI limit)
python3 $SUMO_HOME/tools/randomTrips.py -n ruwi.net.xml -o ruwi.trips.xml -r ruwi.rou.xml -b 0 -e 5000 -p 1.0 --fringe-factor 10 --min-distance 600 --vehicle-class passenger --validate --seed 42 --trip-attributes 'departLane="best" departSpeed="max"'
# ROI (net coords) 1679,2392-3179,3892 = 58.5375-58.5522E, 23.5925-23.6060N; runs: tools/jobs_muscat.txt (warm-up 1800 s)
