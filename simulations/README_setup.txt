AMIN TRACE simulation setup (inputs as run)
src/...            SUMO inputs used per city (net, routes, additional, polygons), at the same relative paths as on the build machine (/home/claude/src/...)
                   Luxembourg: F2MD LuSTNanoScenario; Monaco: MoSTScenario; Bologna: sumo-scenarios/bologna/joined; Cologne: TAPASCologne cut to study area (src/cologne/cut)
trace_scenarios/   OMNeT++ TraceScenario.ned, omnetpp.ini, antenna.xml, and per city: config.xml (obstacles/pathloss), meta.json (ROI, penetration), sumo_base.json (file list, options), tls_links.csv
tools/             build_city.py, run_one.py, pack_runs.py, cologne_cut.sh, queue and stats scripts
veins-f2md-trace.patch  patch to veins-f2md 340e3cb (F2MD e8ac8c5) adding RSSI/SNR/CBR logging and clean SUMO shutdown
Versions: SUMO 1.18.0, OMNeT++ 5.6.2, Veins 5.0 (veins-f2md 340e3cb), F2MD e8ac8c5.
Muscat: src/muscat (ruwi.osm = OSM cut 58.525-58.565E, 23.580-23.619N; netconvert/polyconvert/randomTrips exact commands in tools/muscat_build.sh)
