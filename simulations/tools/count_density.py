"""Count vehicles (radio-equipped vTypes only) inside each city's ROI at the recording start.
usage: count_density.py CITY START"""
import json, sys
sys.path.append("/usr/share/sumo/tools")
import traci
city, start = sys.argv[1], float(sys.argv[2])
warm = float(sys.argv[3]) if len(sys.argv) > 3 else 600.0
S = "/home/claude/trace/scenarios/" + city
meta = json.load(open(S + "/meta.json")); base = json.load(open(S + "/sumo_base.json"))
roi = meta["roi"] or meta["conv_boundary"]
cmd = ["sumo", "-n", base["net"], "-r", ",".join(base["routes"]),
       "-b", str(start - warm), "--step-length", str(base["step"]), "--no-step-log", "--no-warnings"]
if base["adds"]: cmd += ["-a", ",".join(base["adds"])]
for k, v in base["options"].items():
    cmd += ["--" + k, v]
traci.start(cmd)
out = []
for t in [start, start + 300, start + 600]:
    traci.simulationStep(t)
    n = 0
    for v in traci.vehicle.getIDList():
        if traci.vehicle.getTypeID(v) in meta["no_radio_vtypes"]:
            continue
        x, y = traci.vehicle.getPosition(v)
        if roi[0] <= x <= roi[2] and roi[1] <= y <= roi[3]:
            n += 1
    out.append((t, n, traci.vehicle.getIDCount()))
traci.close()
print(city, out)
