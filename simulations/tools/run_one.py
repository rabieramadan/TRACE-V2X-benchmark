"""Run one TRACE simulation: one city, one attack type, one seed.

SUMO (traffic + signals) is coupled to OMNeT++/Veins (IEEE 802.11p radio) through TraCI,
and F2MD injects the attack. Output, per run directory:
  f2md/VeReMi_<t0>_<t1>_<date>/traceJSON-*.json   VeReMi-Extension format, plus our
        extensions: "RSSI" and "SNR" on received beacons (type 3), "cbr" on own GNSS
        records (type 2)
  tls_changes.csv      every traffic-light state change (SPaT ground truth) inside the ROI
  sumo.cfg, omnetpp args (cmd.txt), stdout log, run.json (all settings + wall time)

usage: run_one.py CITY ATTACK SEED --start S --dur D [--warmup W] [--attacker-prob P]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

SCEN = Path("/home/claude/trace/scenarios")
RUNS = Path("/home/claude/trace/runs")
VEINS = Path("/home/claude/src/F2MD/veins-f2md")
OPP_BIN = "/home/claude/src/omn/omnetpp-5.6.2/bin"
MARGIN = 25.0  # Veins TraCI coordinate margin (default)

ATTACKS = ["Genuine", "ConstPos", "ConstPosOffset", "RandomPos", "RandomPosOffset", "ConstSpeed",
           "ConstSpeedOffset", "RandomSpeed", "RandomSpeedOffset", "EventualStop", "Disruptive",
           "DataReplay", "StaleMessages", "DoS", "DoSRandom", "DoSDisruptive", "GridSybil",
           "DataReplaySybil", "DoSRandomSybil", "DoSDisruptiveSybil"]


def write_sumo_cfg(path: Path, base: dict, begin: float, end: float, tls_add: Path | None):
    adds = list(base["adds"]) + ([base["poly"]] if base["poly"] else []) + ([str(tls_add)] if tls_add else [])
    opts = "\n".join(f'        <{k} value="{v}"/>' for k, v in base["options"].items())
    path.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="{base['net']}"/>
        <route-files value="{','.join(base['routes'])}"/>
        <additional-files value="{','.join(adds)}"/>
    </input>
    <time>
        <begin value="{begin:.0f}"/>
        <end value="{end:.0f}"/>
        <step-length value="{base['step']}"/>
    </time>
    <processing>
{opts}
    </processing>
    <report>
        <no-step-log value="true"/>
        <no-warnings value="true"/>
        <error-log value="{path.parent / 'sumo_errors.log'}"/>
    </report>
</configuration>
""")


def compress_tls(rd: Path) -> int:
    """Keep only the moments a signal changes state (SPaT change points) -> tls_changes.csv."""
    raw = rd / "tls_states_raw.xml"
    if not raw.exists():
        return 0
    import xml.etree.ElementTree as ET
    last, n = {}, 0
    with open(rd / "tls_changes.csv", "w") as out:
        out.write("time,tls,program,phase,state\n")
        try:
            for _, el in ET.iterparse(raw, events=("end",)):
                if el.tag == "tlsState":
                    key, val = el.get("id"), (el.get("programID"), el.get("phase"), el.get("state"))
                    if last.get(key) != val:
                        last[key] = val
                        out.write(f"{el.get('time')},{key},{val[0]},{val[1]},{val[2]}\n")
                        n += 1
                    el.clear()
        except ET.ParseError:
            pass  # file cut at the very end; keep what was read
    raw.unlink()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("city")
    ap.add_argument("attack", type=int)
    ap.add_argument("seed", type=int)
    ap.add_argument("--start", type=float, required=True, help="first recorded second (SUMO clock)")
    ap.add_argument("--dur", type=float, required=True, help="recorded seconds")
    ap.add_argument("--warmup", type=float, default=600.0)
    ap.add_argument("--attacker-prob", type=float, default=0.3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--penetration", type=float, default=None,
                    help="share of vehicles with a V2X radio (default: the city's value in meta.json)")
    a = ap.parse_args()

    meta = json.loads((SCEN / a.city / "meta.json").read_text())
    base = json.loads((SCEN / a.city / "sumo_base.json").read_text())
    name = f"{ATTACKS[a.attack]}_{int(a.start)}_{int(a.dur)}_s{a.seed}{a.tag}"
    rd = RUNS / a.city / name
    if rd.exists():
        shutil.rmtree(rd)
    rd.mkdir(parents=True)

    begin = a.start - a.warmup
    end = a.start + a.dur + 5
    tls_add = None
    if base["tls_in_roi"]:
        tls_add = rd / "tls.add.xml"
        with open(tls_add, "w") as f:
            f.write("<additional>\n")
            for t in base["tls_in_roi"]:
                f.write(f'  <timedEvent type="SaveTLSStates" source="{t}" dest="{rd / "tls_states_raw.xml"}"/>\n')
            f.write("</additional>\n")
    write_sumo_cfg(rd / "sumo.cfg", base, begin, end, tls_add)

    b = meta["conv_boundary"]
    px = b[2] - b[0] + 2 * MARGIN + 10
    py = b[3] - b[1] + 2 * MARGIN + 10
    mod = " ".join([f"{v}=0" for v in meta["no_radio_vtypes"]] + ["*=org.car2x.veins.nodes.Car"])
    modname = " ".join([f"{v}=0" for v in meta["no_radio_vtypes"]] + ["*=node"])
    moddisp = " ".join([f"{v}=''" for v in meta["no_radio_vtypes"]] + ["*=''"])
    obst_xpath = ("//AnalogueModel[@type='SimpleObstacleShadowing']/obstacles" if meta["building_types"]
                  else "//NoObstacles/obstacles")
    roi = meta["roi"]
    pen = a.penetration if a.penetration is not None else meta.get("penetration", 1.0)
    args = [
        "-u", "Cmdenv", "-c", "General", "-f", str(SCEN / "omnetpp.ini"),
        f"--sim-time-limit={a.start + a.dur:.0f}s",
        f"--seed-set={a.seed}",
        f"--*.playgroundSizeX={px:.0f}m", f"--*.playgroundSizeY={py:.0f}m",
        f"--*.obstacles.obstacles=xmldoc(\"{SCEN / a.city / 'config.xml'}\", \"{obst_xpath}\")",
        f"--*.**.nic.phy80211p.decider=xmldoc(\"{SCEN / a.city / 'config.xml'}\")",
        f"--*.**.nic.phy80211p.analogueModels=xmldoc(\"{SCEN / a.city / 'config.xml'}\")",
        f"--*.manager.configFile=\"{rd / 'sumo.cfg'}\"",
        f"--*.manager.seed={a.seed}",
        f"--*.manager.connectAt={begin:.0f}s",
        f"--*.manager.firstStepAt={a.start:.0f}s",
        f"--*.manager.penetrationRate={pen}",
        f"--*.manager.moduleType=\"{mod}\"",
        f"--*.manager.moduleName=\"{modname}\"",
        f"--*.manager.moduleDisplayString=\"{moddisp}\"",
        f"--*.manager.roiRects=\"{roi[0]:.0f},{roi[1]:.0f}-{roi[2]:.0f},{roi[3]:.0f}\"" if roi else "--*.manager.roiRects=\"\"",
        f"--*.node[*].appl.savePath=\"{rd}/\"",
        "--*.node[*].appl.serialNumber=\"f2md\"",
        "--*.node[*].appl.writeVeReMi=true",
        "--*.node[*].appl.VeReMiSliceTime=86400",
        "--*.node[*].appl.MixLocalAttacks=false",
        f"--*.node[*].appl.LOCAL_ATTACKER_PROB={a.attacker_prob if a.attack > 0 else 0.0}",
        f"--*.node[*].appl.LOCAL_ATTACK_TYPE={a.attack}",
        f"--*.node[*].appl.START_SAVE={a.start:.0f}",
        f"--*.node[*].appl.START_ATTACK={a.start:.0f}",
    ]
    cmd = ["opp_run", "-l", str(VEINS / "src/veins"), "-n", f"{VEINS / 'src/veins'};{SCEN}"] + args
    (rd / "cmd.txt").write_text(" ".join(f"'{c}'" for c in cmd) + "\n")
    env = dict(os.environ, PATH=f"{OPP_BIN}:{os.environ['PATH']}")
    t0 = time.time()
    with open(rd / "omnet.log", "w") as log:
        rc = subprocess.call(cmd, cwd=rd, env=env, stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    n_tls_changes = compress_tls(rd)
    n_files = sum(1 for _ in rd.glob("f2md/VeReMi_*/traceJSON-*.json"))  # counted before packing
    info = dict(city=a.city, attack=a.attack, attack_name=ATTACKS[a.attack], seed=a.seed, start=a.start,
                dur=a.dur, warmup=a.warmup, attacker_prob=a.attacker_prob if a.attack > 0 else 0.0,
                penetration=pen, rc=rc, n_tls_changes=n_tls_changes, wall_s=round(wall, 1), n_vehicle_files=n_files, roi=roi)
    (rd / "run.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    # validate and compress the VeReMi traces (f2md/ -> f2md.zip) to keep disk use down
    subprocess.call(["python3", "-I", str(Path(__file__).parent / "pack_runs.py"), str(rd)])


if __name__ == "__main__":
    main()
