"""Prepare one city for the TRACE V2X misbehaviour simulations.

For a public SUMO scenario this writes scenarios/<city>/ with
  meta.json       net boundary, region of interest (ROI), obstacle types, vTypes without radios
  config.xml      Veins PHY config (same path loss everywhere; building shadowing where the
                  scenario ships building polygons)
  tls_links.csv   every signal-controlled link inside the ROI: tls id, link index, the end
                  point and heading of its incoming lane (SUMO coordinates)
  sumo_base.json  absolute paths of net, routes, additionals and processing options

usage: build_city.py CITY  (cities are defined in CITIES below)
"""
from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path("/home/claude/trace/scenarios")
SRC = Path("/home/claude/src")
LUST = SRC / "F2MD/veins-f2md/f2md-networks/LuSTNanoScenario"
MOST = SRC / "MoSTScenario/scenario"
BOLO = SRC / "sumo-scenarios/bologna/joined"
COLO = SRC / "cologne/TAPASCologne-0.32.0"

ROI_SIDE = 1500.0  # m; LuST nano (the VeReMi-Extension area) is about 1.4 km x 1.3 km

CITIES = {
    "luxembourg": dict(
        net=LUST / "lust.net.xml",
        routes=[LUST / f for f in ["buslines.rou.xml", "due.local.actuated.0.rou.xml",
                                   "due.local.actuated.1.rou.xml", "due.local.actuated.2.rou.xml"]],
        adds=[LUST / f for f in ["vtypes.add.xml", "lust.add.xml"]],
        poly=LUST / "lust.poly.xml",
        roi=None,  # the whole LuST nano network, as in VeReMi-Extension
        step=0.1,
        options={"ignore-junction-blocker": "20", "time-to-teleport": "600", "max-depart-delay": "600",
                 "routing-algorithm": "dijkstra"},
        no_radio_vtypes=[],
        source="LuST (Codeca et al. 2017), nano cut shipped with F2MD",
    ),
    "monaco": dict(
        net=MOST / "in/most.net.xml",
        routes=[MOST / "in/route" / f for f in ["most.buses.flows.xml", "most.trains.flows.xml",
                                                "most.pedestrian.rou.xml", "most.commercial.rou.xml",
                                                "most.special.rou.xml", "most.highway.flows.xml"]],
        adds=[MOST / "in/add" / f for f in ["most.busstops.add.xml", "most.trainstops.add.xml",
                                            "most.parking.allvisible.add.xml", "basic.vType.xml"]],
        poly=MOST / "in/add/most.poly.xml",
        roi="auto",
        step=0.25,
        options={"ignore-route-errors": "true", "lateral-resolution": "0.3", "ignore-junction-blocker": "30",
                 "collision.action": "none", "time-to-teleport": "120", "max-depart-delay": "900",
                 "time-to-impatience": "30", "pedestrian.model": "striping",
                 "persontrip.transfer.car-walk": "parkingAreas,ptStops",
                 "device.rerouting.probability": "1", "device.rerouting.period": "300",
                 "device.rerouting.pre-period": "300", "default.emergencydecel": "decel"},
        no_radio_vtypes=["train", "slowbicycle", "avgbicycle", "fastbicycle",
                         "slowpedestrian", "avgpedestrian", "fastpedestrian"],
        source="MoST (Codeca and Haerri 2017), github.com/lcodeca/MoSTScenario",
    ),
    "bologna": dict(
        net=BOLO / "joined_buslanes.net.xml",
        routes=[BOLO / f for f in ["joined.rou.xml", "joined_busses.rou.xml"]],
        adds=[BOLO / f for f in ["joined_bus_stops.add.xml", "joined_vtypes.add.xml", "joined_tls.add.xml"]],
        poly=None,  # the scenario ships no building polygons
        roi=None,  # whole Acosta+Pasubio network (2.2 km x 1.9 km)
        step=1.0,
        options={"ignore-route-errors": "true"},
        no_radio_vtypes=[],
        source="Bologna Acosta+Pasubio 'joined' (Bieker et al. 2015), github.com/DLR-TS/sumo-scenarios",
    ),
    "cologne": dict(
        # TAPASCologne 6-8 am, routed with duarouter for departures 6:30-7:30 and cut with
        # netconvert/cutRoutes.py to the study area + 700 m buffer (tools/cologne_cut.sh)
        net=COLO.parent / "cut/cologne_cut.net.xml",
        routes=[COLO.parent / "cut/cologne_cut.rou.xml"],
        adds=[],
        poly=COLO.parent / "cut/cologne_cut.poly.xml",
        roi=[12900.0, 13700.0, 14400.0, 15200.0],   # chosen by choose_roi() on the full city net
        step=1.0,
        options={"ignore-route-errors": "true", "time-to-teleport": "300", "max-depart-delay": "900"},
        no_radio_vtypes=[],
        source="TAPASCologne 0.32.0 (Uppoor et al. 2014), sourceforge.net/projects/sumo",
    ),
    "muscat": dict(
        # Oman: no public SUMO scenario exists. Roads and buildings from OpenStreetMap (Geofabrik GCC
        # extract 2026-12-16, uploaded by the author), Ruwi/CBD box with the most OSM traffic signals;
        # traffic generated with SUMO randomTrips (1.0 s period, fringe factor 10, seed 42), not measured demand.
        net=SRC / "muscat/ruwi.net.xml",
        routes=[SRC / "muscat/ruwi.rou.xml"],
        adds=[],
        poly=SRC / "muscat/ruwi_cut.poly.xml",
        roi=[1679.0, 2392.0, 3179.0, 3892.0],
        step=1.0,
        options={"ignore-route-errors": "true", "time-to-teleport": "300", "max-depart-delay": "900"},
        no_radio_vtypes=[],
        source="OpenStreetMap (ODbL) via Geofabrik gcc-states 2026-12-16; synthetic demand (randomTrips)",
    ),

}


def boundary(net: Path) -> list[float]:
    for _, el in ET.iterparse(net, events=("start",)):
        if el.tag == "location":
            return [float(v) for v in el.get("convBoundary").split(",")]
    raise ValueError("no <location> in net")


def parse_net(net: Path):
    """Junction coords, lane shapes and signal links from a SUMO net."""
    junctions, lanes, edge_to, conns = {}, {}, {}, []
    tl_ids = set()
    for _, el in ET.iterparse(net, events=("end",)):
        if el.tag == "junction":
            if el.get("x") is not None:
                junctions[el.get("id")] = (float(el.get("x")), float(el.get("y")), el.get("type"))
            el.clear()
        elif el.tag == "edge":
            if el.get("function") != "internal":
                edge_to[el.get("id")] = el.get("to")
                for ln in el.findall("lane"):
                    pts = [tuple(float(v) for v in p.split(",")[:2]) for p in ln.get("shape").split()]
                    lanes[ln.get("id")] = pts
            el.clear()
        elif el.tag == "connection":
            if el.get("tl") is not None:
                conns.append((el.get("tl"), int(el.get("linkIndex")), el.get("from"), el.get("fromLane")))
            el.clear()
        elif el.tag == "tlLogic":
            tl_ids.add(el.get("id"))
    return junctions, lanes, edge_to, conns, tl_ids


def choose_roi(junctions, side=ROI_SIDE):
    """Square window with the most signalised junctions (ties: most junctions)."""
    tl = np.array([(x, y) for x, y, t in junctions.values() if t and "traffic_light" in t])
    allj = np.array([(x, y) for x, y, t in junctions.values()])
    best, best_score = None, (-1, -1)
    xs = np.arange(allj[:, 0].min(), allj[:, 0].max() - side + 1, 100.0)
    ys = np.arange(allj[:, 1].min(), allj[:, 1].max() - side + 1, 100.0)
    for x0 in xs:
        for y0 in ys:
            n_tl = int(((tl[:, 0] >= x0) & (tl[:, 0] < x0 + side) & (tl[:, 1] >= y0) & (tl[:, 1] < y0 + side)).sum())
            n_j = int(((allj[:, 0] >= x0) & (allj[:, 0] < x0 + side) & (allj[:, 1] >= y0) & (allj[:, 1] < y0 + side)).sum())
            if (n_tl, n_j) > best_score:
                best_score, best = (n_tl, n_j), (float(x0), float(y0), float(x0 + side), float(y0 + side))
    return best, best_score


def building_types(poly: Path | None) -> list[str]:
    if poly is None:
        return []
    types = set()
    for _, el in ET.iterparse(poly, events=("start",)):
        if el.tag == "poly":
            t = el.get("type") or ""
            if t == "building" or t.startswith("building."):
                types.add(t)
    return sorted(types)


PHY = """<?xml version="1.0" encoding="UTF-8"?>
<root>
    <AnalogueModels>
        <AnalogueModel type="SimplePathlossModel" thresholding="true">
            <parameter name="alpha" type="double" value="2.0"/>
        </AnalogueModel>
        <AnalogueModel type="SimpleObstacleShadowing" thresholding="true">
            <obstacles>
{types}
            </obstacles>
        </AnalogueModel>
    </AnalogueModels>
    <Decider type="Decider80211p">
        <parameter name="centerFrequency" type="double" value="5.890e9"/>
    </Decider>
</root>
"""


def main(city: str):
    c = CITIES[city]
    out = ROOT / city
    out.mkdir(parents=True, exist_ok=True)
    b = boundary(c["net"])
    junctions, lanes, edge_to, conns, tl_ids = parse_net(c["net"])
    if c["roi"] == "auto":
        roi, score = choose_roi(junctions)
    elif c["roi"]:
        roi, score = tuple(c["roi"]), None
    else:
        roi, score = None, None
    box = roi or (b[0], b[1], b[2], b[3])

    rows = []
    for tl, idx, frm, flane in conns:
        lane = lanes.get(f"{frm}_{flane}")
        if not lane or len(lane) < 2:
            continue
        (x1, y1), (x2, y2) = lane[-2], lane[-1]
        if not (box[0] <= x2 <= box[2] and box[1] <= y2 <= box[3]):
            continue
        hd = math.atan2(y2 - y1, x2 - x1)
        rows.append((tl, idx, x2, y2, math.cos(hd), math.sin(hd)))
    with open(out / "tls_links.csv", "w") as f:
        f.write("tls,link_index,x,y,dir_x,dir_y\n")
        for r in rows:
            f.write("%s,%d,%.2f,%.2f,%.5f,%.5f\n" % r)
    tls_in_roi = sorted({r[0] for r in rows})

    btypes = building_types(c["poly"])
    phy = PHY.format(types="\n".join(
        f'                <type id="{t}" db-per-cut="9" db-per-meter="0.4" />' for t in btypes))
    if not btypes:  # no building polygons: free-space path loss only; empty obstacle list for ObstacleControl
        i0 = phy.index('        <AnalogueModel type="SimpleObstacleShadowing"')
        i1 = phy.index('</AnalogueModel>', i0) + len('</AnalogueModel>\n')
        phy = phy[:i0] + phy[i1:]
        phy = phy.replace('<root>', '<root>\n    <NoObstacles><obstacles/></NoObstacles>')
    (out / "config.xml").write_text(phy)

    meta = dict(city=city, source=c["source"], conv_boundary=b, roi=roi, roi_score=score,
                n_tls_in_roi=len(tls_in_roi), n_signal_links_in_roi=len(rows), building_types=btypes,
                no_radio_vtypes=c["no_radio_vtypes"], step_length=c["step"])
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    sumo = dict(net=str(c["net"]), routes=[str(p) for p in c["routes"]], adds=[str(p) for p in c["adds"]],
                poly=str(c["poly"]) if c["poly"] else None, options=c["options"], step=c["step"],
                tls_in_roi=tls_in_roi)
    (out / "sumo_base.json").write_text(json.dumps(sumo, indent=2))
    print(json.dumps({k: meta[k] for k in ["city", "conv_boundary", "roi", "roi_score", "n_tls_in_roi",
                                           "n_signal_links_in_roi"]}), "building types:", len(btypes))


if __name__ == "__main__":
    main(sys.argv[1])
