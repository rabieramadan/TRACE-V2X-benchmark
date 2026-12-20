"""Per-city statistics of the TRACE simulations (from run.json and the packed traces)."""
import json, zipfile, statistics as st
from pathlib import Path
import numpy as np
R = Path("/home/claude/trace/runs")
rows = []
for city in ["luxembourg", "monaco", "bologna", "cologne"]:
    runs = sorted(R.glob(f"{city}/*/run.json"))
    infos = [json.loads(p.read_text()) for p in runs]
    meta = json.loads(Path(f"/home/claude/trace/scenarios/{city}/meta.json").read_text())
    g = R / city / [p.parent.name for p in runs if p.parent.name.startswith("Genuine")][0] / "f2md.zip"
    rssi, snr, cbr, rx_per_s = [], [], [], []
    with zipfile.ZipFile(g) as z:
        names = [n for n in z.namelist() if "traceJSON" in n]
        for n in names:
            t3, t = 0, []
            for line in z.open(n):
                r = json.loads(line)
                if r["type"] == 2:
                    t.append(r["rcvTime"])
                    if "cbr" in r: cbr.append(r["cbr"])
                elif r["type"] == 3:
                    t3 += 1
                    if "RSSI" in r: rssi.append(r["RSSI"]); snr.append(10 * np.log10(max(r["SNR"], 1e-9)))
            if len(t) > 5:
                rx_per_s.append(t3 / (max(t) - min(t) + 1))
    att = [i for i in infos if i["attack"] > 0]
    rows.append(dict(
        city=city, source=meta["source"], runs=len(infos),
        roi_km2=round(((meta["roi"][2]-meta["roi"][0])*(meta["roi"][3]-meta["roi"][1]) if meta["roi"] else
                       (meta["conv_boundary"][2]-meta["conv_boundary"][0])*(meta["conv_boundary"][3]-meta["conv_boundary"][1]))/1e6, 2),
        penetration=meta.get("penetration", 1.0), buildings=bool(meta["building_types"]),
        signal_links=meta["n_signal_links_in_roi"], traffic_lights=meta["n_tls_in_roi"],
        v2x_vehicles_per_run=round(st.mean(i["n_vehicle_files"] for i in infos), 1),
        tls_changes_per_run=round(st.mean(i["n_tls_changes"] for i in infos)),
        wall_min_per_run=round(st.mean(i["wall_s"] for i in infos) / 60, 1),
        beacons_rx_per_vehicle_s=round(float(np.mean(rx_per_s)), 2),
        rssi_dbm_median=round(float(np.median(rssi)), 1), snr_db_median=round(float(np.median(snr)), 1),
        cbr_mean_pct=round(100 * float(np.mean(cbr)), 3), cbr_p99_pct=round(100 * float(np.percentile(cbr, 99)), 3),
    ))
    print(rows[-1], flush=True)
json.dump(rows, open("/home/claude/trace/dataset_stats.json", "w"), indent=2)
