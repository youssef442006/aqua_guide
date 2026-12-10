import json
import os
import numpy as np
import pandas as pd
import networkx as nx
import wntr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT, "BattLeDIM-master")
MENOFIA_DIR = os.path.join(ROOT, "raw_data_menofia")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def prepare_all():
    inp_path = os.path.join(BASE_DIR, "L-TOWN.inp")
    wn = wntr.network.WaterNetworkModel(inp_path)
    G = wn.to_graph().to_undirected()
    bridges = set(nx.bridges(G))

    p_2018 = pd.read_csv(os.path.join(BASE_DIR, "2018_SCADA_Pressures.csv"), sep=";", decimal=",", nrows=2)
    sensors = [c for c in p_2018.columns if c != "Timestamp"]

    pipes_data = []
    for pid in wn.pipe_name_list:
        p = wn.get_link(pid)
        u, v = p.start_node_name, p.end_node_name
        c1 = p.start_node.coordinates
        c2 = p.end_node.coordinates
        is_bridge = ((u, v) in bridges) or ((v, u) in bridges)
        pipes_data.append({
            "id": pid,
            "x1": float(c1[0]), "y1": float(c1[1]),
            "x2": float(c2[0]), "y2": float(c2[1]),
            "xm": float((c1[0] + c2[0]) / 2.0),
            "ym": float((c1[1] + c2[1]) / 2.0),
            "diameter_mm": round(float(p.diameter) * 1000.0, 1),
            "length_m": round(float(p.length), 1),
            "is_bridge": is_bridge,
        })

    nodes_data = []
    for nid in wn.node_name_list:
        n = wn.get_node(nid)
        c = n.coordinates
        ntype = "Junction"
        if nid in wn.reservoir_name_list:
            ntype = "Reservoir"
        elif nid in wn.tank_name_list:
            ntype = "Tank"
        nodes_data.append({
            "id": nid,
            "x": float(c[0]), "y": float(c[1]),
            "type": ntype,
            "is_sensor": nid in sensors,
        })

    with open(os.path.join(OUT_DIR, "network_geometry.json"), "w", encoding="utf-8") as f:
        json.dump({"pipes": pipes_data, "nodes": nodes_data, "sensors": sensors}, f)
    print(f"Saved network_geometry.json ({len(pipes_data)} pipes, {len(nodes_data)} nodes)")

    # Save Menofia clean station data
    stations = {}
    for label, fname in [
        ("سرس البحاري (ALBAHARY)", "sirsi ALBAHARY .xlsx"),
        ("سرس القديمة (OLD)", "sirsi OLD .xlsx"),
        ("سرس الجديدة (NEW)", "sirsi new.xlsx"),
    ]:
        df = pd.read_excel(os.path.join(MENOFIA_DIR, fname), header=1)
        df["DATA"] = pd.to_datetime(df["DATA"], errors="coerce")
        df["FLOW"] = pd.to_numeric(df["FLOW"], errors="coerce")
        df["PRESSURE"] = pd.to_numeric(df["PRESSURE"], errors="coerce")
        df = df.dropna(subset=["DATA", "FLOW", "PRESSURE"]).sort_values("DATA")
        active = df[df["FLOW"] > 0]
        if len(active) > 5:
            f_mu, f_sd = active["FLOW"].mean(), active["FLOW"].std()
            p_mu, p_sd = active["PRESSURE"].mean(), active["PRESSURE"].std()
            df["suspect"] = (df["FLOW"] > 0) & (df["FLOW"] > f_mu + 1.5 * f_sd) & (df["PRESSURE"] < p_mu - 1.5 * p_sd)
        else:
            df["suspect"] = False
        stations[label] = df[["DATA", "FLOW", "PRESSURE", "suspect"]].assign(
            DATA=df["DATA"].dt.strftime("%Y-%m-%d %H:%M:%S")
        ).to_dict(orient="records")

    reports = []
    for m_name, fname in [
        ("يوليو (July)", "Water_Consumption_Report_July.xlsx"),
        ("أغسطس (August)", "Water_Consumption_Report_Augest.xlsx"),
        ("سبتمبر (September)", "Water_Consumption_Report_September.xlsx"),
    ]:
        df = pd.read_excel(os.path.join(MENOFIA_DIR, fname), header=3)
        valid = df[pd.to_numeric(df.iloc[:, 0], errors="coerce").notna()]
        reports.append({
            "month": m_name,
            "breaks": int(pd.to_numeric(valid.iloc[:, 3], errors="coerce").sum()),
            "lost_m3": float(pd.to_numeric(valid.iloc[:, 5], errors="coerce").sum()),
            "flushing_m3": float(pd.to_numeric(valid.iloc[:, 7], errors="coerce").sum()),
            "complaints": int(pd.to_numeric(valid.iloc[:, 9], errors="coerce").sum()),
        })

    with open(os.path.join(OUT_DIR, "menofia_dashboard.json"), "w", encoding="utf-8") as f:
        json.dump({"stations": stations, "reports": reports}, f, ensure_ascii=False)
    print("Saved menofia_dashboard.json")


if __name__ == "__main__":
    prepare_all()
