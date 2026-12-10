import os
import time
import numpy as np
import pandas as pd
import wntr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT, "BattLeDIM-master")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def build_nominal_and_sensitivity():
    t0 = time.time()
    inp_path = os.path.join(BASE_DIR, "L-TOWN.inp")
    wn = wntr.network.WaterNetworkModel(inp_path)

    # Load sensor lists from 2018 SCADA
    p_2018 = pd.read_csv(
        os.path.join(BASE_DIR, "2018_SCADA_Pressures.csv"),
        sep=";", decimal=",", nrows=5
    )
    f_2018 = pd.read_csv(
        os.path.join(BASE_DIR, "2018_SCADA_Flows.csv"),
        sep=";", decimal=",", nrows=5
    )
    p_sensors = [c for c in p_2018.columns if c != "Timestamp"]
    f_sensors = [c for c in f_2018.columns if c != "Timestamp"]

    # 1. Full 1-week nominal EPANET run (2016 steps of 5 min)
    res_nom = wntr.sim.EpanetSimulator(wn).run_sim()
    p_nom_week = res_nom.node["pressure"][p_sensors].iloc[:2016].copy()
    f_nom_week = (res_nom.link["flowrate"][f_sensors].iloc[:2016] * 3600.0).copy()

    p_nom_week.to_pickle(os.path.join(OUT_DIR, "p_nom_week.pkl"))
    f_nom_week.to_pickle(os.path.join(OUT_DIR, "f_nom_week.pkl"))
    print(f"[1/2] Nominal 1-week baseline saved in {time.time() - t0:.1f}s")

    # 2. Build 905-pipe Pressure Sensitivity Matrix using single-step hydraulic snapshots
    t1 = time.time()
    wn_base = wntr.network.WaterNetworkModel(inp_path)
    wn_base.options.time.duration = 0  # single steady-state snapshot (very fast!)
    wn_base.options.hydraulic.demand_model = "DD"
    res_base = wntr.sim.WNTRSimulator(wn_base).run_sim()
    p_base = res_base.node["pressure"][p_sensors].iloc[-1].values

    pipe_names = wn_base.pipe_name_list
    sens_matrix = np.zeros((len(pipe_names), len(p_sensors)), dtype=np.float32)

    leak_q = 15.0 / 3600.0  # 15 m3/h
    for idx, pipe_id in enumerate(pipe_names):
        pipe = wn_base.get_link(pipe_id)
        # Prefer junction node (start_node, fallback to end_node)
        node = pipe.start_node
        if not isinstance(node, wntr.network.elements.Junction):
            node = pipe.end_node
        if not isinstance(node, wntr.network.elements.Junction):
            continue

        orig_base_demand = node.demand_timeseries_list[0].base_value
        node.demand_timeseries_list[0].base_value = orig_base_demand + leak_q

        try:
            res_l = wntr.sim.WNTRSimulator(wn_base).run_sim()
            if len(res_l.node["pressure"]) > 0:
                p_leak = res_l.node["pressure"][p_sensors].iloc[-1].values
                sens_matrix[idx, :] = p_base - p_leak
        except Exception:
            pass
        finally:
            node.demand_timeseries_list[0].base_value = orig_base_demand

        if (idx + 1) % 300 == 0:
            print(f"   Simulated {idx + 1}/{len(pipe_names)} pipes ({time.time() - t1:.1f}s)")

    sens_df = pd.DataFrame(sens_matrix, index=pipe_names, columns=p_sensors)
    sens_df.to_pickle(os.path.join(OUT_DIR, "sensitivity_matrix.pkl"))
    print(f"[2/2] Sensitivity Matrix {sens_df.shape} saved in {time.time() - t1:.1f}s")


if __name__ == "__main__":
    build_nominal_and_sensitivity()
