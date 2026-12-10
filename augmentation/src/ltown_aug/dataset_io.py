"""Read-only loaders for the official BattLeDIM files and helpers for loading generated splits."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml


def resolve_cfg_paths(cfg: dict, root: str | Path | None = None) -> dict:
    """Resolve relative ``paths.*`` entries against ``root`` (defaults to repo root) in a copy of ``cfg``."""
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    out = dict(cfg)
    paths = dict(cfg.get("paths", {}))
    for k, v in paths.items():
        if isinstance(v, str) and not Path(v).is_absolute():
            paths[k] = str((base / v).resolve())
    out["paths"] = paths
    return out


def load_dataset_config(data_dir: str | Path) -> dict:
    """Parse ``dataset_configuration.yaml`` (or fallback to ``leakages_info.yalm`` + SCADA headers)."""
    data_dir = Path(data_dir)
    cfg_file = data_dir / "dataset_configuration.yaml"
    if cfg_file.exists():
        raw = yaml.safe_load(cfg_file.read_text())
        leaks = []
        for item in raw["leakages"]:
            if not isinstance(item, str):
                continue
            pipe, start, end, diam, ltype, peak = [x.strip() for x in item.split(",", 5)]
            leaks.append(dict(pipe=pipe, start=pd.Timestamp(start), end=pd.Timestamp(end),
                              diameter_m=float(diam), leak_type=ltype, peak=pd.Timestamp(peak)))
        return dict(
            inp_name=raw["Network"]["filename"],
            pressure_sensors=list(raw["pressure_sensors"]),
            flow_sensors=list(raw["flow_sensors"]),
            level_sensors=list(raw["level_sensors"]),
            amrs=list(raw.get("amrs", [])),
            leaks=leaks,
        )

    # Fallback for BattLeDIM-master layout (leakages_info.yalm + SCADA CSV headers)
    leaks = []
    for line in (data_dir / "leakages_info.yalm").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 6:
            leaks.append(dict(
                pipe=parts[0], start=pd.Timestamp(parts[1]), end=pd.Timestamp(parts[2]),
                diameter_m=float(parts[3]), leak_type=parts[4], peak=pd.Timestamp(parts[5]),
            ))
    p_cols = list(pd.read_csv(data_dir / "2018_SCADA_Pressures.csv", sep=";", nrows=0).columns[1:])
    f_cols = list(pd.read_csv(data_dir / "2018_SCADA_Flows.csv", sep=";", nrows=0).columns[1:])
    l_cols = list(pd.read_csv(data_dir / "2018_SCADA_Levels.csv", sep=";", nrows=0).columns[1:])
    return dict(
        inp_name="L-TOWN.inp",
        pressure_sensors=p_cols,
        flow_sensors=f_cols,
        level_sensors=l_cols,
        amrs=[],
        leaks=leaks,
    )


def read_scada_csv(path: str | Path) -> pd.DataFrame:
    """BattLeDIM CSVs are ';'-separated with ',' decimals."""
    return pd.read_csv(path, sep=";", decimal=",", index_col=0, parse_dates=True)


def load_year(data_dir: str | Path, year: int) -> dict[str, pd.DataFrame]:
    d = Path(data_dir)
    return dict(
        pressure=read_scada_csv(d / f"{year}_SCADA_Pressures.csv"),
        flow=read_scada_csv(d / f"{year}_SCADA_Flows.csv"),
        level=read_scada_csv(d / f"{year}_SCADA_Levels.csv"),
        leakage=read_scada_csv(d / f"{year}_Leakages.csv"),
    )


def load_split_timeseries(output_dir: str | Path, split: str) -> list[pd.DataFrame]:
    """Load scenario DataFrames for ``split`` ('train', 'val', or 'test') as separate scenario time series.

    Keeps scenarios separate so sliding windows are never built across scenario boundaries.
    """
    out = Path(output_dir)
    man = pd.read_csv(out / "split_manifest.csv")
    sids = man.loc[man["split"] == split, "scenario_id"].tolist()
    return [pd.read_parquet(out / "timeseries" / f"{sid}.parquet") for sid in sids]
