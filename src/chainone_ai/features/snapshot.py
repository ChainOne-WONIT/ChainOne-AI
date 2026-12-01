"""(corp_code, as_of_date) 단위 피처 스냅샷 테이블."""

from datetime import date

import pandas as pd

from chainone_ai.features.contract_metrics import contract_metrics
from chainone_ai.graph.builder import build_supply_graph
from chainone_ai.graph.metrics import graph_metrics


def build_snapshot(contracts: pd.DataFrame, as_of: date, windows: list[int]) -> pd.DataFrame:
    snap: pd.DataFrame | None = None
    for w in windows:
        m = contract_metrics(contracts, as_of, w)
        snap = m if snap is None else snap.merge(m, on="corp_code", how="outer")
    g = graph_metrics(build_supply_graph(contracts, as_of=as_of))
    snap = g if snap is None else snap.merge(g, on="corp_code", how="outer")
    snap.insert(1, "as_of_date", as_of)
    return snap


def build_snapshots(
    contracts: pd.DataFrame, as_of_dates: list[date], windows: list[int]
) -> pd.DataFrame:
    snaps = [build_snapshot(contracts, d, windows) for d in as_of_dates]
    return pd.concat(snaps, ignore_index=True)
