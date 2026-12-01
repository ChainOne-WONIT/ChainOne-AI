"""계약 이력 → 방향 그래프. 간선 방향: 공급자(supplier) → 고객사(customer)."""

from datetime import date

import networkx as nx
import pandas as pd


def build_supply_graph(contracts: pd.DataFrame, as_of: date | None = None) -> nx.MultiDiGraph:
    """as_of 가 주어지면 그 날짜까지 공시된(rcept_dt <= as_of) 계약만 사용 → 미래정보 누수 방지."""
    df = contracts.dropna(subset=["customer_corp_code"])
    if as_of is not None:
        df = df[pd.to_datetime(df["rcept_dt"]).dt.date <= as_of]

    g = nx.MultiDiGraph()
    for r in df.itertuples(index=False):
        g.add_node(r.supplier_corp_code, name=r.supplier_name)
        g.add_edge(
            r.supplier_corp_code,
            r.customer_corp_code,
            key=r.rcept_no,
            amount_krw=r.amount_krw,
            revenue_ratio_pct=r.revenue_ratio_pct,
            start_date=r.start_date,
            end_date=r.end_date,
        )
    return g
