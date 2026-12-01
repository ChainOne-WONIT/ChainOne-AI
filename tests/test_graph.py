from datetime import date

import pandas as pd

from chainone_ai.graph.builder import build_supply_graph
from chainone_ai.graph.traversal import bfs_chain


def _contracts():
    return pd.DataFrame(
        {
            "rcept_no": ["1", "2", "3"],
            "rcept_dt": ["2023-01-10", "2023-06-01", "2024-03-01"],
            "supplier_corp_code": ["A", "B", "C"],
            "supplier_name": ["A", "B", "C"],
            "customer_corp_code": ["B", "C", "D"],
            "amount_krw": [1e9, 2e9, 3e9],
            "revenue_ratio_pct": [10.0, 20.0, 5.0],
            "start_date": [None] * 3,
            "end_date": [None] * 3,
        }
    )


def test_bfs_downstream():
    g = build_supply_graph(_contracts())
    assert bfs_chain(g, "A", "downstream") == {"A": 0, "B": 1, "C": 2, "D": 3}
    assert bfs_chain(g, "D", "upstream", max_depth=1) == {"D": 0, "C": 1}


def test_as_of_excludes_future_contracts():
    g = build_supply_graph(_contracts(), as_of=date(2023, 12, 31))
    assert "D" not in g
