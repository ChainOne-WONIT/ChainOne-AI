from datetime import date

import pandas as pd

from chainone_ai.features.contract_metrics import contract_metrics


def test_window_respects_as_of():
    df = pd.DataFrame(
        {
            "rcept_dt": ["2024-01-01", "2024-05-01", "2024-12-01"],
            "supplier_corp_code": ["A", "A", "A"],
            "customer_name_raw": ["X", "Y", "X"],
            "amount_krw": [100.0, 300.0, 999.0],
            "revenue_ratio_pct": [1.0, 3.0, 9.0],
        }
    )
    m = contract_metrics(df, date(2024, 6, 30), 365).set_index("corp_code")
    assert m.loc["A", "n_contracts_365d"] == 2  # 12월 계약은 미래 → 제외
    assert m.loc["A", "amount_sum_365d"] == 400.0
