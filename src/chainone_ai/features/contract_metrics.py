"""기준일(as_of) 시점에 '이미 공개된' 계약만으로 지표를 계산한다."""

from datetime import date, timedelta

import pandas as pd


def contract_metrics(contracts: pd.DataFrame, as_of: date, window_days: int) -> pd.DataFrame:
    df = contracts.copy()
    df["rcept_dt"] = pd.to_datetime(df["rcept_dt"]).dt.date
    start = as_of - timedelta(days=window_days)
    w = df[(df["rcept_dt"] > start) & (df["rcept_dt"] <= as_of)]
    if w.empty:
        return pd.DataFrame(columns=["corp_code"])

    def hhi(g: pd.DataFrame) -> float:
        share = g.groupby("customer_name_raw")["amount_krw"].sum()
        share = share / share.sum() if share.sum() else share
        return float((share**2).sum())

    grp = w.groupby("supplier_corp_code")
    s = f"_{window_days}d"
    out = pd.DataFrame(
        {
            f"n_contracts{s}": grp.size(),
            f"amount_sum{s}": grp["amount_krw"].sum(),
            f"revenue_ratio_sum{s}": grp["revenue_ratio_pct"].sum(),
            f"revenue_ratio_max{s}": grp["revenue_ratio_pct"].max(),
            f"n_customers{s}": grp["customer_name_raw"].nunique(),
            f"customer_hhi{s}": grp.apply(hhi, include_groups=False),
        }
    )
    return out.rename_axis("corp_code").reset_index()
