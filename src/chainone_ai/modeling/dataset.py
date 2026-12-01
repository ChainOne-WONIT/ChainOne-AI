"""피처 스냅샷 + 별도 확보한 상환 결과(라벨) 결합.

labels.csv 형식: corp_code, as_of_date, label  (label: 기준일 이후 관측기간 내 미상환=1)
"""

import pandas as pd

KEYS = ["corp_code", "as_of_date"]


def make_dataset(snapshots: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    snapshots = snapshots.assign(as_of_date=pd.to_datetime(snapshots["as_of_date"]))
    labels = labels.assign(as_of_date=pd.to_datetime(labels["as_of_date"]))
    return snapshots.merge(labels[KEYS + ["label"]], on=KEYS, how="inner")


def time_split(df: pd.DataFrame, valid_start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """랜덤 분할 금지: 기준일 기준으로 과거=학습, 미래=검증."""
    cut = pd.Timestamp(valid_start)
    return df[df["as_of_date"] < cut], df[df["as_of_date"] >= cut]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in KEYS + ["label"]]
