"""공시 목록/원문을 data/raw 에 저장한다."""

from pathlib import Path

import pandas as pd

from chainone_ai.config import DATA_DIR, load_config
from chainone_ai.ingestion.dart_client import DartClient

RAW_DIR = DATA_DIR / "raw"


def is_supply_contract(report_nm: str, keywords: list[str]) -> bool:
    return any(k in report_nm for k in keywords)


def collect_list(bgn_de: str, end_de: str, out: Path | None = None) -> pd.DataFrame:
    cfg = load_config()["dart"]
    client = DartClient(interval_sec=cfg["request_interval_sec"])
    rows = [
        r
        for r in client.list_disclosures(bgn_de, end_de, page_count=cfg["page_count"])
        if is_supply_contract(r["report_nm"], cfg["report_keywords"])
    ]
    df = pd.DataFrame(rows)
    out = out or RAW_DIR / f"list_{bgn_de}_{end_de}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    return df


def collect_documents(list_csv: Path) -> None:
    """목록 CSV 의 rcept_no 별 원문을 data/raw/docs/{rcept_no}.xml 로 저장 (이미 있으면 건너뜀)."""
    client = DartClient(interval_sec=load_config()["dart"]["request_interval_sec"])
    doc_dir = RAW_DIR / "docs"
    doc_dir.mkdir(parents=True, exist_ok=True)
    for rcept_no in pd.read_csv(list_csv, dtype=str)["rcept_no"]:
        path = doc_dir / f"{rcept_no}.xml"
        if not path.exists():
            path.write_text(client.get_document(rcept_no), encoding="utf-8")
