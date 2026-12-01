"""단일판매·공급계약체결 공시 원문에서 계약 필드를 추출한다.

TODO(담당자): 공시 양식 버전별 표 구조 차이, 정정공시 처리, 금액 단위(원/천원) 정규화.
"""

import re
from datetime import date

from lxml import html

from chainone_ai.schemas import Contract

_NUM = re.compile(r"[^\d.\-]")


def parse_amount(text: str | None) -> float | None:
    if not text:
        return None
    cleaned = _NUM.sub("", text)
    return float(cleaned) if cleaned not in ("", "-", ".") else None


def parse_date(text: str | None) -> date | None:
    if not text:
        return None
    m = re.search(r"(\d{4})\D?(\d{1,2})\D?(\d{1,2})", text)
    return date(int(m[1]), int(m[2]), int(m[3])) if m else None


def extract_fields(document_xml: str) -> dict[str, str]:
    """원문 표에서 '항목명 → 값' 사전을 만든다. (항목명 매핑은 parse_contract 에서)"""
    tree = html.fromstring(document_xml.encode("utf-8"))
    fields: dict[str, str] = {}
    for tr in tree.iter("tr"):
        cells = [" ".join(td.text_content().split()) for td in tr.iter("td", "th", "te", "tu")]
        cells = [c for c in cells if c]
        if len(cells) >= 2:
            fields.setdefault(cells[-2], cells[-1])
    return fields


def _find(fields: dict[str, str], *keys: str) -> str | None:
    for label, value in fields.items():
        if any(k in label for k in keys):
            return value
    return None


def parse_contract(meta: dict, document_xml: str) -> Contract:
    f = extract_fields(document_xml)
    return Contract(
        rcept_no=meta["rcept_no"],
        rcept_dt=parse_date(meta["rcept_dt"]),
        supplier_corp_code=meta["corp_code"],
        supplier_name=meta["corp_name"],
        customer_name_raw=_find(f, "계약상대", "계약 상대") or "",
        contract_title=_find(f, "판매ㆍ공급계약 내용", "체결계약명", "계약명"),
        amount_krw=parse_amount(_find(f, "계약금액")),
        revenue_ratio_pct=parse_amount(_find(f, "매출액대비", "매출액 대비")),
        start_date=parse_date(_find(f, "시작일")),
        end_date=parse_date(_find(f, "종료일")),
        is_correction="정정" in meta.get("report_nm", ""),
    )
