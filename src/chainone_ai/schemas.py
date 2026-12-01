"""파이프라인 단계 사이에서 주고받는 데이터 계약(스키마).

각 담당자는 이 스키마만 맞추면 앞/뒤 단계와 독립적으로 작업할 수 있다.
"""

from datetime import date

from pydantic import BaseModel


class DisclosureMeta(BaseModel):
    """[A] OpenDART 공시 목록 한 건."""

    rcept_no: str  # 접수번호 (PK)
    rcept_dt: date  # 접수일 = 정보가 시장에 공개된 날 (누수 방지 기준)
    corp_code: str
    corp_name: str
    stock_code: str | None = None
    report_nm: str


class Contract(BaseModel):
    """[B] 표준화된 공급계약 한 건. contracts.csv 의 한 행."""

    rcept_no: str
    rcept_dt: date
    supplier_corp_code: str  # 공시 제출 기업 (공급자)
    supplier_name: str
    customer_name_raw: str  # 공시 원문상 계약 상대방 (정제 전)
    customer_corp_code: str | None = None  # [D] 기업 식별 후 채워짐
    contract_title: str | None = None
    amount_krw: float | None = None
    revenue_ratio_pct: float | None = None  # 최근 매출액 대비 비율(%)
    start_date: date | None = None
    end_date: date | None = None
    is_correction: bool = False  # 정정공시 여부


CONTRACT_COLUMNS = list(Contract.model_fields)
