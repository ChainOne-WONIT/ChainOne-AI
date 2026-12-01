"""OpenDART API 클라이언트.

API 문서: https://opendart.fss.or.kr/guide/main.do
"""

import io
import time
import zipfile
from collections.abc import Iterator

import httpx

from chainone_ai.config import get_settings

BASE_URL = "https://opendart.fss.or.kr/api"


class DartClient:
    def __init__(self, api_key: str | None = None, interval_sec: float = 0.5):
        self.api_key = api_key or get_settings().dart_api_key
        if not self.api_key:
            raise ValueError("DART_API_KEY 가 없습니다. .env 를 확인하세요.")
        self.interval_sec = interval_sec
        self._http = httpx.Client(base_url=BASE_URL, timeout=30)

    def _get(self, path: str, **params) -> httpx.Response:
        time.sleep(self.interval_sec)  # 호출 한도 보호
        resp = self._http.get(path, params={"crtfc_key": self.api_key, **params})
        resp.raise_for_status()
        return resp

    def list_disclosures(
        self, bgn_de: str, end_de: str, pblntf_ty: str = "I", page_count: int = 100
    ) -> Iterator[dict]:
        """공시검색(list.json). pblntf_ty='I' 는 거래소공시 (단일판매·공급계약 포함)."""
        page = 1
        while True:
            data = self._get(
                "/list.json",
                bgn_de=bgn_de,
                end_de=end_de,
                pblntf_ty=pblntf_ty,
                page_no=page,
                page_count=page_count,
            ).json()
            if data.get("status") == "013":  # 조회 데이터 없음
                return
            if data.get("status") != "000":
                raise RuntimeError(f"DART error {data.get('status')}: {data.get('message')}")
            yield from data["list"]
            if page >= int(data["total_page"]):
                return
            page += 1

    def get_document(self, rcept_no: str) -> str:
        """공시서류원본(document.xml). zip 으로 오며 내부 XML 문자열을 반환."""
        content = self._get("/document.xml", rcept_no=rcept_no).content
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            name = zf.namelist()[0]
            raw = zf.read(name)
        for enc in ("utf-8", "euc-kr", "cp949"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="ignore")

    def get_corp_codes(self) -> bytes:
        """고유번호 전체 목록(corpCode.xml, zip)."""
        return self._get("/corpCode.xml").content
