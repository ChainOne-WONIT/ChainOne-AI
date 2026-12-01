"""[K] SHAP 기여도를 화면에 보여줄 한국어 문장으로 바꾼다.

위험도와 SHAP 값은 LightGBM 모델이 정한다. Claude 는 규칙으로 만든 문장을 읽기 쉽게
다듬기만 하며, 다듬은 문장이 검증을 통과하지 못하거나 호출이 실패하면 규칙 문장을 그대로 쓴다.
"""

import json
import logging
import math
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from chainone_ai.schemas import ExplanationFactor

log = logging.getLogger(__name__)

FEATURE_LABELS = {
    "n_contracts": "공급계약 건수",
    "amount_sum": "공급계약 금액 합계",
    "revenue_ratio_sum": "매출 대비 공급계약 비중 합계",
    "revenue_ratio_max": "매출 대비 최대 공급계약 비중",
    "n_customers": "거래처 수",
    "customer_hhi": "거래처 집중도",
    "n_suppliers": "공급받는 기업 수",
    "pagerank": "공급망 내 중심성",
}
_WINDOW = re.compile(r"^(?P<base>.+)_(?P<days>\d+)d$")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# 판정·대출 결과나 모델 내부를 언급하는 문장은 받지 않는다.
FORBIDDEN_WORDS = ("부실확률", "등급", "승인", "거절", "한도", "SHAP", "모델")
MAX_MESSAGE_LENGTH = 120

SYSTEM_PROMPT = f"""\
당신은 은행의 기업 고객 화면에 들어갈 신용위험 평가 근거 문장을 다듬는 역할입니다.
입력은 위험도에 영향을 준 항목 목록(JSON)이며, 각 항목에 id, type(NEGATIVE=위험을 높인 요인, \
POSITIVE=위험을 낮춘 요인), sentence 가 있습니다.

각 항목마다 sentence 의 사실을 그대로 유지하면서, 중소기업 대표나 재무 담당자가 \
한눈에 이해할 수 있는 한국어 문장 하나로 다듬어 주세요.
- 존댓말(~습니다)로, 한 문장, 공백 포함 {MAX_MESSAGE_LENGTH}자 이내로 씁니다.
- sentence 에 있는 숫자는 그대로 쓰고, 새로운 숫자나 사실을 만들지 않습니다.
- 부실확률·등급·대출 승인이나 거절·한도, 모델이나 SHAP 같은 내부 용어는 언급하지 않습니다.
- 입력의 id 를 그대로 돌려주고, 입력에 있는 모든 항목에 대해 하나씩 답합니다.
"""


class ShapFactor(BaseModel):
    """RiskModel.explain() 결과 한 건."""

    feature: str
    value: float | None = None
    shap: float

    @field_validator("value", "shap", mode="before")
    @classmethod
    def _to_float(cls, v: Any) -> float | None:
        # numpy 정수·실수와 NaN(결측 피처)을 그대로 받을 수 있게 한다.
        if v is None:
            return None
        v = float(v)
        return None if math.isnan(v) else v


class _RewrittenItem(BaseModel):
    id: int = Field(description="입력 항목의 id 를 그대로")
    message: str = Field(description="다듬은 한국어 문장 한 개")


class _RewrittenItems(BaseModel):
    items: list[_RewrittenItem] = Field(description="입력 항목마다 하나씩")


def feature_label(feature: str) -> str:
    match = _WINDOW.match(feature)
    if match:
        base = FEATURE_LABELS.get(match["base"], match["base"])
        return f"최근 {match['days']}일 {base}"
    return FEATURE_LABELS.get(feature, feature)


def format_value(feature: str, value: float | None) -> str:
    if value is None:
        return "정보 없음"
    base = _WINDOW.match(feature)["base"] if _WINDOW.match(feature) else feature
    if base == "amount_sum":
        return f"{value / 1e8:,.1f}억 원" if abs(value) >= 1e8 else f"{value:,.0f}원"
    if base.startswith("revenue_ratio"):
        return f"{value:.1f}%"
    if base in ("customer_hhi", "pagerank"):
        return f"{value:.2f}"
    return f"{value:,.0f}"


def template_factor(factor: ShapFactor) -> ExplanationFactor:
    label = feature_label(factor.feature)
    value = format_value(factor.feature, factor.value)
    if factor.shap > 0:
        return ExplanationFactor(
            type="NEGATIVE", message=f"{label}({value}) 항목이 위험도를 높였습니다."
        )
    return ExplanationFactor(
        type="POSITIVE", message=f"{label}({value}) 항목이 위험도를 낮췄습니다."
    )


def is_acceptable(template: str, candidate: str | None) -> bool:
    """다듬은 문장을 화면에 써도 되는지 검사한다."""
    if not candidate or not candidate.strip():
        return False
    text = candidate.strip()
    if len(text) > MAX_MESSAGE_LENGTH or "\n" in text:
        return False
    if any(word in text and word not in template for word in FORBIDDEN_WORDS):
        return False
    return _numbers(text) <= _numbers(template)


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text.replace(",", "")))


class FactorExplainer:
    """SHAP 상위 항목 → 화면용 문장. client 가 없으면 규칙 문장만 만든다."""

    def __init__(self, client: Any = None, model: str = "claude-opus-5-5", max_tokens: int = 4000):
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    @classmethod
    def from_settings(cls) -> "FactorExplainer":
        from chainone_ai.config import get_settings, load_config

        cfg = load_config().get("explain", {})
        api_key = get_settings().anthropic_api_key
        client = None
        if api_key:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)
        return cls(client, cfg.get("model", "claude-opus-5-5"), cfg.get("max_tokens", 4000))

    def explain(self, factors: list[ShapFactor], top_n: int = 4) -> list[ExplanationFactor]:
        picked = sorted(
            (f for f in factors if f.shap != 0), key=lambda f: abs(f.shap), reverse=True
        )[:top_n]
        templates = [template_factor(f) for f in picked]
        # 위험 요인을 먼저 보여준다 (정렬은 안정적이라 같은 종류 안에서는 기여도 순서 유지).
        templates.sort(key=lambda t: t.type == "POSITIVE")
        if not templates or self._client is None:
            return templates

        try:
            rewritten = self._rewrite(templates)
        except Exception:  # 어떤 실패든 화면은 규칙 문장으로 채운다.
            log.warning("Claude 설명 생성 실패, 규칙 문장 사용", exc_info=True)
            return templates

        return [
            ExplanationFactor(type=t.type, message=rewritten[i].strip())
            if is_acceptable(t.message, rewritten.get(i))
            else t
            for i, t in enumerate(templates)
        ]

    def _rewrite(self, templates: list[ExplanationFactor]) -> dict[int, str]:
        payload = [
            {"id": i, "type": t.type, "sentence": t.message} for i, t in enumerate(templates)
        ]
        response = self._client.messages.parse(
            model=self._model,
            max_tokens=self._max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            output_format=_RewrittenItems,
            # 안전 분류기가 요청을 거절하면 서버에서 다른 모델로 다시 시도한다.
            extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
            extra_body={"fallbacks": "default"},
        )
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            log.warning("Claude 응답이 정상 종료되지 않음: stop_reason=%s", response.stop_reason)
            return {}
        result: dict[int, str] = {}
        for item in response.parsed_output.items:
            result.setdefault(item.id, item.message)
        return result
