from types import SimpleNamespace

from chainone_ai.modeling.explain_text import (
    FactorExplainer,
    ShapFactor,
    _RewrittenItem,
    _RewrittenItems,
    feature_label,
    format_value,
    is_acceptable,
    template_factor,
)
from chainone_ai.schemas import ExplanationFactor

HHI = ShapFactor(feature="customer_hhi_365d", value=0.62, shap=0.8)
CONTRACTS = ShapFactor(feature="n_contracts_90d", value=7, shap=-0.3)


class FakeClient:
    """messages.parse 만 흉내 낸다. 받은 요청은 calls 에 남긴다."""

    def __init__(self, response=None, error: Exception | None = None):
        self.calls: list[dict] = []
        self._response = response
        self._error = error
        self.messages = self

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._response


def reply(*messages: str, stop_reason: str = "end_turn"):
    items = [_RewrittenItem(id=i, message=m) for i, m in enumerate(messages)]
    return SimpleNamespace(stop_reason=stop_reason, parsed_output=_RewrittenItems(items=items))


def test_feature_label_reads_window_suffix():
    assert feature_label("customer_hhi_365d") == "최근 365일 거래처 집중도"
    assert feature_label("pagerank") == "공급망 내 중심성"
    assert feature_label("unknown_feature") == "unknown_feature"


def test_format_value_by_feature_kind():
    assert format_value("amount_sum_90d", 1_230_000_000) == "12.3억 원"
    assert format_value("revenue_ratio_max_365d", 12.345) == "12.3%"
    assert format_value("customer_hhi_365d", 0.618) == "0.62"
    assert format_value("n_contracts_90d", 7) == "7"
    assert format_value("n_contracts_90d", None) == "정보 없음"


def test_shap_factor_accepts_missing_values():
    assert ShapFactor(feature="pagerank", value=float("nan"), shap=0.1).value is None


def test_template_direction_follows_shap_sign():
    assert template_factor(HHI) == ExplanationFactor(
        type="NEGATIVE", message="최근 365일 거래처 집중도(0.62) 항목이 위험도를 높였습니다."
    )
    assert template_factor(CONTRACTS).type == "POSITIVE"


def test_without_client_uses_templates_negative_first():
    result = FactorExplainer().explain([CONTRACTS, HHI])

    assert [f.type for f in result] == ["NEGATIVE", "POSITIVE"]
    assert result[0].message == template_factor(HHI).message


def test_explain_keeps_top_n_by_magnitude_and_drops_zero():
    tiny = ShapFactor(feature="pagerank", value=0.1, shap=0.01)
    zero = ShapFactor(feature="n_suppliers", value=2, shap=0.0)

    result = FactorExplainer().explain([tiny, zero, CONTRACTS, HHI], top_n=2)

    assert len(result) == 2
    assert all("중심성" not in f.message for f in result)


def test_valid_rewrite_is_used():
    client = FakeClient(
        reply(
            "최근 365일 거래처 집중도가 0.62로 높아 특정 거래처 의존도가 큽니다.",
            "최근 90일 공급계약이 7건으로 꾸준합니다.",
        )
    )

    result = FactorExplainer(client).explain([HHI, CONTRACTS])

    assert result[0].message.startswith("최근 365일 거래처 집중도가 0.62로")
    assert result[1].message == "최근 90일 공급계약이 7건으로 꾸준합니다."
    request = client.calls[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["extra_body"] == {"fallbacks": "default"}


def test_invalid_rewrite_falls_back_per_item():
    client = FakeClient(
        reply(
            "최근 365일 거래처 집중도가 0.75로 높습니다.",  # 없는 숫자
            "최근 90일 공급계약 7건 덕분에 한도가 유지됩니다.",  # 판정 관련 단어
        )
    )

    result = FactorExplainer(client).explain([HHI, CONTRACTS])

    assert [f.message for f in result] == [
        template_factor(HHI).message,
        template_factor(CONTRACTS).message,
    ]


def test_client_error_or_abnormal_stop_falls_back():
    for client in (
        FakeClient(error=RuntimeError("network down")),
        FakeClient(reply("문장", stop_reason="max_tokens")),
    ):
        assert FactorExplainer(client).explain([HHI]) == [template_factor(HHI)]


def test_is_acceptable_rules():
    template = "최근 365일 거래처 집중도(0.62) 항목이 위험도를 높였습니다."
    assert is_acceptable(template, "최근 365일 거래처 집중도가 0.62로 높습니다.")
    assert not is_acceptable(template, " ")
    assert not is_acceptable(template, "첫 줄\n둘째 줄")
    assert not is_acceptable(template, "가" * 121)
    assert not is_acceptable(template, "모델이 0.62를 위험 신호로 봤습니다.")
