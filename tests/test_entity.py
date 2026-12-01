from chainone_ai.entity.resolver import EntityResolver, normalize_name

CODES = ["001", "002", "003", "004"]
NAMES = ["삼성전자", "LG에너지솔루션", "현대자동차", "SK하이닉스"]


def test_normalize_strips_corp_suffix():
    assert normalize_name("(주)삼성전자") == normalize_name("삼성전자 주식회사") == "삼성전자"


def test_resolver_exact_after_normalize():
    assert EntityResolver(CODES, NAMES).resolve("㈜삼성전자").corp_code == "001"


def test_resolver_bm25_partial_name():
    # "엘지↔LG" 같은 표기 차이는 BM25만으로 안 됨 → 임베딩(.[nlp]) 담당
    assert EntityResolver(CODES, NAMES).resolve("LG에너지").corp_code == "002"
