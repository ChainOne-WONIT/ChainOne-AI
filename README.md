# ChainOne-AI

OpenDART 공급계약 공시로 **기업 간 공급망 그래프**를 만들고, 계약 지표 기반으로 **상환 위험도**를 예측하는 AI 레포지토리.

## 파이프라인

```mermaid
flowchart TD
 A["OpenDART 공시 목록·원문"] --> B["계약 표준화 CSV"]
 B --> C["DB 계약 이력"]
 C --> D["기업 식별 · BM25와 한국어 임베딩"]
 D --> E["NetworkX 공급망 그래프"]
 E --> F["BFS 탐색 · 공급망 지표"]
 C --> G["기준일별 계약 지표"]
 G --> H["기업별 피처 스냅샷"]
 H --> I["LightGBM 학습"]
 L["별도 확보한 상환 결과"] --> I
 I --> J["검증된 모델"]
 J --> K["위험도 추론 · SHAP 설명"]
 F --> M["공급망 체인"]
```

| 단계 | 모듈 | 산출물 |
|---|---|---|
| A 공시 수집 | `chainone_ai/ingestion` | `data/raw/list_*.csv`, `data/raw/docs/*.xml` |
| B 계약 표준화 | `chainone_ai/standardize` | `data/interim/contracts.csv` (`schemas.Contract`) |
| C 계약 이력 DB | `chainone_ai/db` | `contracts`, `companies` 테이블 |
| D 기업 식별 | `chainone_ai/entity` | `customer_corp_code` 채움 |
| E·F·M 공급망 | `chainone_ai/graph` | 그래프, BFS 체인, 노드 지표 |
| G·H 피처 | `chainone_ai/features` | `data/processed/snapshots.parquet` |
| I·J·K 모델 | `chainone_ai/modeling` | `models/<run>/model.joblib`, `meta.json` |
| K 설명 문장 | `chainone_ai/modeling/explain_text.py` | `data/processed/risk_<as_of>.jsonl` (`schemas.RiskExplanation`) |

단계 간 데이터 형식은 [`src/chainone_ai/schemas.py`](src/chainone_ai/schemas.py)에 정의돼 있습니다. 스키마만 맞추면 각자 독립적으로 작업할 수 있습니다.

## 시작하기

```bash
git clone https://github.com/ChainOne-WONIT/ChainOne-AI.git
cd ChainOne-AI
python -m venv .venv
# Windows: .venv\Scripts\activate   /  mac·linux: source .venv/bin/activate
pip install -e ".[dev]"          # 한국어 임베딩까지 쓰려면 ".[dev,nlp]", 설명 문장 다듬기는 ".[dev,llm]"
pre-commit install
cp .env.example .env             # DART_API_KEY 입력 (ANTHROPIC_API_KEY 는 선택)
pytest
```

## CLI

```bash
chainone collect 20240101 20240131                       # [A] 공시 수집
chainone init-db                                         # [C] DB 생성
chainone snapshot data/interim/contracts.csv 2019-01-01 2024-12-31   # [G][H]
chainone train                                           # [I][J]
chainone chain data/interim/contracts.csv 00126380 --as-of 2024-06-30  # [F][M]
chainone predict models/<run> 2024-12-31                 # [K] 위험도 + 설명 문장
```

## 위험도 설명 문장 [K]

`chainone predict` 는 기업별로 위험도(`risk_score`)와 SHAP 상위 항목을 계산하고, 각 항목을 화면용 문장으로 만든다.

- 위험도와 기여 방향은 **모델(SHAP)만** 정한다. Claude 는 규칙으로 만든 문장을 읽기 쉽게 다듬기만 한다.
- 다듬은 문장에 원래 없던 숫자, 판정 관련 단어(부실확률·등급·승인·거절·한도), 120자 초과가 있으면 버리고 규칙 문장을 쓴다.
- `ANTHROPIC_API_KEY` 가 없거나 호출이 실패해도 규칙 문장으로 결과를 만든다.
- 출력 `factors` 는 Backend `grade.explanation` 컬럼(JSON 배열 `[{type, message}]`)에 그대로 저장하는 형식이다.

## 규칙

- **미래 정보 누수 금지**: 기준일(as_of) 피처는 `rcept_dt <= as_of`인 공시만 사용. 학습/검증은 기준일 기준 **시간 분할** (`configs/default.yaml`의 `model.valid_start`).
- **비밀값은 `.env`에만**: API 키 커밋 금지. 데이터(`data/`)와 모델(`models/`)은 git에 올리지 않음.
- 설정값은 `configs/default.yaml`에서 관리하고 코드에 하드코딩하지 않음.
- 브랜치: `main` 보호, `feat/<단계>-<내용>` 브랜치로 PR → CI(ruff, pytest) 통과 후 머지.

## 디렉터리

```
├── configs/            # YAML 설정
├── data/               # raw / interim / processed / external(라벨)  ※ git 제외
├── models/             # 학습된 모델  ※ git 제외
├── notebooks/          # EDA (파일명: YYMMDD_이름_주제.ipynb)
├── src/chainone_ai/    # 패키지
└── tests/
```
