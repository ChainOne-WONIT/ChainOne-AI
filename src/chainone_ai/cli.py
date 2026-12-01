"""파이프라인 단계별 CLI. 사용: `chainone --help`"""

from datetime import date
from pathlib import Path

import pandas as pd
import typer

from chainone_ai.config import DATA_DIR, load_config

CODE_DTYPES = {"supplier_corp_code": str, "customer_corp_code": str}

app = typer.Typer(help="체인원 AI 파이프라인", no_args_is_help=True)


@app.command()
def collect(bgn_de: str, end_de: str):
    """[A] 공급계약 공시 목록 + 원문 수집. 예: chainone collect 20240101 20240131"""
    from chainone_ai.ingestion.collect import RAW_DIR, collect_documents, collect_list

    collect_list(bgn_de, end_de)
    collect_documents(RAW_DIR / f"list_{bgn_de}_{end_de}.csv")


@app.command()
def init_db():
    """[C] DB 테이블 생성."""
    from chainone_ai.db.session import init_db as _init

    _init()
    typer.echo("DB initialized")


@app.command()
def snapshot(contracts_csv: Path, start: str, end: str):
    """[G][H] 기준일별 피처 스냅샷 생성 → data/processed/snapshots.parquet"""
    cfg = load_config()["features"]
    contracts = pd.read_csv(contracts_csv, dtype=CODE_DTYPES)
    dates = [d.date() for d in pd.date_range(start, end, freq=cfg["snapshot_freq"])]
    from chainone_ai.features.snapshot import build_snapshots

    out = DATA_DIR / "processed" / "snapshots.parquet"
    build_snapshots(contracts, dates, cfg["windows_days"]).to_parquet(out, index=False)
    typer.echo(f"saved {out}")


@app.command()
def train(snapshots: Path = DATA_DIR / "processed" / "snapshots.parquet"):
    """[I][J] LightGBM 학습 (시간 기준 검증)."""
    from chainone_ai.modeling.dataset import make_dataset
    from chainone_ai.modeling.train import train as _train

    cfg = load_config()["model"]
    labels = pd.read_csv(cfg["label_path"], dtype={"corp_code": str})
    ds = make_dataset(pd.read_parquet(snapshots), labels)
    run_dir = _train(ds, cfg["lgbm_params"], cfg["valid_start"], cfg["output_dir"])
    typer.echo(f"model saved to {run_dir}")


@app.command()
def chain(contracts_csv: Path, corp_code: str, as_of: str | None = None):
    """[F][M] 특정 기업의 하류 공급망 체인 출력."""
    from chainone_ai.graph.builder import build_supply_graph
    from chainone_ai.graph.traversal import chain_paths

    contracts = pd.read_csv(contracts_csv, dtype=CODE_DTYPES)
    g = build_supply_graph(contracts, date.fromisoformat(as_of) if as_of else None)
    for p in chain_paths(g, corp_code, load_config()["graph"]["max_depth"]):
        typer.echo(" → ".join(p))


@app.command()
def predict(
    run_dir: Path,
    as_of: str,
    snapshots: Path = DATA_DIR / "processed" / "snapshots.parquet",
):
    """[K] 기준일 위험도 추론 + 설명 문장 → data/processed/risk_<as_of>.jsonl"""
    from chainone_ai.modeling.explain_text import FactorExplainer, ShapFactor
    from chainone_ai.modeling.predict import RiskModel
    from chainone_ai.schemas import RiskExplanation

    top_n = load_config().get("explain", {}).get("top_n", 4)
    snap = pd.read_parquet(snapshots)
    snap = snap[pd.to_datetime(snap["as_of_date"]) == pd.Timestamp(as_of)].reset_index(drop=True)
    if snap.empty:
        raise typer.BadParameter(f"{as_of} 기준일 스냅샷이 없습니다.")

    model = RiskModel(run_dir)
    scores = model.predict(snap)
    shap_rows = model.explain(snap, top_n=top_n)
    explainer = FactorExplainer.from_settings()

    out = DATA_DIR / "processed" / f"risk_{as_of}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for i, row in snap.iterrows():
            factors = [ShapFactor(**factor) for factor in shap_rows[i]]
            result = RiskExplanation(
                corp_code=str(row["corp_code"]),
                as_of_date=date.fromisoformat(as_of),
                risk_score=float(scores.iloc[i]),
                factors=explainer.explain(factors, top_n=top_n),
            )
            f.write(result.model_dump_json() + "\n")
    typer.echo(f"saved {out}")


if __name__ == "__main__":
    app()
