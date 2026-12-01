import json
from pathlib import Path

import joblib
import pandas as pd
import shap


class RiskModel:
    def __init__(self, run_dir: str | Path):
        run_dir = Path(run_dir)
        self.model = joblib.load(run_dir / "model.joblib")
        self.features: list[str] = json.loads((run_dir / "meta.json").read_text("utf-8"))[
            "features"
        ]
        self._explainer = shap.TreeExplainer(self.model)

    def predict(self, snapshot: pd.DataFrame) -> pd.Series:
        return pd.Series(
            self.model.predict_proba(snapshot[self.features])[:, 1],
            index=snapshot.index,
            name="risk_score",
        )

    def explain(self, snapshot: pd.DataFrame, top_n: int = 5) -> list[list[dict]]:
        """행별로 위험도에 가장 크게 기여한 피처 top_n."""
        sv = self._explainer.shap_values(snapshot[self.features])
        if isinstance(sv, list):  # 구버전 shap 은 클래스별 리스트 반환
            sv = sv[1]
        out = []
        for row_vals, (_, row) in zip(sv, snapshot[self.features].iterrows(), strict=True):
            order = abs(row_vals).argsort()[::-1][:top_n]
            out.append(
                [
                    {"feature": self.features[i], "value": row.iloc[i], "shap": float(row_vals[i])}
                    for i in order
                ]
            )
        return out
