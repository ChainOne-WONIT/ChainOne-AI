import json
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from chainone_ai.modeling.dataset import feature_columns, time_split


def train(dataset: pd.DataFrame, params: dict, valid_start: str, output_dir: str | Path) -> Path:
    tr, va = time_split(dataset, valid_start)
    feats = feature_columns(dataset)
    model = lgb.LGBMClassifier(**params, verbose=-1)
    model.fit(
        tr[feats],
        tr["label"],
        eval_set=[(va[feats], va["label"])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    proba = model.predict_proba(va[feats])[:, 1]
    metrics = {
        "valid_auc": float(roc_auc_score(va["label"], proba)),
        "valid_pr_auc": float(average_precision_score(va["label"], proba)),
        "n_train": len(tr),
        "n_valid": len(va),
    }

    run_dir = Path(output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, run_dir / "model.joblib")
    (run_dir / "meta.json").write_text(
        json.dumps({"features": feats, "params": params, "metrics": metrics}, indent=2),
        encoding="utf-8",
    )
    return run_dir
