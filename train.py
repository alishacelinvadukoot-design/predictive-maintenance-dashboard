"""Train and evaluate the 24-hour failure classifier.

    python -m pm.train --out models/model.joblib

Writes the model artifact (model + feature names + imputation medians + healthy-data
reference statistics for drift monitoring) and a human-readable metrics.json beside it.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from pm import __version__
from pm.config import HORIZON_TICKS, SENSORS, TICK_MINUTES
from pm.features import FEATURE_NAMES, build_features, impute_frame, sanitize_frame
from pm.simulator import ONSET_RANGE, generate_history

log = logging.getLogger("pm.train")
ALERT_THRESHOLD = 0.7
ALERT_CONSECUTIVE = 2


def make_dataset(history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Clean, impute and featurise. Returns (features, meta, medians, healthy reference stats)."""
    clean = sanitize_frame(history)
    medians = {s: float(clean[s].median()) for s in SENSORS}
    clean = impute_frame(clean, "life_id", medians)
    feats = pd.concat([build_features(g) for _, g in clean.groupby("life_id", sort=False)])
    feats = feats.loc[clean.index]

    healthy = clean[clean["rul_ticks"] > ONSET_RANGE[1]]
    reference = {s: {"mean": float(healthy[s].mean()), "std": float(healthy[s].std())} for s in SENSORS}
    meta = history[["machine_id", "life_id", "rul_ticks", "label"]]
    return feats, meta, medians, reference


def new_model() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=120, max_depth=14, min_samples_leaf=5,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=0)


def alert_episode_metrics(meta: pd.DataFrame, prob: np.ndarray) -> dict:
    """Operational view: does the alert rule fire before each failure, and how early?"""
    detected, lead_hours, false_alerts, healthy_hours = 0, [], 0, 0.0
    lives = meta.assign(prob=prob).groupby("life_id", sort=False)
    for _, life in lives:
        over = (life["prob"] >= ALERT_THRESHOLD).astype(int).rolling(ALERT_CONSECUTIVE).sum() >= ALERT_CONSECUTIVE
        in_window = life["label"].to_numpy() == 1
        fired = over.to_numpy()
        if fired[in_window].any():
            detected += 1
            first = np.argmax(fired & in_window)
            lead_hours.append(float(life["rul_ticks"].iloc[first]) * TICK_MINUTES / 60)
        # false alert = an alert episode that starts while the machine is outside the 24 h window
        starts = fired & ~np.r_[False, fired[:-1]]
        false_alerts += int((starts & ~in_window).sum())
        healthy_hours += float((~in_window).sum()) * TICK_MINUTES / 60
    n = meta["life_id"].nunique()
    return {
        "failures_in_test": n,
        "failures_alerted_in_time": detected,
        "detection_rate": detected / n if n else None,
        "median_lead_time_hours": float(np.median(lead_hours)) if lead_hours else None,
        "false_alert_episodes": false_alerts,
        "false_alerts_per_1000_healthy_hours": 1000 * false_alerts / healthy_hours if healthy_hours else None,
    }


def evaluate(model, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame) -> dict:
    prob = model.predict_proba(X)[:, 1]
    out = {"roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob)}
    for thr in (0.5, ALERT_THRESHOLD):
        pred = (prob >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out[f"threshold_{thr}"] = {"precision": p, "recall": r, "f1": f1,
                                   "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    out["alerting"] = alert_episode_metrics(meta, prob)
    return json.loads(json.dumps(out, default=float))


def train(out_path: Path, machines: int, lives: int, seed: int) -> dict:
    log.info("generating history: %d machines x %d lives", machines, lives)
    history = generate_history(machines, lives, seed)
    feats, meta, medians, reference = make_dataset(history)
    X, y = feats.to_numpy(), meta["label"].to_numpy()
    log.info("dataset: %d rows, %.1f%% positive", len(y), 100 * y.mean())

    # Hold out whole machines so no machine appears in both train and test.
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr, te = next(split.split(X, y, groups=meta["machine_id"]))
    holdout_model = new_model().fit(X[tr], y[tr])
    metrics = evaluate(holdout_model, X[te], y[te], meta.iloc[te])
    log.info("holdout ROC-AUC %.3f, PR-AUC %.3f", metrics["roc_auc"], metrics["pr_auc"])

    final = new_model().fit(X, y)          # refit on everything for deployment
    final.n_jobs = 1                       # single-row inference is faster without joblib fan-out
    importance = sorted(zip(FEATURE_NAMES, final.feature_importances_), key=lambda t: -t[1])[:10]

    artifact = {
        "model": final, "feature_names": FEATURE_NAMES, "medians": medians, "reference": reference,
        "version": f"rf-{__version__}-{datetime.now(timezone.utc):%Y%m%d%H%M}",
        "horizon_ticks": HORIZON_TICKS,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path, compress=3)
    report = {"model_version": artifact["version"], "rows": int(len(y)), "positive_rate": float(y.mean()),
              "holdout": metrics, "top_features": [{"feature": f, "importance": float(i)} for f, i in importance]}
    out_path.with_name("metrics.json").write_text(json.dumps(report, indent=2))
    log.info("saved %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="models/model.joblib")
    p.add_argument("--machines", type=int, default=40)
    p.add_argument("--lives", type=int, default=2, help="run-to-failure cycles per machine")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    train(Path(a.out), a.machines, a.lives, a.seed)


if __name__ == "__main__":
    main()
