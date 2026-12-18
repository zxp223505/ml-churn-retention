"""方法层：模型训练、超参搜索、时间外推验证、概率校准与阈值决策。

数据切分（严格按时间）：
    train: 2010-06 ~ 2010-11（6 个快照）
    val  : 2011-02 ~ 2011-03（2 个快照，用于选模型 / 校准 / 定阈值）
    test : 2011-06 ~ 2011-09（4 个快照，只用于最终评估）

模型选择指标：验证集 PR-AUC（average precision）。
"""
from __future__ import annotations

import _env  # noqa: F401  (线程数设置必须早于 numpy/sklearn)

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C
from features import ALL_FEATURES, FEATURE_GROUPS
from utils import get_logger, save_json

warnings.filterwarnings("ignore")
log = get_logger("train")

CAT_FEATURES = ["country"]
NUM_FEATURES = [f for f in ALL_FEATURES if f not in CAT_FEATURES]


# ---------------------------------------------------------------- 预处理
def make_preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01,
                              sparse_output=False), CAT_FEATURES),
    ])


def load_panel() -> pd.DataFrame:
    p = pd.read_csv(C.PANEL_PARQUET, parse_dates=["snapshot"])
    num = [c for c in NUM_FEATURES if c in p.columns]
    p[num] = p[num].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # 使用旧版面板时也重新计算分组，避免跨阶段使用未成熟标签。
    p["split"] = C.split_dates(p["snapshot"])
    return p


# ---------------------------------------------------------------- 模型库
def build_models() -> dict:
    """返回 {name: (pipeline, param_distributions)}。"""
    models = {}

    models["LogisticRegression"] = (
        Pipeline([("prep", make_preprocessor(True)),
                  ("clf", LogisticRegression(max_iter=3000, class_weight="balanced",
                                             random_state=C.RANDOM_STATE))]),
        {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
    )
    models["RandomForest"] = (
        Pipeline([("prep", make_preprocessor(False)),
                  ("clf", RandomForestClassifier(n_estimators=300, n_jobs=1,
                                                 class_weight="balanced_subsample",
                                                 random_state=C.RANDOM_STATE))]),
        {"clf__max_depth": [6, 10, 14, None],
         "clf__min_samples_leaf": [5, 20, 50, 100],
         "clf__max_features": ["sqrt", 0.3]},
    )
    models["ExtraTrees"] = (
        Pipeline([("prep", make_preprocessor(False)),
                  ("clf", ExtraTreesClassifier(n_estimators=300, n_jobs=1,
                                               class_weight="balanced",
                                               random_state=C.RANDOM_STATE))]),
        {"clf__max_depth": [8, 14, None],
         "clf__min_samples_leaf": [10, 30, 80]},
    )
    models["HistGradientBoosting"] = (
        Pipeline([("prep", make_preprocessor(False)),
                  ("clf", HistGradientBoostingClassifier(
                      max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                      l2_regularization=1.0, early_stopping=True,
                      validation_fraction=0.15, random_state=C.RANDOM_STATE))]),
        {"clf__learning_rate": [0.03, 0.05, 0.1],
         "clf__max_leaf_nodes": [15, 31, 63],
         "clf__min_samples_leaf": [20, 50, 100]},
    )
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = (
            Pipeline([("prep", make_preprocessor(False)),
                      ("clf", LGBMClassifier(
                          n_estimators=600, learning_rate=0.05, num_leaves=31,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          reg_lambda=1.0,
                          class_weight="balanced", random_state=C.RANDOM_STATE,
                          n_jobs=1, verbosity=-1))]),
            {"clf__num_leaves": [15, 31, 63],
             "clf__learning_rate": [0.03, 0.05, 0.1],
             "clf__min_child_samples": [20, 50, 100],
             "clf__subsample": [0.7, 0.9]},
        )
    except ImportError:
        log.warning("未安装 lightgbm，跳过")
    return models


# ---------------------------------------------------------------- 指标
def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins[1:-1])
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def evaluate(y, p, threshold: float, k_rate: float = C.CONTACT_BUDGET_RATE) -> dict:
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    k = max(int(round(n * k_rate)), 1)
    order = np.argsort(-p)
    top = order[:k]
    base = y.mean()
    prec_at_k = y[top].mean()
    rec_at_k = y[top].sum() / max(y.sum(), 1)
    out = {
        "n": int(n),
        "base_rate": float(base),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "ece": expected_calibration_error(y, p),
        "precision_at_budget": float(prec_at_k),
        "recall_at_budget": float(rec_at_k),
        "lift_at_budget": float(prec_at_k / base) if base > 0 else np.nan,
        "budget_rate": k_rate,
        "threshold": float(threshold),
        "f1_at_threshold": float(f1_score(y, (p >= threshold).astype(int))),
        "precision_at_threshold": float(((p >= threshold) & (y == 1)).sum()
                                        / max((p >= threshold).sum(), 1)),
        "recall_at_threshold": float(((p >= threshold) & (y == 1)).sum() / max(y.sum(), 1)),
        "predicted_positive_rate": float((p >= threshold).mean()),
    }
    return out


def threshold_for_budget(p, rate: float = C.CONTACT_BUDGET_RATE) -> float:
    return float(np.quantile(p, 1 - rate))


def best_f1_threshold(y, p) -> float:
    """在验证集上选择使 F1 最大的概率阈值。"""
    thr_grid = np.unique(np.clip(p, 1e-6, 1 - 1e-6))
    if len(thr_grid) > 400:
        thr_grid = np.quantile(thr_grid, np.linspace(0.01, 0.99, 400))
    best_t, best_f1 = 0.5, -1.0
    for t in thr_grid:
        f1 = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def bootstrap_ci(y, p, metric_fn, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        vals.append(metric_fn(yy, p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------- 主流程
def expanding_folds(dates):
    """训练标签必须在当折验证月开始前全部可见。返回相对行号。"""
    folds = []
    end = dates + pd.Timedelta(days=C.HORIZON_DAYS)
    for date in sorted(dates.unique()):
        train_idx = np.flatnonzero(end <= date)
        valid_idx = np.flatnonzero(dates == date)
        if len(train_idx):
            folds.append((train_idx, valid_idx))
    if len(folds) < 3:
        raise ValueError("成熟训练月份不足，无法构造三折前推验证")
    return folds[-3:]


def main() -> None:
    panel = load_panel()
    tr = panel[panel.split == "train"]
    va = panel[panel.split == "val"]
    te = panel[panel.split == "test"]
    log.info("train=%d val=%d test=%d", len(tr), len(va), len(te))

    X_tr, y_tr = tr[NUM_FEATURES + CAT_FEATURES], tr["y"].values
    X_va, y_va = va[NUM_FEATURES + CAT_FEATURES], va["y"].values
    X_te, y_te = te[NUM_FEATURES + CAT_FEATURES], te["y"].values

    results: dict = {"split": {"train": len(tr), "val": len(va), "test": len(te)},
                     "churn": {"train": float(y_tr.mean()), "val": float(y_va.mean()),
                               "test": float(y_te.mean())},
                     "models": {}}

    # ---------- 基线 1：多数类
    base_p = np.full(len(y_te), y_tr.mean())
    results["models"]["Dummy"] = {
        "val": evaluate(y_va, np.full(len(y_va), y_tr.mean()), 0.5),
        "test": evaluate(y_te, base_p, 0.5),
        "notes": "以训练集流失率作为常数概率",
    }

    # ---------- 基线 2：Recency 规则
    rule_val = va["recency_days"].values.astype(float)
    rule_te = te["recency_days"].values.astype(float)
    # 规则得分：recency 越大越可能流失；用 90 天作为硬阈值
    thr_rule = 90.0
    results["models"]["Rule_Recency"] = {
        "val": {"roc_auc": float(roc_auc_score(y_va, rule_val)),
                "pr_auc": float(average_precision_score(y_va, rule_val)),
                "f1_at_threshold": float(f1_score(y_va, (rule_val >= thr_rule).astype(int))),
                "threshold": thr_rule, "n": len(y_va)},
        "test": {"roc_auc": float(roc_auc_score(y_te, rule_te)),
                 "pr_auc": float(average_precision_score(y_te, rule_te)),
                 "f1_at_threshold": float(f1_score(y_te, (rule_te >= thr_rule).astype(int))),
                 "precision_at_threshold": float(((rule_te >= thr_rule) & (y_te == 1)).sum()
                                                 / max((rule_te >= thr_rule).sum(), 1)),
                 "recall_at_threshold": float(((rule_te >= thr_rule) & (y_te == 1)).sum()
                                              / max(y_te.sum(), 1)),
                 "threshold": thr_rule, "n": len(y_te)},
        "notes": "经验规则：≥90 天未购买即判为流失",
    }

    # ---------- 模型训练 + 调参
    cv = expanding_folds(tr["snapshot"])
    models = build_models()
    fitted = {}
    all_preds: dict[str, np.ndarray] = {}
    n_iters = {"LogisticRegression": 5, "RandomForest": 8, "ExtraTrees": 6,
               "HistGradientBoosting": 10, "LightGBM": 10}
    for name, (pipe, grid) in models.items():
        n_iter = n_iters.get(name, 6)
        search = RandomizedSearchCV(
            pipe, grid, n_iter=n_iter, scoring="average_precision", cv=cv,
            random_state=C.RANDOM_STATE, n_jobs=1, refit=True, verbose=0)
        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        fitted[name] = best
        p_va = best.predict_proba(X_va)[:, 1]
        p_te = best.predict_proba(X_te)[:, 1]
        all_preds[name] = {"val": p_va, "test": p_te}
        thr = threshold_for_budget(p_va)
        thr_f1 = best_f1_threshold(y_va, p_va)
        results["models"][name] = {
            "val": evaluate(y_va, p_va, thr),
            "test": evaluate(y_te, p_te, thr),
            "threshold_val_f1": thr_f1,
            "test_f1_val_opt": float(f1_score(y_te, (p_te >= thr_f1).astype(int))),
            "test_precision_val_opt": float(((p_te >= thr_f1) & (y_te == 1)).sum()
                                            / max((p_te >= thr_f1).sum(), 1)),
            "test_recall_val_opt": float(((p_te >= thr_f1) & (y_te == 1)).sum() / max(y_te.sum(), 1)),
            "test_positive_rate_val_opt": float((p_te >= thr_f1).mean()),
            "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                            for k, v in search.best_params_.items()},
            "cv_pr_auc": float(search.best_score_),
        }
        log.info("%-24s cv PR-AUC=%.4f | val PR-AUC=%.4f | test PR-AUC=%.4f",
                 name, search.best_score_, results["models"][name]["val"]["pr_auc"],
                 results["models"][name]["test"]["pr_auc"])

    # ---------- 选模型
    candidates = [n for n in results["models"] if n not in ("Dummy", "Rule_Recency")]
    best_name = max(candidates, key=lambda n: results["models"][n]["val"]["pr_auc"])
    log.info("验证集选出最优模型：%s", best_name)
    best = fitted[best_name]
    p_va_raw = best.predict_proba(X_va)[:, 1]
    p_te_raw = best.predict_proba(X_te)[:, 1]

    # ---------- 概率校准（isotonic，在验证集上拟合）
    cal = CalibratedClassifierCV(FrozenEstimator(best), method="isotonic")
    cal.fit(X_va, y_va)
    p_va_cal = cal.predict_proba(X_va)[:, 1]
    p_te_cal = cal.predict_proba(X_te)[:, 1]
    thr_cal = threshold_for_budget(p_va_cal)
    thr_raw = threshold_for_budget(p_va_raw)

    results["best_model"] = best_name
    results["calibration"] = {
        "val_raw": evaluate(y_va, p_va_raw, thr_raw),
        "val_calibrated": evaluate(y_va, p_va_cal, thr_cal),
        "test_raw": evaluate(y_te, p_te_raw, thr_raw),
        "test_calibrated": evaluate(y_te, p_te_cal, thr_cal),
        "method": "isotonic",
    }
    results["calibration"]["test_calibrated"]["auc_ci95"] = list(
        bootstrap_ci(y_te, p_te_cal, roc_auc_score))
    results["calibration"]["test_calibrated"]["pr_auc_ci95"] = list(
        bootstrap_ci(y_te, p_te_cal, average_precision_score))

    # ---------- 阈值选择：F1 最优（仅用验证集）
    prec, rec, ths = precision_recall_curve(y_va, p_va_cal)
    f1s = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    best_thr_f1 = float(ths[np.argmax(f1s[:-1])]) if len(ths) else 0.5
    results["threshold_policy"] = {
        "budget_rate": C.CONTACT_BUDGET_RATE,
        "threshold_budget": thr_cal,
        "threshold_f1": best_thr_f1,
        "test_at_f1_threshold": evaluate(y_te, p_te_cal, best_thr_f1),
    }

    # ---------- 逐快照稳定性（时间漂移）
    per = []
    te2 = te.copy()
    te2["p"] = p_te_cal
    for s, g in te2.groupby(te2.snapshot.dt.strftime("%Y-%m")):
        per.append({"snapshot": s, "n": int(len(g)), "churn": float(g.y.mean()),
                    "pr_auc": float(average_precision_score(g.y, g.p)) if g.y.nunique() > 1 else np.nan,
                    "roc_auc": float(roc_auc_score(g.y, g.p)) if g.y.nunique() > 1 else np.nan,
                    "ece": expected_calibration_error(g.y.values, g.p.values)})
    results["per_snapshot_test"] = per

    # ---------- 特征重要性（置换，测试集）
    imp = permutation_importance(cal, X_te, y_te, scoring="average_precision",
                                 n_repeats=8, random_state=C.RANDOM_STATE, n_jobs=1)
    imp_df = pd.DataFrame({"feature": X_te.columns, "importance": imp.importances_mean,
                           "std": imp.importances_std}).sort_values("importance", ascending=False)
    imp_df.to_csv(C.TAB_DIR / "permutation_importance.csv", index=False, encoding="utf-8-sig")
    results["top_features"] = imp_df.head(15).to_dict(orient="records")

    # ---------- 保存预测与模型
    pred = te[["snapshot", "Customer ID", "y", "recency_days", "n_orders", "total_spend",
               "tenure_days", "country", "is_uk"]].copy()
    pred["p_raw"] = p_te_raw
    pred["p_cal"] = p_te_cal
    pred.to_csv(C.REPORTS / "tables" / "test_predictions.csv", index=False, encoding="utf-8-sig")

    va_out = va[["snapshot", "Customer ID", "y"]].copy()
    va_out["p_raw"] = p_va_raw
    va_out["p_cal"] = p_va_cal
    va_out.to_csv(C.REPORTS / "tables" / "val_predictions.csv", index=False, encoding="utf-8-sig")

    dump({"model": best, "calibrator": cal, "features": NUM_FEATURES + CAT_FEATURES},
         C.REPORTS / "best_model.joblib")

    # 各模型预测（用于模型对比曲线与后续分析）
    model_preds = pd.DataFrame({"y": y_te}).reset_index(drop=True)
    for name, d in all_preds.items():
        model_preds[name] = d["test"]
    model_preds.to_csv(C.TAB_DIR / "model_test_predictions.csv", index=False, encoding="utf-8-sig")

    long_rows = []
    for name, d in all_preds.items():
        for split, yv, pv in (("val", y_va, d["val"]), ("test", y_te, d["test"])):
            long_rows.append(pd.DataFrame({"split": split, "model": name, "y": yv, "p": pv}))
    pd.concat(long_rows, ignore_index=True).to_csv(
        C.TAB_DIR / "model_predictions_long.csv", index=False, encoding="utf-8-sig")

    save_json(results, C.METRICS_JSON)
    log.info("训练完成，最优模型=%s，结果写入 %s", best_name, C.METRICS_JSON)


if __name__ == "__main__":
    main()


