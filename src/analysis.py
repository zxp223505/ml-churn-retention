"""分析层：模型诊断、可解释性、时间漂移、分群误差、消融、标签敏感性与决策收益。

所有数字与图表都由测试集/走查验证真实计算得到，不做任何手工填写。
"""
from __future__ import annotations

import _env  # noqa: F401  (线程数设置必须早于 numpy/sklearn)

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (average_precision_score, roc_auc_score, roc_curve,
                             precision_recall_curve)
from sklearn.pipeline import Pipeline

import config as C
from features import ALL_FEATURES, FEATURE_GROUPS
from train import (CAT_FEATURES, NUM_FEATURES, build_models, evaluate,
                   expected_calibration_error, load_panel)
from utils import PALETTE, get_logger, save_json, savefig

log = get_logger("analysis")
OUT: dict = {}


def load_artifacts():
    metrics = json.load(open(C.METRICS_JSON, encoding="utf-8"))
    art = joblib.load(C.REPORTS / "best_model.joblib")
    return metrics, art


# ---------------------------------------------------------------- 图：模型对比
def fig_model_comparison(metrics: dict) -> pd.DataFrame:
    rows = []
    for name, m in metrics["models"].items():
        row = {"model": name}
        for split in ("val", "test"):
            for k in ("roc_auc", "pr_auc"):
                if k in m.get(split, {}):
                    row[f"{split}_{k}"] = m[split][k]
        row["test_f1"] = m.get("test", {}).get("f1_at_threshold", np.nan)
        row["test_f1_val_opt"] = m.get("test_f1_val_opt", np.nan)
        row["test_recall_budget"] = m.get("test", {}).get("recall_at_budget", np.nan)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("model")
    df = df.reindex([m for m in C.MODEL_ORDER if m in df.index])
    df.to_csv(C.TAB_DIR / "model_comparison.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    show = [m for m in df.index if m != "Dummy"]
    x = np.arange(len(show))
    w = .38
    ax = axes[0]
    for i, split in enumerate(("val", "test")):
        col = f"{split}_roc_auc"
        if col in df:
            ax.bar(x + (i - .5) * w, df.loc[show, col], w, label=split.upper(),
                   color=["#9DB4D6", "#2E5EAA"][i])
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(show, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("ROC-AUC")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("(a) 排序能力 ROC-AUC", fontsize=10)

    ax = axes[1]
    for i, split in enumerate(("val", "test")):
        col = f"{split}_pr_auc"
        if col in df:
            ax.bar(x + (i - .5) * w, df.loc[show, col], w, label=split.upper(),
                   color=["#F2B134", "#E07A5F"][i])
    ax.axhline(float(metrics["churn"]["test"]), color="gray", ls=":", lw=1)
    ax.text(len(show) - .5, float(metrics["churn"]["test"]) + .005,
            f"测试集基准流失率 {metrics['churn']['test']:.2f}", fontsize=8, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(show, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("PR-AUC")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("(b) 不平衡/排序综合指标 PR-AUC", fontsize=10)
    fig.suptitle("图 7  各模型在验证集与测试集上的表现", fontsize=11, y=1.02)
    savefig(fig, "fig07_model_comparison.png")
    return df


# ---------------------------------------------------------------- 图：ROC / PR
def fig_curves(preds: pd.DataFrame, metrics: dict):
    y = preds["y"].values
    p = preds["p_cal"].values
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fpr, tpr, _ = roc_curve(y, p)
    ax = axes[0]
    ax.plot(fpr, tpr, color="#2E5EAA", lw=2,
            label=f"最优模型 (AUC={metrics['calibration']['test_calibrated']['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1, label="随机猜测 (0.5)")
    ax.set_xlabel("假阳性率")
    ax.set_ylabel("真阳性率")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("(a) 最优模型 ROC 曲线（测试集）", fontsize=10)

    ax = axes[1]
    try:
        mp = pd.read_csv(C.TAB_DIR / "model_test_predictions.csv")
        names = [c for c in mp.columns if c not in ("y",)]
        best_name = metrics["best_model"]
        for i, name in enumerate(names):
            pre, rec, _ = precision_recall_curve(mp["y"], mp[name])
            ap = average_precision_score(mp["y"], mp[name])
            is_best = name == best_name
            ax.plot(rec, pre, lw=2.2 if is_best else 1.1,
                    color="#E07A5F" if is_best else PALETTE[i % len(PALETTE)],
                    alpha=1.0 if is_best else .65,
                    label=f"{name} ({ap:.3f})" + (" ★" if is_best else ""))
    except FileNotFoundError:
        pre, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, pre, color="#E07A5F", lw=2, label="最优模型")
    ax.axhline(y.mean(), color="gray", ls="--", lw=1, label=f"基准流失率 {y.mean():.3f}")
    ax.set_xlabel("召回率")
    ax.set_ylabel("精确率")
    ax.legend(frameon=False, fontsize=7.2, loc="lower left")
    ax.set_title("(b) 各模型 PR 曲线（括号内为 PR-AUC）", fontsize=10)
    fig.suptitle("图 8  测试集上的 ROC 与 PR 曲线", fontsize=11, y=1.02)
    savefig(fig, "fig08_roc_pr.png")


# ---------------------------------------------------------------- 图：校准
def fig_calibration(preds: pd.DataFrame, val_preds: pd.DataFrame, metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1, label="完美校准")
    for col, color, label in [("p_raw", "#9DB4D6", "未校准"), ("p_cal", "#2E5EAA", "Isotonic 校准")]:
        fr, mr = calibration_curve(preds["y"], preds[col], n_bins=10, strategy="quantile")
        ax.plot(mr, fr, marker="o", ms=4, lw=1.8, color=color, label=label)
    ax.set_xlabel("预测流失概率")
    ax.set_ylabel("实际流失比例")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ece_raw = expected_calibration_error(preds["y"].values, preds["p_raw"].values)
    ece_cal = expected_calibration_error(preds["y"].values, preds["p_cal"].values)
    ax.set_title(f"(a) 可靠性曲线（测试集）：ECE {ece_raw:.3f} → {ece_cal:.3f}", fontsize=9.5)

    ax = axes[1]
    ax.hist(preds["p_raw"], bins=50, alpha=.55, label="未校准", color="#9DB4D6")
    ax.hist(preds["p_cal"], bins=50, alpha=.55, label="校准后", color="#2E5EAA")
    ax.axvline(preds["y"].mean(), color="#B03A2E", ls=":", lw=1.2,
               label=f"真实流失率 {preds['y'].mean():.2f}")
    ax.set_xlabel("预测流失概率")
    ax.set_ylabel("顾客数")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("(b) 预测概率分布", fontsize=10)
    fig.suptitle("图 9  概率校准效果", fontsize=11, y=1.02)
    savefig(fig, "fig09_calibration.png")
    return {"ece_raw": ece_raw, "ece_cal": ece_cal}


# ---------------------------------------------------------------- 图：提升/增益
def fig_lift(preds: pd.DataFrame, metrics: dict) -> pd.DataFrame:
    df = preds.iloc[np.argsort(-preds["p_cal"].values)].reset_index(drop=True)
    df["decile"] = pd.qcut(df.index, 10, labels=False) + 1
    g = df.groupby("decile").agg(n=("y", "size"), churn=("y", "mean"), positives=("y", "sum"))
    g["lift"] = g["churn"] / df["y"].mean()
    g["cum_capture"] = g["positives"].cumsum() / df["y"].sum()
    g["cum_share"] = g["n"].cumsum() / len(df)
    g.to_csv(C.TAB_DIR / "decile_lift.csv", encoding="utf-8-sig")

    fig, ax1 = plt.subplots(figsize=(8.6, 4.2))
    ax1.bar(g.index, g["churn"], color="#9DB4D6", label="各十分位实际流失率")
    ax1.axhline(df["y"].mean(), color="#B03A2E", ls="--", lw=1.2, label="整体流失率")
    ax1.set_xlabel("按预测概率从高到低划分的十分位（1 = 最可能流失）")
    ax1.set_ylabel("实际流失率")
    ax1.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2 = ax1.twinx()
    ax2.plot(g.index, g["cum_capture"], color="#3D9970", marker="o", ms=4, lw=1.8,
             label="累计捕获率")
    ax2.set_ylabel("累计捕获的流失顾客占比")
    ax2.set_ylim(0, 1.05)
    ax2.grid(False)
    for d in g.index:
        ax1.text(d, g.loc[d, "churn"] + .01, f"×{g.loc[d,'lift']:.1f}", ha="center", fontsize=7.5)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8, frameon=False)
    ax1.set_title("图 12  测试集十分位提升图：前 20% 顾客捕获约 "
                  f"{g.loc[2,'cum_capture']*100:.0f}% 的流失", fontsize=11)
    savefig(fig, "fig12_lift.png")
    return g


# ---------------------------------------------------------------- 图：特征重要性
def fig_importance(metrics: dict) -> pd.DataFrame:
    imp = pd.read_csv(C.TAB_DIR / "permutation_importance.csv")
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#2E5EAA", alpha=.9)
    ax.set_xlabel("置换重要性（PR-AUC 下降量）")
    ax.set_title("图 10  测试集置换重要性 Top 15", fontsize=11)
    ax.tick_params(axis="y", labelsize=8.5)
    savefig(fig, "fig10_importance.png")
    return imp


# ---------------------------------------------------------------- 图：PDP
def fig_pdp(art, panel: pd.DataFrame):
    from sklearn.inspection import partial_dependence

    te = panel[panel.split == "test"]
    sample = te.sample(min(2000, len(te)), random_state=C.RANDOM_STATE)
    feats = ["active_months", "n_items", "total_spend", "spend_90d"]
    labels = ["历史活跃月份数", "购买件数", "累计消费额", "近 90 天消费额"]
    model = art["model"]  # 用未校准的树模型做 PDP：isotonic 会抹平边际效应
    X = sample[NUM_FEATURES + CAT_FEATURES].copy()
    for c in NUM_FEATURES:
        X[c] = X[c].astype(float)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    for ax, f, lab in zip(axes.ravel(), feats, labels):
        if f == "active_months":
            kw = dict(kind="average", custom_values={f: np.arange(1, 7)}, method="brute")
        else:
            kw = dict(kind="average", grid_resolution=15, percentiles=(0.02, 0.98))
        res = partial_dependence(model, X, [f], **kw)
        xs = res["grid_values"][0]
        ys = res["average"][0]
        ax.plot(xs, ys, color="#E07A5F", lw=2, marker="o", ms=3)
        ax.set_title(lab, fontsize=10)
        ax.set_ylabel("平均预测流失概率")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel(lab)
    fig.suptitle("图 11  部分依赖图（PDP）：与置换重要性一致的关键特征", fontsize=11, y=1.0)
    fig.tight_layout()
    savefig(fig, "fig11_pdp.png")


# ---------------------------------------------------------------- 走查验证
def walk_forward(panel: pd.DataFrame, metrics: dict) -> pd.DataFrame:
    best = metrics["best_model"]
    params = metrics["models"][best]["best_params"]
    rows = []
    snaps = sorted(panel["snapshot"].unique())
    frozen = pd.read_csv(C.TAB_DIR / "test_predictions.csv", parse_dates=["snapshot"])
    for s in [x for x in snaps if x >= C.TEST_START]:
        tr = panel[panel.snapshot + pd.Timedelta(days=C.HORIZON_DAYS) <= s]
        te = panel[panel.snapshot == s]
        if len(tr) < 5000 or len(te) < 500:
            continue
        pipe, _ = build_models()[best]
        pipe.set_params(**params)
        pipe.fit(tr[NUM_FEATURES + CAT_FEATURES], tr["y"])
        p = pipe.predict_proba(te[NUM_FEATURES + CAT_FEATURES])[:, 1]
        fixed = frozen[frozen.snapshot == s]
        rows.append({"train_through": str(tr.snapshot.max().date()),
                     "fixed_ap": float(average_precision_score(fixed.y, fixed.p_raw)),
                     "snapshot": s, "n": len(te), "churn": float(te["y"].mean()),
                     "roc_auc": float(roc_auc_score(te["y"], p)),
                     "pr_auc": float(average_precision_score(te["y"], p)),
                     "ece": expected_calibration_error(te["y"].values, p)})
    df = pd.DataFrame(rows)
    df.to_csv(C.TAB_DIR / "walk_forward.csv", index=False, encoding="utf-8-sig")

    fig, ax1 = plt.subplots(figsize=(9.2, 4))
    x = pd.to_datetime(df["snapshot"])
    ax1.plot(x, df["roc_auc"], marker="o", color="#2E5EAA", lw=1.8, label="ROC-AUC")
    ax1.plot(x, df["pr_auc"], marker="s", color="#E07A5F", lw=1.8, label="PR-AUC")
    ax1.plot(x, df["fixed_ap"], ls="--", color="#555555", label="固定模型 PR-AUC")
    ax1.set_ylabel("指标值")
    ax1.set_ylim(0.5, 1.0)
    ax2 = ax1.twinx()
    ax2.bar(x, df["churn"], width=18, color="#CFD8DC", alpha=.7, label="实际流失率")
    ax2.set_ylabel("当月实际流失率")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.grid(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8, frameon=False)
    ax1.set_title("图 14  走查验证（walk-forward）：仅用标签已完整观测的历史样本重训", fontsize=11)
    fig.autofmt_xdate()
    savefig(fig, "fig14_walk_forward.png")
    return df


# ---------------------------------------------------------------- 分群误差
def segment_analysis(preds: pd.DataFrame, metrics: dict) -> pd.DataFrame:
    df = preds.copy()
    df["value_tier"] = pd.qcut(df["total_spend"], 4,
                               labels=["Q1 低价值", "Q2", "Q3", "Q4 高价值"])
    df["tenure_tier"] = pd.cut(df["tenure_days"], [-1, 90, 180],
                               labels=["≤90 天", "91–180 天"])
    df["region"] = np.where(df["is_uk"] == 1, "英国", "海外")
    base = df["y"].mean()

    def agg(g):
        k = max(int(round(len(g) * C.CONTACT_BUDGET_RATE)), 1)
        top = g.sort_values("p_cal", ascending=False).head(k)
        pr = average_precision_score(g["y"], g["p_cal"]) if g["y"].nunique() > 1 else np.nan
        return pd.Series({
            "n": len(g), "churn_rate": g["y"].mean(),
            "mean_pred": g["p_cal"].mean(),
            "bias": g["p_cal"].mean() - g["y"].mean(),
            "pr_auc": pr,
            "recall_budget": top["y"].sum() / max(g["y"].sum(), 1),
            "precision_budget": top["y"].mean(),
        })

    segs = {}
    for col in ("value_tier", "tenure_tier", "region"):
        t = df.groupby(col, observed=True).apply(agg).reset_index().rename(columns={col: "segment"})
        t["dimension"] = col
        segs[col] = t
    out = pd.concat(segs.values(), ignore_index=True)
    out.to_csv(C.TAB_DIR / "segment_performance.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    dims = [("value_tier", "顾客价值分层"), ("tenure_tier", "窗口内首次购买距今天数"), ("region", "地区")]
    for ax, (dim, title) in zip(axes, dims):
        t = segs[dim]
        x = np.arange(len(t))
        ax.bar(x, t["churn_rate"], color="#9DB4D6", width=.7, label="实际流失率")
        ax.plot(x, t["mean_pred"], "o", color="#B03A2E", ms=6, label="平均预测概率")
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in t["segment"]], rotation=12, fontsize=7.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_title(title, fontsize=9.5)
        if ax is axes[0]:
            ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("图 15  分群误差诊断：预测概率与真实流失率的偏差", fontsize=11, y=1.03)
    savefig(fig, "fig15_segment.png")
    return out


# ---------------------------------------------------------------- 消融
def ablation(panel: pd.DataFrame, metrics: dict) -> pd.DataFrame:
    best = metrics["best_model"]
    base_params = metrics["models"][best]["best_params"]
    tr, va, te = (panel[panel.split == s] for s in ("train", "val", "test"))
    rows = []

    def run(cols, tag):
        from sklearn.base import clone
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
        base_pipe, _ = build_models()[best]
        clf = clone(base_pipe.named_steps["clf"])
        clf.set_params(**{k.replace("clf__", ""): v for k, v in base_params.items()})
        prep = ColumnTransformer([
            ("num", clone(base_pipe.named_steps["prep"].transformers[0][1]), cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01,
                                  sparse_output=False), CAT_FEATURES),
        ])
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        pipe.fit(tr[cols + CAT_FEATURES], tr["y"])
        pv = pipe.predict_proba(va[cols + CAT_FEATURES])[:, 1]
        pt = pipe.predict_proba(te[cols + CAT_FEATURES])[:, 1]
        rows.append({"setting": tag, "n_features": len(cols),
                     "val_pr_auc": average_precision_score(va["y"], pv),
                     "val_roc_auc": roc_auc_score(va["y"], pv),
                     "test_pr_auc": average_precision_score(te["y"], pt),
                     "test_roc_auc": roc_auc_score(te["y"], pt)})

    order = ["RFM", "TREND", "BASKET", "RETURN", "TIMING", "PROFILE"]
    cols: list[str] = []
    for g in order:
        cols = cols + [f for f in FEATURE_GROUPS[g] if f != "country"]
        run(cols, "+".join([o for o in order[:order.index(g) + 1]]))
    # 留一组
    for g in order:
        keep = [f for f in ALL_FEATURES if f != "country" and f not in FEATURE_GROUPS[g]]
        run(keep, f"去掉 {g}")

    df = pd.DataFrame(rows)
    df.to_csv(C.TAB_DIR / "ablation.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    add = df.iloc[:len(order)]
    x = np.arange(len(add))
    ax.bar(x - .2, add["val_pr_auc"], .38, color="#9DB4D6", label="验证集 PR-AUC")
    ax.bar(x + .2, add["test_pr_auc"], .38, color="#2E5EAA", label="测试集 PR-AUC")
    for xi, v in zip(x, add["test_pr_auc"]):
        ax.text(xi + .2, v + .003, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["仅RFM", "+趋势", "+购物篮", "+退货", "+时段", "+画像"], fontsize=8.5)
    ax.set_ylim(min(add["test_pr_auc"].min(), add["val_pr_auc"].min()) - .05, 1)
    ax.set_ylabel("PR-AUC")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("图 16  增量消融：逐组加入特征后的 PR-AUC 变化", fontsize=11)
    savefig(fig, "fig16_ablation.png")
    return df


# ---------------------------------------------------------------- 标签敏感性
def label_sensitivity(panel: pd.DataFrame, metrics: dict) -> pd.DataFrame:
    df = pd.read_csv(C.CLEAN_CSV, parse_dates=["InvoiceDate"])
    pur = df[(~df.is_cancel) & (df.Quantity > 0) & df.has_customer].copy()
    pur["Customer ID"] = pur["Customer ID"].astype(int)
    # 不同窗口的比较统一使用最长标签仍完整的同一批快照。
    horizons = (30, 60, 90, 120)
    full = panel.snapshot + pd.Timedelta(days=max(horizons)) <= df.InvoiceDate.max()
    panel = panel.loc[full].copy()
    snap_dates = sorted(panel["snapshot"].unique())
    best = metrics["best_model"]
    params = metrics["models"][best]["best_params"]
    rows = []

    base = panel[["snapshot", "Customer ID"] + NUM_FEATURES + CAT_FEATURES + ["split"]].copy()
    for h in horizons:
        labels = []
        for s in snap_dates:
            s = pd.Timestamp(s)
            w = pur[(pur.InvoiceDate >= s) & (pur.InvoiceDate < s + pd.Timedelta(days=h))]
            alive = set(w["Customer ID"].unique())
            sub = base[base.snapshot == s]
            lab = (~sub["Customer ID"].isin(alive)).astype(int)
            labels.append(pd.DataFrame({"snapshot": s, "Customer ID": sub["Customer ID"].values,
                                        "y": lab.values}))
        lab = pd.concat(labels, ignore_index=True)
        d = base.merge(lab, on=["snapshot", "Customer ID"], validate="one_to_one")
        if len(d) != len(base):
            raise ValueError("标签与快照未完整匹配")
        tr, va, te = (d[d.split == k] for k in ("train", "val", "test"))
        pipe, _ = build_models()[best]
        pipe.set_params(**params)
        if tr.snapshot.max() + pd.Timedelta(days=h) > te.snapshot.min():
            raise ValueError("训练标签在测试开始时尚未完整观测")
        pipe.fit(tr[NUM_FEATURES + CAT_FEATURES], tr["y"])
        p = pipe.predict_proba(te[NUM_FEATURES + CAT_FEATURES])[:, 1]
        rows.append({"horizon_days": h, "test_n": len(te), "churn_rate": float(d["y"].mean()),
                     "test_churn_rate": float(te["y"].mean()),
                     "test_pr_auc": float(average_precision_score(te["y"], p)),
                     "test_roc_auc": float(roc_auc_score(te["y"], p))})
        log.info("horizon=%d, churn=%.3f, PR-AUC=%.4f", h, d["y"].mean(), rows[-1]["test_pr_auc"])
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB_DIR / "label_sensitivity.csv", index=False, encoding="utf-8-sig")

    fig, ax1 = plt.subplots(figsize=(8.4, 4))
    ax1.plot(out["horizon_days"], out["test_pr_auc"], marker="o", color="#2E5EAA",
             lw=1.8, label="PR-AUC")
    ax1.plot(out["horizon_days"], out["test_roc_auc"], marker="s", color="#3D9970",
             lw=1.8, label="ROC-AUC")
    ax1.set_xlabel("流失标签的观察窗口（天）")
    ax1.set_ylabel("测试集指标")
    ax2 = ax1.twinx()
    ax2.bar(out["horizon_days"], out["churn_rate"], width=8, color="#F2B134", alpha=.35,
            label="标签流失率")
    ax2.set_ylabel("标签流失率")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.grid(False)
    aes = [30, 60, 90, 120]
    ax1.set_xticks(aes)
    for _, r in out.iterrows():
        ax1.annotate(f"{r.test_pr_auc:.3f}", (r.horizon_days, r.test_pr_auc),
                     textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8, frameon=False)
    ax1.set_title("图 17  标签窗口敏感性：流失定义如何影响难度与指标", fontsize=11)
    savefig(fig, "fig17_label_sensitivity.png")
    return out


# ---------------------------------------------------------------- 决策收益
def decision_curve(preds: pd.DataFrame, metrics: dict) -> pd.DataFrame:
    """比较「按模型概率排序触达」与「随机触达」的期望净收益。

    假设（均可在 config 中调整）：
      * 每位被成功挽留的顾客带来的价值 = 测试集顾客平均 180 天消费额（常数代理）；
      * 挽留成功率 RETENTION_LIFT（被触达且原本会流失的顾客中被成功挽留的比例）；
      * 每次触达成本 CONTACT_COST。
    """
    df = preds.copy()
    n = len(df)
    p = df["p_cal"].values
    y = df["y"].values
    value = float(df["total_spend"].mean())
    budgets = np.arange(0.01, 0.91, 0.01)
    rng = np.random.default_rng(C.RANDOM_STATE)
    rand_order = rng.permutation(n)
    order_p = np.argsort(-p)
    rows = []
    for b in budgets:
        k = max(int(round(n * b)), 1)
        for tag, idx in (("model", order_p[:k]), ("random", rand_order[:k])):
            rate = p[idx].mean() if tag == "model" else p.mean()
            ev = rate * C.RETENTION_LIFT * value - C.CONTACT_COST
            rows.append({"budget": b, "policy": tag, "expected_profit": float(ev * k),
                         "total_value": value * k})
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB_DIR / "decision_curve.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for tag, color, label in (("model", "#2E5EAA", "模型排序触达"),
                              ("random", "#7F8C8D", "随机触达")):
        t = out[out.policy == tag]
        ax.plot(t["budget"], t["expected_profit"] / 1e3, color=color, lw=2, label=label)
    best_row = out[out.policy == "model"].sort_values("expected_profit").iloc[-1]
    ax.axvline(best_row["budget"], color="#B03A2E", ls=":", lw=1.2)
    ax.annotate(f"最优触达比例 {best_row['budget']*100:.0f}%\n期望净收益 {best_row['expected_profit']/1e3:.0f}k",
                xy=(best_row["budget"], best_row["expected_profit"] / 1e3),
                xytext=(max(best_row["budget"] - .12, .05),
                        best_row["expected_profit"] / 1e3 * .55),
                fontsize=8.5, color="#B03A2E",
                arrowprops=dict(arrowstyle="->", color="#B03A2E"))
    ax.set_xlabel("触达预算（占活跃顾客比例）")
    ax.set_ylabel("期望净收益（千）")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title(f"图 13  决策曲线：触达成本 {C.CONTACT_COST:.0f}、挽留成功率 {C.RETENTION_LIFT:.0%}",
                 fontsize=11)
    savefig(fig, "fig13_decision_curve.png")
    return out


# ---------------------------------------------------------------- 严格冷启动
def cold_start(preds: pd.DataFrame, panel: pd.DataFrame) -> dict:
    train_ids = set(panel.loc[panel.split == "train", "Customer ID"])
    te = preds[~preds["Customer ID"].isin(train_ids)]
    old = preds[preds["Customer ID"].isin(train_ids)]
    out = {"n_cold": int(len(te)), "share": float(len(te) / len(preds))}
    if len(te) > 200 and te["y"].nunique() > 1:
        out["cold_pr_auc"] = float(average_precision_score(te["y"], te["p_cal"]))
        out["cold_roc_auc"] = float(roc_auc_score(te["y"], te["p_cal"]))
        out["cold_churn"] = float(te["y"].mean())
    out["warm_pr_auc"] = float(average_precision_score(old["y"], old["p_cal"]))
    out["warm_roc_auc"] = float(roc_auc_score(old["y"], old["p_cal"]))
    return out


# ---------------------------------------------------------------- 先验漂移校正
def prior_shift(preds: pd.DataFrame, val_preds: pd.DataFrame, panel: pd.DataFrame,
                metrics: dict) -> dict:
    """流失率随季节漂移（0.62 → 0.39），固定阈值/固定概率会失准。

    这里做一个可在生产中实现的校正：用「最近一个已完整观测的 90 天窗口」的流失率
    估计目标先验 π_t，对 logit 做平移：
        logit(p') = logit(p) + log(π_t/(1-π_t)) - log(π_v/(1-π_v))
    不使用任何未来信息（π_t 来自 t-90 天快照，其标签窗口在 t 时刻已结束）。
    """
    pi_val = float(val_preds["y"].mean())
    rate = panel.groupby("snapshot")["y"].mean()
    out_rows = []

    def corr(p, pi_t):
        lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        return 1 / (1 + np.exp(-(lg + np.log(pi_t / (1 - pi_t)) - np.log(pi_val / (1 - pi_val)))))

    for s, g in preds.groupby("snapshot"):
        prev = max(d for d in rate.index if d + pd.Timedelta(days=C.HORIZON_DAYS) <= s)
        pi_t = float(rate.get(prev, pi_val))
        p_corr = corr(g["p_cal"].values, pi_t)
        out_rows.append({
            "snapshot": str(pd.Timestamp(s).date()),
            "prior_estimated": pi_t,
            "actual_churn": float(g["y"].mean()),
            "mean_pred_raw": float(g["p_cal"].mean()),
            "mean_pred_corrected": float(p_corr.mean()),
            "ece_raw": expected_calibration_error(g["y"].values, g["p_cal"].values),
            "ece_corrected": expected_calibration_error(g["y"].values, p_corr),
            "brier_raw": float(np.mean((g["p_cal"] - g["y"]) ** 2)),
            "brier_corrected": float(np.mean((p_corr - g["y"]) ** 2)),
        })
    df = pd.DataFrame(out_rows)
    df.to_csv(C.TAB_DIR / "prior_shift.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax = axes[0]
    xs = np.arange(len(df))
    ax.plot(xs, df["actual_churn"], "o-", color="#B03A2E", label="实际流失率")
    ax.plot(xs, df["mean_pred_raw"], "s--", color="#9DB4D6", label="校正前平均预测")
    ax.plot(xs, df["mean_pred_corrected"], "^--", color="#2E5EAA", label="先验校正后平均预测")
    ax.set_xticks(xs)
    ax.set_xticklabels(df["snapshot"], rotation=20, fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(fontsize=7.8, frameon=False)
    ax.set_title("(a) 各快照的平均预测概率 vs 实际流失率", fontsize=9.5)

    ax = axes[1]
    w = .36
    ax.bar(xs - w / 2, df["ece_raw"], w, color="#9DB4D6", label="校正前 ECE")
    ax.bar(xs + w / 2, df["ece_corrected"], w, color="#2E5EAA", label="先验校正后 ECE")
    ax.set_xticks(xs)
    ax.set_xticklabels(df["snapshot"], rotation=20, fontsize=8)
    ax.set_ylabel("ECE（越低越好）")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("(b) 校准误差的变化", fontsize=9.5)
    fig.suptitle("图 18  先验漂移校正：用近期流失率对齐预测分布", fontsize=11, y=1.03)
    savefig(fig, "fig18_prior_shift.png")
    return {"per_snapshot": out_rows,
            "ece_raw_mean": float(df["ece_raw"].mean()),
            "ece_corrected_mean": float(df["ece_corrected"].mean())}


# ---------------------------------------------------------------- 业务测算
def business_case(preds: pd.DataFrame) -> pd.DataFrame:
    """在给定触达预算下测算一次营销活动的期望成本/收益（测试集口径）。

    每位被挽留顾客的价值取测试集平均 180 天消费额（常数代理）；挽留成功率与
    单次触达成本见 config。实际价值与挽留效果未知，结果仅作为量级测算。
    """
    df = preds.copy()
    n = len(df)
    p = df["p_cal"].values
    y = df["y"].values
    value = float(df["total_spend"].mean())
    order = np.argsort(-p)
    rows = []
    for b in (0.05, 0.10, 0.20, 0.30):
        k = int(round(n * b))
        idx = order[:k]
        exp_churn = float(p[idx].sum())
        cost = k * C.CONTACT_COST
        revenue = exp_churn * C.RETENTION_LIFT * value
        rows.append({
            "budget": b, "contacts": k, "contact_rate": k / n,
            "expected_churners": exp_churn,
            "actual_churners": int(y[idx].sum()),
            "precision": float(y[idx].mean()),
            "recall": float(y[idx].sum() / df["y"].sum()),
            "cost": cost, "expected_saved": exp_churn * C.RETENTION_LIFT,
            "customer_value": value,
            "expected_revenue_saved": revenue,
            "net_benefit": revenue - cost,
            "roi": (revenue - cost) / cost,
        })
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB_DIR / "business_case.csv", index=False, encoding="utf-8-sig")
    return out


def targeting_sensitivity(preds: pd.DataFrame) -> pd.DataFrame:
    """对触达成本 × 挽留成功率做敏感性分析，给出最优触达比例与净收益。"""
    df = preds.copy()
    n = len(df)
    p = df["p_cal"].values
    value = float(df["total_spend"].mean())
    order = np.argsort(-p)
    p_sorted = p[order]
    rows = []
    for cost in (5.0, 10.0, 20.0, 50.0):
        for lift in (0.05, 0.10, 0.20, 0.30):
            per_contact = p_sorted * lift * value - cost
            cum = np.cumsum(per_contact)
            k = int(np.argmax(np.r_[0.0, cum]))
            rows.append({
                "cost": cost, "lift": lift,
                "optimal_contact_rate": k / n,
                "optimal_net_benefit": float(cum[k - 1]) if k else 0.0,
                "net_per_1000": float(cum[k - 1] / k * 1000) if k else 0.0,
            })
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB_DIR / "targeting_sensitivity.csv", index=False, encoding="utf-8-sig")
    return out


def main():
    metrics, art = load_artifacts()
    panel = load_panel()
    preds = pd.read_csv(C.REPORTS / "tables" / "test_predictions.csv", parse_dates=["snapshot"])
    val_preds = pd.read_csv(C.REPORTS / "tables" / "val_predictions.csv", parse_dates=["snapshot"])

    OUT["model_comparison"] = fig_model_comparison(metrics).reset_index().to_dict(orient="records")
    fig_curves(preds, metrics)
    OUT["calibration"] = fig_calibration(preds, val_preds, metrics)
    OUT["lift"] = fig_lift(preds, metrics).reset_index().to_dict(orient="records")
    OUT["importance"] = fig_importance(metrics).head(12).to_dict(orient="records")
    fig_pdp(art, panel)
    OUT["walk_forward"] = walk_forward(panel, metrics).assign(
        snapshot=lambda d: d["snapshot"].astype(str)).to_dict(orient="records")
    OUT["segments"] = segment_analysis(preds, metrics).to_dict(orient="records")
    OUT["ablation"] = ablation(panel, metrics).to_dict(orient="records")
    OUT["label_sensitivity"] = label_sensitivity(panel, metrics).to_dict(orient="records")
    OUT["decision"] = decision_curve(preds, metrics).to_dict(orient="records")
    OUT["business_case"] = business_case(preds).to_dict(orient="records")
    OUT["targeting_sensitivity"] = targeting_sensitivity(preds).to_dict(orient="records")
    OUT["cold_start"] = cold_start(preds, panel)
    OUT["prior_shift"] = prior_shift(preds, val_preds, panel, metrics)
    save_json(OUT, C.TAB_DIR / "analysis_results.json")
    log.info("分析完成")


if __name__ == "__main__":
    main()


