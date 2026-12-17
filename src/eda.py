"""数据层 EDA：季节性、购买间隔分布、队列留存、RFM 形态、数据质量与匿名偏差。

输出 6 张图 + 若干表格，全部为报告「数据层」服务。
"""
from __future__ import annotations

import _env  # noqa: F401  (线程数设置必须早于 numpy/sklearn)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

import config as C
from utils import get_logger, savefig, save_json

log = get_logger("eda")


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(C.CLEAN_CSV, parse_dates=["InvoiceDate"])
    df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")
    return df


# ---------------------------------------------------------------- 图 1 月度趋势
def fig_monthly(df: pd.DataFrame) -> pd.DataFrame:
    pur = df[(~df.is_cancel) & (df.Quantity > 0)]
    g = pur.groupby(pur.InvoiceDate.dt.to_period("M")).agg(
        revenue=("gross_amount", "sum"),
        orders=("Invoice", "nunique"),
        customers=("Customer ID", "nunique"),
    )
    g.index = g.index.to_timestamp()
    g.to_csv(C.TAB_DIR / "monthly_summary.csv", encoding="utf-8-sig")

    fig, ax1 = plt.subplots(figsize=(10, 4.2))
    ax1.bar(g.index, g["revenue"] / 1e6, width=22, color="#9DB4D6", label="销售额（百万）")
    ax1.set_ylabel("销售额（百万）")
    ax1.set_xlabel("月份")
    ax2 = ax1.twinx()
    ax2.plot(g.index, g["orders"], color="#2E5EAA", marker="o", ms=3.5, lw=1.8, label="订单数")
    ax2.plot(g.index, g["customers"], color="#E07A5F", marker="s", ms=3.2, lw=1.6, label="活跃顾客数")
    ax2.set_ylabel("订单数 / 活跃顾客数")
    ax2.grid(False)
    for ts in [pd.Timestamp("2010-11-01"), pd.Timestamp("2011-11-01")]:
        ax1.axvline(ts, color="#B03A2E", ls=":", lw=1.2)
    ax1.annotate("11 月旺季", xy=(pd.Timestamp("2010-11-01"), g["revenue"].max() / 1e6 * 0.92),
                 xytext=(pd.Timestamp("2010-06-15"), g["revenue"].max() / 1e6 * 0.95),
                 arrowprops=dict(arrowstyle="->", color="#B03A2E"), color="#B03A2E", fontsize=9)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9, frameon=False)
    ax1.set_title("图 2  月度销售额、订单数与活跃顾客数（2009-12 至 2011-12）", fontsize=11)
    fig.autofmt_xdate()
    savefig(fig, "fig02_monthly_trend.png")
    return g


# ---------------------------------------------------------------- 图 2 购买间隔
def fig_gap(df: pd.DataFrame) -> dict:
    named = df[df.CustomerID.notna()] if "CustomerID" in df else df[df["Customer ID"].notna()]
    d = named[(~named.is_cancel) & (named.Quantity > 0)][["Customer ID", "Invoice", "InvoiceDate"]]
    d = d.drop_duplicates(["Customer ID", "Invoice"]).sort_values(["Customer ID", "InvoiceDate"])
    gaps = d.groupby("Customer ID")["InvoiceDate"].diff().dt.days.dropna()
    gaps = gaps[gaps > 0]
    stats = {"p50": float(gaps.median()), "p75": float(gaps.quantile(.75)),
             "p90": float(gaps.quantile(.90)), "mean": float(gaps.mean()),
             "share_le_90": float((gaps <= 90).mean()), "n": int(len(gaps))}
    save_json(stats, C.TAB_DIR / "purchase_gap.json")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.hist(np.clip(gaps, 0, 400), bins=80, color="#2E5EAA", alpha=.85)
    ax.axvline(90, color="#B03A2E", ls="--", lw=1.4)
    ax.annotate("90 天", xy=(90, ax.get_ylim()[1] * .9), xytext=(110, ax.get_ylim()[1] * .92),
                color="#B03A2E", fontsize=9)
    ax.set_xlabel("相邻两次购买间隔（天）")
    ax.set_ylabel("顾客-间隔样本次数")
    ax.set_title("(a) 购买间隔分布", fontsize=10)

    ax = axes[1]
    xs = np.sort(gaps.values)
    ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color="#3D9970", lw=2)
    ax.axvline(90, color="#B03A2E", ls="--", lw=1.4)
    ax.axhline((gaps <= 90).mean(), color="gray", ls=":", lw=1)
    ax.set_xlim(0, 400)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("间隔（天）")
    ax.set_ylabel("累计占比")
    ax.set_title(f"(b) 累计分布：{stats['share_le_90']*100:.0f}% 的复购间隔 ≤ 90 天", fontsize=10)
    fig.suptitle("图 3  顾客复购间隔分布——90 天流失窗口的经验依据", fontsize=11, y=1.02)
    savefig(fig, "fig03_purchase_gap.png")
    return stats


# ---------------------------------------------------------------- 图 3 队列留存
def fig_cohort(df: pd.DataFrame) -> pd.DataFrame:
    pur = df[(~df.is_cancel) & (df.Quantity > 0) & df["Customer ID"].notna()]
    pur = pur.copy()
    pur["period"] = pur.InvoiceDate.dt.to_period("M")
    first = pur.groupby("Customer ID")["period"].min().rename("cohort")
    pur = pur.join(first, on="Customer ID")
    pur["offset"] = (pur.period - pur.cohort).apply(lambda x: x.n)
    pur = pur[pur.offset <= 11]
    mat = (pur.drop_duplicates(["Customer ID", "cohort", "offset"])
              .groupby(["cohort", "offset"]).size().unstack(fill_value=0))
    sizes = mat[0] if 0 in mat else mat.iloc[:, 0]
    ret = mat.div(sizes, axis=0)
    ret.to_csv(C.TAB_DIR / "cohort_retention.csv", encoding="utf-8-sig")

    show = ret.loc[ret.index >= pd.Period("2010-01", "M")].iloc[:14]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    im = ax.imshow(show.values * 100, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(show.shape[1]))
    ax.set_xticklabels([f"M+{c}" for c in show.columns], fontsize=8)
    ax.set_yticks(range(show.shape[0]))
    ax.set_yticklabels([str(i) for i in show.index], fontsize=8)
    for i in range(show.shape[0]):
        for j in range(show.shape[1]):
            v = show.values[i, j] * 100
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 55 else "#1B2A41")
    ax.set_xlabel("距首购月的时间偏移")
    ax.set_ylabel("首购队列（月）")
    ax.set_title("图 4  月度队列留存率（%，单位：该队列当月活跃顾客占比）", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=.025, pad=.02, label="留存率 (%)")
    ax.grid(False)
    savefig(fig, "fig04_cohort_retention.png")
    return ret


# ---------------------------------------------------------------- 图 4 RFM 形态
def fig_rfm(df: pd.DataFrame) -> pd.DataFrame:
    pur = df[(~df.is_cancel) & (df.Quantity > 0) & df["Customer ID"].notna()]
    asof = pur.InvoiceDate.max()
    rfm = pur.groupby("Customer ID").agg(
        recency=("InvoiceDate", lambda s: (asof - s.max()).days),
        frequency=("Invoice", "nunique"),
        monetary=("gross_amount", "sum"),
    )
    rfm.to_csv(C.TAB_DIR / "rfm_full_period.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    specs = [("recency", "R：最近一次购买距今天数", "#2E5EAA", False),
             ("frequency", "F：购买次数", "#3D9970", True),
             ("monetary", "M：累计消费额", "#E07A5F", True)]
    for ax, (col, title, color, logx) in zip(axes, specs):
        v = rfm[col].clip(lower=1)
        bins = np.logspace(0, np.log10(v.max() + 1), 45) if logx else np.linspace(0, v.quantile(.99), 45)
        ax.hist(v, bins=bins, color=color, alpha=.85)
        if logx:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel("顾客数")
        med = v.median()
        ax.axvline(med, color="k", ls=":", lw=1)
        ax.annotate(f"中位数 {med:.0f}", xy=(med, ax.get_ylim()[1] * .85), fontsize=8,
                    xytext=(5, 0), textcoords="offset points")
    fig.suptitle("图 5  顾客 RFM 指标分布（右偏严重，故 F/M 用对数坐标）", fontsize=11, y=1.04)
    savefig(fig, "fig05_rfm_distribution.png")
    return rfm


# ---------------------------------------------------------------- 图 5 数据质量
def fig_quality(q: dict) -> None:
    steps = pd.DataFrame(q["clean_steps"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    names = ["原始合并", "去重后", "剔除价格<=0", "有效购买"]
    vals = [steps.loc[0, "rows"], steps.loc[1, "rows"], steps.loc[2, "rows"], steps.loc[4, "rows"]]
    bars = ax.bar(names, np.array(vals) / 1e5, color=["#B0BEC5", "#9DB4D6", "#7FA1C9", "#2E5EAA"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * .98, f"{v:,}", ha="center",
                va="top", fontsize=8, color="white")
    ax.set_ylabel("行数（万）")
    ax.set_title("(a) 清洗各阶段保留记录数", fontsize=10)
    ax.tick_params(axis="x", labelrotation=12, labelsize=8)

    ax = axes[1]
    anon = q["anonymous"]
    parts = [anon["revenue_share"], 1 - anon["revenue_share"]]
    labels = [f"匿名交易\n{anon['revenue_share']*100:.1f}% 销售额\n{anon['row_share']*100:.1f}% 行数",
              "实名交易"]
    ax.pie(parts, labels=labels, colors=["#E07A5F", "#9DB4D6"], autopct="",
           startangle=90, textprops={"fontsize": 8.5},
           wedgeprops=dict(width=.42, edgecolor="white"))
    ax.set_title("(b) 匿名交易占比（Customer ID 缺失）", fontsize=10)
    fig.suptitle("图 1  数据质量概览", fontsize=11, y=1.03)
    savefig(fig, "fig01_data_quality.png")


# ---------------------------------------------------------------- 图 6 匿名偏差
def fig_anonymous(df: pd.DataFrame) -> None:
    pur = df[(~df.is_cancel) & (df.Quantity > 0)]
    order = pur.groupby(["Invoice"]) .agg(value=("gross_amount", "sum"),
                                          anon=("has_customer", lambda s: not s.iloc[0]),
                                          country=("Country", "first"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    ax = axes[0]
    bins = np.logspace(1, np.log10(order.value.max() + 1), 40)
    for flag, color, label in [(False, "#2E5EAA", "实名"), (True, "#E07A5F", "匿名")]:
        v = order.loc[order.anon == flag, "value"].clip(lower=1)
        ax.hist(v, bins=bins, density=True, alpha=.55, color=color,
                label=f"{label}（中位 {v.median():.0f}）")
    ax.set_xscale("log")
    ax.set_xlabel("单笔订单金额")
    ax.set_ylabel("密度")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("(a) 订单金额分布：匿名订单反而更大", fontsize=10)

    ax = axes[1]
    top = pur.Country.value_counts().head(6).index
    tab = (pur.groupby(["Country", "has_customer"]).size().unstack(fill_value=0)
              .reindex(top).fillna(0))
    anon_share = tab[False] / tab.sum(1)
    y = np.arange(len(top))
    ax.barh(y, anon_share.values * 100, color="#E07A5F")
    ax.set_yticks(y)
    ax.set_yticklabels(top, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("匿名交易占比（%）")
    ax.set_title("(b) 主要国家匿名交易占比", fontsize=10)
    for i, v in enumerate(anon_share.values * 100):
        ax.text(v + .4, i, f"{v:.1f}%", va="center", fontsize=8)
    fig.suptitle("图 6  匿名交易的结构性偏差", fontsize=11, y=1.03)
    savefig(fig, "fig06_anonymous_bias.png")


def main() -> None:
    df = load_clean()
    log.info("cleaned rows %d", len(df))
    monthly = fig_monthly(df)
    gap = fig_gap(df)
    fig_cohort(df)
    fig_rfm(df)
    q = None
    import json
    q = json.load(open(C.REPORTS / "tables" / "data_quality.json", encoding="utf-8"))
    fig_quality(q)
    fig_anonymous(df)
    log.info("EDA 图表已输出至 %s", C.FIG_DIR)


if __name__ == "__main__":
    main()


