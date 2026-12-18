"""特征层：把交易流水转换为「快照 × 顾客」建模面板。

时间口径（严格防泄漏）：
    快照时刻 s；特征窗口 [s-180d, s)；标签窗口 [s, s+90d)。
    特征只使用 s 之前的数据；标签只看 s 之后 90 天内是否出现过购买。
    快照每月一个（2010-06 ~ 2011-09，共 16 个）。

特征分组（共 6 组，用于消融实验）：
    RFM             : recency / frequency / monetary 及其派生
    TREND           : 近 30/90 天活跃度、环比趋势、购买间隔
    BASKET          : 客单价、件数、商品数与多样性熵
    RETURN          : 退货行为
    TIMING          : 星期/时段偏好
    PROFILE         : 国家、顾客年龄（tenure）、季节
"""
from __future__ import annotations

import _env  # noqa: F401  (线程数设置必须早于 numpy/sklearn)

import numpy as np
import pandas as pd

import config as C
from utils import get_logger, save_json

log = get_logger("features")

FEATURE_GROUPS = {
    "RFM": ["recency_days", "n_orders", "orders_per_month", "active_months",
            "active_month_ratio", "total_spend", "spend_per_month", "aov"],
    "TREND": ["n_orders_30d", "n_orders_90d", "spend_30d", "spend_90d",
              "orders_trend", "spend_trend", "spend_30d_share",
              "mean_gap_days", "std_gap_days", "last_gap_days", "gap_ratio"],
    "BASKET": ["n_items", "items_per_order", "n_products", "products_per_order",
               "avg_unit_price", "max_order_value", "std_order_value", "product_entropy"],
    "RETURN": ["n_returns", "return_rate_orders", "return_value_ratio"],
    "TIMING": ["weekend_share", "evening_share", "mean_order_hour", "last_order_dow"],
    "PROFILE": ["tenure_days", "is_new_customer", "n_countries", "is_uk",
                "month_sin", "month_cos", "is_q4", "is_jan"],
}
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]


def prep_transactions(df: pd.DataFrame) -> pd.DataFrame:
    pur = df[(~df["is_cancel"]) & (df["Quantity"] > 0) & df["has_customer"]].copy()
    pur = pur.sort_values("InvoiceDate")
    pur["Customer ID"] = pur["Customer ID"].astype(int)
    pur["_date"] = pur["InvoiceDate"].dt.normalize()
    pur["_hour"] = pur["InvoiceDate"].dt.hour
    pur["_dow"] = pur["InvoiceDate"].dt.dayofweek
    pur["_month"] = pur["InvoiceDate"].dt.month
    pur["_week"] = pur["InvoiceDate"].dt.isocalendar().week.astype(int)
    pur["_ym"] = pur["InvoiceDate"].dt.to_period("M").astype(str)
    return pur


def _entropy(counts: np.ndarray) -> float:
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def build_snapshot(pur: pd.DataFrame, returns: pd.DataFrame, s: pd.Timestamp) -> pd.DataFrame:
    start = s - pd.Timedelta(days=C.LOOKBACK_DAYS)
    end = s + pd.Timedelta(days=C.HORIZON_DAYS)

    f = pur[(pur.InvoiceDate >= start) & (pur.InvoiceDate < s)]
    lab = pur[(pur.InvoiceDate >= s) & (pur.InvoiceDate < end)]
    if f.empty:
        return pd.DataFrame()

    # ---------------- 订单级
    orders = f.groupby(["Customer ID", "Invoice"], observed=True).agg(
        value=("gross_amount", "sum"),
        items=("Quantity", "sum"),
        n_prod=("StockCode", "nunique"),
        date=("_date", "max"),
        hour=("_hour", "first"),
        dow=("_dow", "first"),
        country=("Country", "first"),
    ).reset_index()
    orders["days_before"] = (s - orders["date"]).dt.days

    # ---------------- 顾客级：订单聚合
    og = orders.groupby("Customer ID", observed=True)
    cust = pd.DataFrame({
        "n_orders": og.size(),
        "aov": og["value"].mean(),
        "max_order_value": og["value"].max(),
        "std_order_value": og["value"].std(),
        "items_per_order": og["items"].mean(),
        "products_per_order": og["n_prod"].mean(),
        "last_date": og["date"].max(),
        "first_date": og["date"].min(),
        "n_countries": og["country"].nunique(),
        "weekend_share": og["dow"].apply(lambda x: float((x >= 5).mean())),
        "evening_share": og["hour"].apply(lambda x: float((x >= 17).mean())),
        "mean_order_hour": og["hour"].mean(),
        "last_order_dow": og["dow"].last(),
        "country": og["country"].last(),
        "last_gap_days": og["days_before"].apply(
            lambda v: float(np.sort(v.values)[-1] - np.sort(v.values)[-2]) if len(v) > 1 else np.nan),
    })
    cust["recency_days"] = (s - cust["last_date"]).dt.days
    cust["tenure_days"] = (s - cust["first_date"]).dt.days
    cust["is_new_customer"] = (cust["tenure_days"] <= 90).astype(int)

    # 购买间隔
    d = orders.sort_values(["Customer ID", "date"])
    d["prev"] = d.groupby("Customer ID")["date"].shift()
    d["gap"] = (d["date"] - d["prev"]).dt.days
    gp = d.groupby("Customer ID")["gap"]
    cust["mean_gap_days"] = gp.mean()
    cust["std_gap_days"] = gp.std()
    cust["gap_ratio"] = cust["recency_days"] / cust["mean_gap_days"].replace(0, np.nan)

    # 窗口活跃度
    for w in (30, 90):
        sel = orders[orders["days_before"] <= w]
        cust[f"n_orders_{w}d"] = sel.groupby("Customer ID").size()
        cust[f"spend_{w}d"] = sel.groupby("Customer ID")["value"].sum()
    prev90 = orders[(orders["days_before"] > 90) & (orders["days_before"] <= 180)]
    cust["orders_prev90"] = prev90.groupby("Customer ID").size()
    cust["spend_prev90"] = prev90.groupby("Customer ID")["value"].sum()

    # 活跃月份 / 周
    cust["active_months"] = orders.groupby("Customer ID")["date"].apply(
        lambda s_: s_.dt.to_period("M").nunique())
    cust["n_months_in_window"] = max((s - start).days / 30.44, 1)

    # ---------------- 商品层
    items = f.groupby("Customer ID", observed=True).agg(
        n_items=("Quantity", "sum"),
        n_products=("StockCode", "nunique"),
        total_spend=("gross_amount", "sum"),
        n_weeks=("_week", "nunique"),
    )
    cust = cust.join(items)

    prod = f[f["is_product"]].groupby(["Customer ID", "StockCode"], observed=True)["Quantity"].sum()
    ent = prod.groupby("Customer ID").apply(lambda s_: _entropy(s_.values))
    cust["product_entropy"] = ent

    # ---------------- 退货（s 之前的取消单）
    r = returns[(returns.InvoiceDate >= start) & (returns.InvoiceDate < s)]
    rg = r.groupby("Customer ID", observed=True).agg(
        n_returns=("Invoice", "nunique"),
        return_value=("gross_amount", "sum"),
    )
    cust = cust.join(rg)
    cust["n_returns"] = cust["n_returns"].fillna(0)
    cust["return_value"] = cust["return_value"].fillna(0.0)

    # ---------------- 派生
    cust["orders_per_month"] = cust["n_orders"] / cust["n_months_in_window"]
    cust["active_month_ratio"] = cust["active_months"] / cust["n_months_in_window"]
    cust["spend_per_month"] = cust["total_spend"] / cust["n_months_in_window"]
    cust["orders_trend"] = cust["n_orders_90d"].fillna(0) / (cust["orders_prev90"].fillna(0) + 1.0)
    cust["spend_trend"] = cust["spend_90d"].fillna(0) / (cust["spend_prev90"].fillna(0) + 1.0)
    cust["spend_30d_share"] = cust["spend_30d"].fillna(0) / (cust["total_spend"] + 1.0)
    cust["avg_unit_price"] = cust["total_spend"] / cust["n_items"].replace(0, np.nan)
    cust["return_rate_orders"] = cust["n_returns"] / (cust["n_orders"] + cust["n_returns"])
    cust["return_value_ratio"] = (-cust["return_value"]).clip(lower=0) / (cust["total_spend"] + 1.0)
    cust["is_uk"] = (cust["country"] == "United Kingdom").astype(int)

    m = s.month
    cust["month_sin"] = np.sin(2 * np.pi * m / 12)
    cust["month_cos"] = np.cos(2 * np.pi * m / 12)
    cust["is_q4"] = int(m in (10, 11, 12))
    cust["is_jan"] = int(m == 1)

    # ---------------- 标签（不使用任何未来特征）
    alive = set(lab["Customer ID"].unique())
    cust["y"] = (~cust.index.isin(alive)).astype(int)
    cust["snapshot"] = s
    cust["n_months_in_window"] = cust["n_months_in_window"].astype(float)
    return cust.reset_index()


def build_panel(df: pd.DataFrame) -> pd.DataFrame:
    pur = prep_transactions(df)
    returns = df[(df["is_cancel"]) & df["has_customer"]].copy()
    returns["Customer ID"] = returns["Customer ID"].astype(int)

    panels = []
    for s in C.SNAPSHOTS:
        if s + pd.Timedelta(days=C.HORIZON_DAYS) > df.InvoiceDate.max():
            raise ValueError(f"标签窗口超出交易记录范围: {s}")
        p = build_snapshot(pur, returns, s)
        churn = p["y"].mean()
        log.info("快照 %s: n=%5d, 流失率=%.3f", s.date(), len(p), churn)
        panels.append(p)
    panel = pd.concat(panels, ignore_index=True)

    # 缺失值处理：树模型可处理 NaN，但统一给「无间隔数据」的顾客补一个哨兵
    panel["std_gap_days"] = panel["std_gap_days"].fillna(0.0)
    panel["last_gap_days"] = panel["last_gap_days"].fillna(panel["recency_days"])
    panel["mean_gap_days"] = panel["mean_gap_days"].fillna(panel["recency_days"].clip(lower=1))
    panel["gap_ratio"] = panel["gap_ratio"].fillna(1.0)
    panel["product_entropy"] = panel["product_entropy"].fillna(0.0)

    panel["split"] = C.split_dates(panel["snapshot"])
    panel = panel.sort_values(["snapshot", "Customer ID"]).reset_index(drop=True)
    return panel


def main() -> None:
    df = pd.read_csv(C.CLEAN_CSV, parse_dates=["InvoiceDate"])
    panel = build_panel(df)
    panel.to_csv(C.PANEL_PARQUET, index=False)
    summary = {
        "n_rows": int(len(panel)),
        "n_customers": int(panel["Customer ID"].nunique()),
        "n_snapshots": int(panel["snapshot"].nunique()),
        "churn_rate": float(panel["y"].mean()),
        "split_sizes": panel["split"].value_counts().to_dict(),
        "split_churn": panel.groupby("split")["y"].mean().to_dict(),
        "per_snapshot": (panel.groupby(panel["snapshot"].dt.strftime("%Y-%m"))
                         .agg(n=("y", "size"), churn=("y", "mean")).reset_index()
                         .to_dict(orient="records")),
        "feature_groups": FEATURE_GROUPS,
        "n_features": len(ALL_FEATURES),
    }
    save_json(summary, C.TAB_DIR / "panel_summary.json")
    log.info("面板构建完成: %s", panel.shape)


if __name__ == "__main__":
    main()

