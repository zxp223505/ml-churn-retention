"""数据层：原始 Excel → 清洗后交易表 + 数据质量报告。

清洗口径（写进报告「数据层」）：
  1. 合并两张年度工作表，按业务主键去重（两表在 2010-12 月有重叠）。
  2. 去除重复行、价格 <= 0 的行、数量为 0 的行。
  3. 标记取消单（InvoiceNo 以 C 开头）与退货（数量 < 0）。
  4. 标记「非商品」条目（POST/DOT/M/BANK CHARGES 等，StockCode 不以数字开头），
     这类条目计入金额但不参与商品多样性特征。
  5. 保留 Customer ID 缺失的匿名交易用于描述性分析与偏差评估，
     但不进入顾客级建模样本。
"""
from __future__ import annotations

import _env  # noqa: F401  (线程数设置必须早于 numpy/sklearn)

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from utils import get_logger, save_json

log = get_logger("data_prep")


def load_raw() -> pd.DataFrame:
    if C.RAW_CSV.exists():
        log.info("读取缓存 %s", C.RAW_CSV)
        df = pd.read_csv(C.RAW_CSV, parse_dates=["InvoiceDate"])
    else:
        log.info("读取 Excel（首次约需 1 分钟）%s", C.RAW_XLSX)
        xl = pd.ExcelFile(C.RAW_XLSX, engine="openpyxl")
        frames = []
        for s in xl.sheet_names:
            part = xl.parse(s)
            part["sheet"] = s
            frames.append(part)
            log.info("  工作表 %s: %s", s, part.shape)
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(C.RAW_CSV, index=False)
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """逐条记录清洗步骤的样本量，形成质量报告。"""
    steps: list[dict] = []

    def record(name: str, d: pd.DataFrame, note: str = "") -> None:
        steps.append({"step": name, "rows": int(len(d)),
                      "customers": int(d["Customer ID"].nunique(dropna=True)),
                      "revenue": float((d["Quantity"] * d["Price"]).sum()),
                      "note": note})
        log.info("%-28s rows=%8d  revenue=%12.2f", name, len(d), (d["Quantity"] * d["Price"]).sum())

    record("原始合并", df, "两张年度工作表拼接")

    # --- 规范化文本字段
    for col in ("Invoice", "StockCode", "Country"):
        df[col] = df[col].astype(str).str.strip()
    df["Description"] = df["Description"].astype("string").str.strip()

    df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")
    df["has_customer"] = df["Customer ID"].notna()
    df["is_cancel"] = df["Invoice"].str.upper().str.startswith("C")
    df["is_return"] = df["Quantity"] < 0
    df["gross_amount"] = df["Quantity"] * df["Price"]
    df["is_product"] = df["StockCode"].str.match(r"^\d", na=False)
    df["invoice_year"] = df["InvoiceDate"].dt.year
    df["invoice_month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

    # --- 去重（忽略 sheet 列；两表 2010-12 重叠）
    key = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"]
    before = len(df)
    df = df.drop_duplicates(subset=key, keep="first")
    record("业务主键去重", df, f"删除 {before - len(df)} 行重复（含两表重叠）")

    # --- 价格 / 数量过滤
    before = len(df)
    df = df[df["Price"] > 0]
    record("剔除价格<=0", df, f"删除 {before - len(df)} 行（赠品/坏账调整等）")

    before = len(df)
    df = df[df["Quantity"] != 0]
    record("剔除数量=0", df, f"删除 {before - len(df)} 行")

    # --- 「有效购买」子集：用于顾客级建模
    purchase = df[(~df["is_cancel"]) & (df["Quantity"] > 0)]
    record("有效购买（含匿名）", purchase, "非取消单且数量>0")
    named = purchase[purchase["has_customer"]]
    record("有效购买（实名）", named, "进入顾客级建模的样本")
    return df, steps


def quality_summary(df: pd.DataFrame, steps: list[dict]) -> dict:
    q: dict = {}
    raw = steps[0]
    q["clean_steps"] = steps
    q["raw_rows"] = raw["rows"]
    q["clean_rows"] = int(len(df))
    q["date_min"] = str(df["InvoiceDate"].min())
    q["date_max"] = str(df["InvoiceDate"].max())

    # 匿名客户影响
    total_rev = float(df["gross_amount"].sum())
    anon = df[~df["has_customer"]]
    q["anonymous"] = {
        "row_share": float(len(anon) / len(df)),
        "revenue_share": float(anon["gross_amount"].sum() / total_rev),
        "n_customers_named": int(df["Customer ID"].nunique()),
        "n_invoices_anon": int(anon["Invoice"].nunique()),
        "countries_anon_top": anon["Country"].value_counts().head(5).to_dict(),
        "mean_order_value_anon": float(anon.groupby("Invoice")["gross_amount"].sum().mean()),
        "mean_order_value_named": float(
            df[df["has_customer"]].groupby("Invoice")["gross_amount"].sum().mean()),
    }
    # 取消 / 退货
    q["cancellation"] = {
        "cancel_rows": int(df["is_cancel"].sum()),
        "cancel_invoices": int(df.loc[df["is_cancel"], "Invoice"].nunique()),
        "cancel_invoice_share": float(df.loc[df["is_cancel"], "Invoice"].nunique()
                                      / df["Invoice"].nunique()),
        "neg_qty_rows": int(df["is_return"].sum()),
        "cancelled_value": float(df.loc[df["is_cancel"], "gross_amount"].sum()),
    }
    # 重复与异常
    q["duplicates_removed"] = int(steps[0]["rows"] - steps[1]["rows"])
    q["price_removed"] = int(steps[1]["rows"] - steps[2]["rows"])
    q["zero_qty_removed"] = int(steps[2]["rows"] - steps[3]["rows"])

    # 订单价值分布
    inv = df.groupby("Invoice")["gross_amount"].sum()
    q["invoice_value"] = {
        "mean": float(inv.mean()), "median": float(inv.median()),
        "p95": float(inv.quantile(0.95)), "max": float(inv.max()),
    }
    q["per_customer_orders"] = {
        "mean": float(df[df.has_customer].groupby("Customer ID")["Invoice"].nunique().mean()),
        "median": float(df[df.has_customer].groupby("Customer ID")["Invoice"].nunique().median()),
    }
    # 每顾客购买间隔（用于流失定义）
    named = df[df.has_customer & ~df.is_cancel & (df.Quantity > 0)]
    d = named.drop_duplicates(["Customer ID", "Invoice"])[["Customer ID", "InvoiceDate"]].sort_values(
        ["Customer ID", "InvoiceDate"])
    gaps = d.groupby("Customer ID")["InvoiceDate"].diff().dt.days.dropna()
    q["purchase_gap_days"] = {k: float(gaps.quantile(v)) for k, v in
                              {"p50": .5, "p75": .75, "p90": .9}.items()}
    q["purchase_gap_mean"] = float(gaps.mean())
    return q


def main(refresh: bool = False) -> None:
    if C.CLEAN_CSV.exists() and not refresh:
        log.info("已存在清洗结果，跳过（--refresh 强制重跑）")
        return
    df = load_raw()
    clean_df, steps = clean(df)
    clean_df.to_csv(C.CLEAN_CSV, index=False)
    q = quality_summary(clean_df, steps)
    save_json(q, C.REPORTS / "tables" / "data_quality.json")
    pd.DataFrame(steps).to_csv(C.REPORTS / "tables" / "data_quality_steps.csv", index=False)
    log.info("清洗完成：%d 行 → %s", len(clean_df), C.CLEAN_CSV)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    main(refresh=args.refresh)

