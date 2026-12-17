"""通用工具：日志、JSON 落盘、绘图风格、指标格式化。"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import REPORTS, METRICS_JSON

# ------------------------------------------------------------------ 绘图
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.autolayout": False,
})

PALETTE = ["#2E5EAA", "#E07A5F", "#3D9970", "#B07AA1", "#F2B134", "#7F8C8D", "#C0392B"]


def set_style() -> None:
    """统一风格（部分脚本单独 import 时调用）。"""
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"]})


# ------------------------------------------------------------------ 日志
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


# ------------------------------------------------------------------ JSON
def save_json(obj, path: Path = METRICS_JSON) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: Path = METRICS_JSON) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    import numpy as np
    import pandas as pd

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    if isinstance(o, Path):
        return str(o)
    return str(o)


def fig_path(name: str) -> Path:
    return REPORTS / "figures" / name


def savefig(fig, name: str) -> Path:
    p = fig_path(name)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def md_table(df, floatfmt: str = "{:.3f}") -> str:
    """将 DataFrame 转为 Markdown 表格（用于报告自动生成）。"""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(floatfmt.format(v))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
