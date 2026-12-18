"""项目全局配置：路径、时间窗口、特征与实验设置。

所有脚本共享此文件的常量，保证「数据层—方法层—分析层」使用同一套口径。
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"
TAB_DIR = REPORTS / "tables"
METRICS_JSON = REPORTS / "metrics.json"

for _p in (DATA_INTERIM, DATA_PROCESSED, FIG_DIR, TAB_DIR):
    _p.mkdir(parents=True, exist_ok=True)

RAW_XLSX = DATA_RAW / "extracted" / "online_retail_II.xlsx"
RAW_CSV = DATA_INTERIM / "transactions_raw.csv"
CLEAN_CSV = DATA_INTERMEDIATE = DATA_INTERIM / "transactions_clean.csv"
PANEL_PARQUET = DATA_PROCESSED / "snapshot_panel.csv"

RANDOM_STATE = 42

# ---------------------------------------------------------------- 时间口径
# 特征窗口（观察窗）与预测窗口（表现窗）。
# 顾客在 s 时刻"活着" = 在 [s-180d, s) 内有购买；流失 = [s, s+90d) 内没有购买。
LOOKBACK_DAYS = 180
HORIZON_DAYS = 90

SNAPSHOT_START = pd.Timestamp("2010-06-01")
SNAPSHOT_END = pd.Timestamp("2011-09-01")
SNAPSHOTS = list(pd.date_range(SNAPSHOT_START, SNAPSHOT_END, freq="MS"))

# 仅使用在下一阶段开始前已经完整观测到的标签。
VAL_START = pd.Timestamp("2011-02-01")
TEST_START = pd.Timestamp("2011-06-01")


def split_dates(dates):
    end = dates + pd.Timedelta(days=HORIZON_DAYS)
    split = pd.Series("gap", index=dates.index)
    split.loc[end <= VAL_START] = "train"
    split.loc[(dates >= VAL_START) & (end <= TEST_START)] = "val"
    split.loc[dates >= TEST_START] = "test"
    return split


# ---------------------------------------------------------------- 业务假设
# 用于「分析层」的决策分析：一次挽留触达成本、触达成功率、顾客价值等。
# 取值偏保守，且在 analysis.targeting_sensitivity 中做敏感性分析。
CONTACT_COST = 20.0         # 每次触达成本（按数据集货币单位）
RETENTION_LIFT = 0.10       # 被触达的流失顾客中被成功挽留的比例（相对提升）
CONTACT_BUDGET_RATE = 0.10  # 默认触达比例（预算约束：前 10%）

# 模型选择指标（验证集）：PR-AUC 为主，兼顾召回率@预算
PRIMARY_METRIC = "average_precision"

MODEL_ORDER = [
    "Dummy",
    "Rule_Recency",
    "LogisticRegression",
    "RandomForest",
    "ExtraTrees",
    "HistGradientBoosting",
    "LightGBM",
]
