"""一键复现：下载 → 清洗 → EDA → 特征 → 训练 → 分析。

用法：
    python src/run_all.py              # 完整流程
    python src/run_all.py --skip-download
    python src/run_all.py --from train # 从某一步开始（prepare/eda/features/train/analysis）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["download", "prepare", "eda", "features", "train", "analysis"]
SCRIPTS = {
    "download": "download_data.py",
    "prepare": "data_prep.py",
    "eda": "eda.py",
    "features": "features.py",
    "train": "train.py",
    "analysis": "analysis.py",
}


# 本地可选步骤。公开仓库仅包含数据处理、训练与分析代码。
if (SRC / "build_report.py").is_file():
    STEPS.append("report")
    SCRIPTS["report"] = "build_report.py"


def run(step: str, python: str) -> None:
    cmd = [python, str(SRC / SCRIPTS[step])]
    print(f"\n===== [{step}] {' '.join(cmd)} =====", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"步骤 {step} 失败，退出码 {r.returncode}")
    print(f"===== [{step}] 完成，用时 {time.time()-t0:.1f}s =====", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--from", dest="start", default="download", choices=STEPS)
    args = ap.parse_args()
    python = sys.executable
    start = STEPS.index(args.start)
    for step in STEPS[start:]:
        if args.skip_download and step == "download":
            continue
        run(step, python)


if __name__ == "__main__":
    main()
