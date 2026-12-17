"""下载并解压 UCI Online Retail II 数据集（约 45 MB）。

用法：
    python src/download_data.py            # 下载 + 解压
    python src/download_data.py --check    # 只检查文件是否存在

数据来源：Chen, D. (2019). Online Retail II [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5CG6D
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from utils import get_logger  # noqa: E402

log = get_logger("download")
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ZIP_PATH = C.DATA_RAW / "online_retail_ii.zip"
XLSX_PATH = C.DATA_RAW / "extracted" / "online_retail_II.xlsx"


def download() -> None:
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 40_000_000:
        log.info("压缩包已存在，跳过下载")
    else:
        log.info("开始下载 %s", URL)
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        n = 0
        with urllib.request.urlopen(req, timeout=600) as r, open(ZIP_PATH, "wb") as f:
            while True:
                chunk = r.read(1 << 18)
                if not chunk:
                    break
                f.write(chunk)
                n += len(chunk)
                if n % (10 << 20) < (1 << 18):
                    log.info("  已下载 %.1f MB", n / 1048576)
        log.info("下载完成：%.1f MB", n / 1048576)

    if not XLSX_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extractall(C.DATA_RAW / "extracted")
        log.info("解压完成：%s", XLSX_PATH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        print(f"xlsx 存在: {XLSX_PATH.exists()}")
        return
    download()


if __name__ == "__main__":
    main()
