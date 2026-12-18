"""在完成训练和分析后，核对时间切分、逐月重训和标签窗口。"""
import json
import pandas as pd
from sklearn.metrics import average_precision_score
import config as C
from train import expanding_folds


def main():
    panel = pd.read_csv(C.PANEL_PARQUET, parse_dates=["snapshot"])
    assert panel["split"].equals(C.split_dates(panel.snapshot))
    train, val, test = [panel.loc[panel.split == x, "snapshot"] for x in ("train", "val", "test")]
    horizon = pd.Timedelta(days=C.HORIZON_DAYS)
    assert train.max() + horizon <= val.min()
    assert val.max() + horizon <= test.min()
    for fit, valid in expanding_folds(train):
        assert train.iloc[fit].max() + horizon <= train.iloc[valid].min()
    walk = pd.read_csv(C.TAB_DIR / "walk_forward.csv", parse_dates=["train_through", "snapshot"])
    assert (walk.train_through + horizon <= walk.snapshot).all()
    assert set(walk.snapshot) == set(test)
    labels = pd.read_csv(C.TAB_DIR / "label_sensitivity.csv")
    last = pd.read_csv(C.CLEAN_CSV, usecols=["InvoiceDate"], parse_dates=["InvoiceDate"]).InvoiceDate.max()
    assert test.max() + horizon <= last
    n = (test + pd.Timedelta(days=int(labels.horizon_days.max())) <= last).sum()
    assert (labels.test_n == n).all() and n > 0
    metrics = json.loads(C.METRICS_JSON.read_text(encoding="utf-8"))
    preds = pd.read_csv(C.TAB_DIR / "test_predictions.csv")
    assert len(preds) == len(test)
    for col, key in [("p_raw", "test_raw"), ("p_cal", "test_calibrated")]:
        ap = average_precision_score(preds.y, preds[col])
        assert abs(ap - metrics["calibration"][key]["pr_auc"]) < 1e-8
    print("时间切分、三折验证、滚动训练、标签覆盖与测试 AP 均通过检查。")


if __name__ == "__main__":
    main()
