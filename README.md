# 基于交易流水的顾客流失预测与挽留决策分析

用 UCI Online Retail II 的 106 万条零售交易记录，预测近期购买过的顾客在未来 90 天内是否会停止购买。若只能联系风险最高的 10% 顾客，模型能覆盖多少实际流失者？

## 实验结果

按验证集平均精确率（AP）选择的 HistGradientBoosting 模型，校准后在测试集上的 AP 为 **0.6511**。按风险排序选出前 10% 的样本，其中 **72.3%** 在随后 90 天内没有购买，覆盖全部流失样本的 **15.9%**。同一顾客可以出现在多个快照中。

| 模型（校准前） | 验证集 AP | 测试集 AP | 测试集 ROC-AUC |
|---|---:|---:|---:|
| 常数概率基线 | 0.5666 | 0.4536 | 0.5000 |
| 距上次购买天数 | 0.7149 | 0.6047 | 0.6598 |
| LogisticRegression | 0.7516 | 0.6651 | 0.7486 |
| RandomForest | 0.7696 | 0.6693 | 0.7521 |
| ExtraTrees | 0.7577 | **0.6733** | **0.7558** |
| HistGradientBoosting | **0.7782** | 0.6559 | 0.7383 |
| LightGBM | 0.7684 | 0.6426 | 0.7270 |

[模型对比表](reports/tables/model_comparison.csv) · [校准及预算指标](reports/metrics.json) · [分群表现](reports/tables/segment_performance.csv)

![按风险分组的流失率与累计捕获率](reports/figures/fig12_lift.png)

## 数据与方法

1. 合并两张年度工作表，去重并剔除异常交易。原始记录共 1,067,371 行，清洗后保留 1,027,015 行。顾客级分析使用有顾客编号的有效购买记录。
2. 从 2010 年 6 月到 2011 年 9 月，每月 1 日生成一个快照。过去 180 天有购买的顾客进入样本，未来 90 天没有有效购买记为流失。
3. 用前 8 个快照训练，中间 4 个验证，最后 4 个测试。训练集内按快照分组做三折交叉验证，以平均精确率选参。表格中的 AP 对应结果文件中的 PR-AUC 字段。
4. 在验证集上做保序回归校准，比较风险排序、校准误差、分群差异和不同预算下的覆盖率。收益测算采用假设的触达成本和挽留成功率，实际增量收益仍需对照实验验证。

### 结果适用范围

- 相邻快照的标签窗口存在重叠。当前切分和滚动验证未要求所有历史标签在预测日之前已完整观测，分组交叉验证也未限制训练月份早于验证月份。因此这些数字仅用于回顾性比较，不能直接当作上线效果。
- 交易记录截至 2011 年 12 月 9 日。120 天敏感性分析中，最后一个快照的观察期不足，可能高估流失率。

## 运行方法

建议使用 Python 3.13，在项目根目录运行下列命令。首次运行需要联网下载约 45 MB 的 UCI 压缩包。

~~~bash
python -m pip install -r requirements.txt
python src/run_all.py
~~~

已有解压后的原始工作簿时可运行 `python src/run_all.py --skip-download`。已有快照面板时可运行 `python src/run_all.py --from train`。

| 路径 | 内容 |
|---|---|
| [src/download_data.py](src/download_data.py) | 下载与解压原始数据 |
| [src/data_prep.py](src/data_prep.py)、[src/eda.py](src/eda.py) | 清洗、质量检查与探索性分析 |
| [src/features.py](src/features.py)、[src/config.py](src/config.py) | 快照、特征、标签和实验参数 |
| [src/train.py](src/train.py) | 模型训练、调参和概率校准 |
| [src/analysis.py](src/analysis.py) | 特征解释、消融、分群与预算分析 |
| [reports/figures](reports/figures)、[reports/tables](reports/tables) | 图表与汇总结果 |

原始数据、逐样本预测、顾客明细、模型与运行日志仅在本地保存。完整运行会重新生成分析所需的中间文件。

## 数据来源

Chen, D. (2019). [Online Retail II](https://doi.org/10.24432/C5CG6D). UCI Machine Learning Repository.
