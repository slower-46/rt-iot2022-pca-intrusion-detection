# 降维对物联网入侵检测效率的影响（RT-IoT2022）

机器学习课程项目源码：基于 UCI RT-IoT2022 物联网流量数据，研究 PCA 降维对入侵检测精度与耗时的影响，并对比 KNN、随机森林及类别加权策略在类别极度不平衡场景下的表现。

## 文件说明

| 文件 | 作用 |
|---|---|
| `code/run_experiments.py` | 数据清洗、分层抽样、全维 KNN 与 PCA-{10,20,40} 对照实验；输出图 1–3 及实验汇总 CSV |
| `code/run_weighted_rf.py` | 普通随机森林与类别加权随机森林对比；输出图 4–5、各类别召回率及汇总 CSV |

## 环境依赖

```bash
pip install -r requirements.txt
```

## 数据准备

原始数据来自 [UCI Machine Learning Repository — RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt+iot+2022)（id=942，123,117 行 × 84 列，含 `Attack_type` 标签）。仓库不含原始数据，请按以下方式下载到 `data/rt_iot2022.csv`：

```python
from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

Path("data").mkdir(exist_ok=True)
ds = fetch_ucirepo(id=942)
df = pd.concat([ds.data.features, ds.data.targets], axis=1)
df.to_csv("data/rt_iot2022.csv", index=False)
```

下载后目录结构为：

```
.
├── code/
│   ├── run_experiments.py
│   └── run_weighted_rf.py
├── data/rt_iot2022.csv
└── output/            # 脚本自动创建，存放图表与结果表
```

## 运行

```bash
python code/run_experiments.py
python code/run_weighted_rf.py
```

脚本通过 `Path(__file__).resolve().parent.parent` 定位仓库根目录，因此请保持上述目录结构。

## 实验设置与主要结论

- 去重后 117,922 条，分层抽样 30,000 条；标准化、独热编码与 PCA 均仅在训练集拟合，避免数据泄漏；3 个随机种子重复取均值。
- 评估指标：准确率、宏平均 F1、少数类召回率、混淆矩阵（极度不平衡数据下采用对数色标）。
- PCA 降维至 10 维时，宏平均 F1 小幅下降，检测耗时降低约 90%，体现精度—效率权衡。
- 随机森林整体优于 KNN；类别加权未改善极小类漏报，主要受极小类绝对样本量不足限制。
