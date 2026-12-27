
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, recall_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
SEEDS = [42, 2024, 2026]
TEST_SIZE = 0.3

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 与主实验一致的抽样（相同参数，保证划分一致）
df = pd.read_csv(ROOT / "data" / "rt_iot2022_clean.csv")
TARGET = "Attack_type"
X_all, y_all = df.drop(columns=[TARGET]), df[TARGET]
X_s, _, y_s, _ = train_test_split(
    X_all, y_all, train_size=30000, stratify=y_all, random_state=42)

cat_cols = X_s.select_dtypes(include=["object", "str"]).columns.tolist()
num_cols = [c for c in X_s.columns if c not in cat_cols]
classes = sorted(y_s.unique())
class_sizes = y_s.value_counts()
minority = class_sizes[class_sizes < 1000].index.tolist()  # 抽样后不足千条的少数类
print(f"少数类（抽样后 <1000 条）：{minority}")

runs, per_class = [], []
cms = {}
for seed in SEEDS:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_s, y_s, test_size=TEST_SIZE, stratify=y_s, random_state=seed)
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    Z_tr, Z_te = pre.fit_transform(X_tr), pre.transform(X_te)

    for name, cw in [("普通随机森林", None), ("类别加权随机森林", "balanced")]:
        t0 = time.perf_counter()
        rf = RandomForestClassifier(n_estimators=200, class_weight=cw,
                                    random_state=seed, n_jobs=-1)
        rf.fit(Z_tr, y_tr)
        train_t = time.perf_counter() - t0
        y_pred = rf.predict(Z_te)

        rec = recall_score(y_te, y_pred, labels=classes, average=None, zero_division=0)
        cm = confusion_matrix(y_te, y_pred, labels=classes)
        fn_minority = int(sum(cm[classes.index(c)].sum() - cm[classes.index(c), classes.index(c)]
                              for c in minority))
        runs.append({"seed": seed, "模型": name,
                     "准确率": accuracy_score(y_te, y_pred),
                     "宏平均F1": f1_score(y_te, y_pred, average="macro", zero_division=0),
                     "少数类漏报总数": fn_minority, "训练耗时s": train_t})
        for c, r in zip(classes, rec):
            per_class.append({"seed": seed, "模型": name, "类别": c, "召回率": r,
                              "测试集样本数": int((y_te == c).sum())})
        print(f"  seed={seed} {name}：acc={runs[-1]['准确率']:.4f} "
              f"macroF1={runs[-1]['宏平均F1']:.4f} 少数类漏报={fn_minority}")
        if seed == SEEDS[0]:
            cms[name] = cm

res = pd.DataFrame(runs)
res.to_csv(OUT / "weighted_rf_runs_raw.csv", index=False, encoding="utf-8-sig")
summary = res.groupby("模型", sort=False).agg(
    准确率均值=("准确率", "mean"), 准确率标准差=("准确率", "std"),
    宏平均F1均值=("宏平均F1", "mean"), 宏平均F1标准差=("宏平均F1", "std"),
    少数类漏报均值=("少数类漏报总数", "mean"), 训练耗时均值s=("训练耗时s", "mean"),
).reset_index()
summary.to_csv(OUT / "weighted_rf_summary.csv", index=False, encoding="utf-8-sig")
print("\n===== 汇总（3 个种子均值±标准差） =====")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

pc = pd.DataFrame(per_class)
pc_mean = pc.groupby(["模型", "类别"], sort=False).agg(
    召回率均值=("召回率", "mean"), 召回率标准差=("召回率", "std"),
    测试集样本数=("测试集样本数", "first")).reset_index()
pc_mean.to_csv(OUT / "weighted_rf_per_class_recall.csv", index=False, encoding="utf-8-sig")
print("\n===== 少数类召回率（3 种子均值） =====")
print(pc_mean[pc_mean["类别"].isin(minority)].to_string(
    index=False, float_format=lambda v: f"{v:.3f}"))

# 图4：少数类召回率对比
sub = pc_mean[pc_mean["类别"].isin(minority)]
fig, ax = plt.subplots(figsize=(9, 4.5))
xpos = np.arange(len(minority))
for i, (name, color) in enumerate([("普通随机森林", "#4C78A8"), ("类别加权随机森林", "#E45756")]):
    vals = sub[sub["模型"] == name].set_index("类别").loc[minority, "召回率均值"]
    ax.bar(xpos + (i - 0.5) * 0.36, vals, width=0.36, label=name, color=color)
ax.set_xticks(xpos)
ax.set_xticklabels(minority, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("召回率（3 次重复均值）")
ax.set_ylim(0, 1.05)
ax.set_title("普通 vs 类别加权随机森林：少数类召回率对比")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "fig4_weighted_rf_minority_recall.png", dpi=200)
plt.close(fig)

# 图5：类别加权模型混淆矩阵（seed=42）
# 类别极度不平衡，采用对数色标并在格内标注样本数，使少数类混淆情况可见。
from matplotlib.colors import LogNorm
fig, ax = plt.subplots(figsize=(9, 7.5))
cm_rf = cms["类别加权随机森林"]
vmax = max(int(cm_rf.max()), 2)
im = ax.imshow(cm_rf, cmap="Oranges", norm=LogNorm(vmin=1, vmax=vmax))
ax.set_xticks(range(len(classes)))
ax.set_yticks(range(len(classes)))
ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(classes, fontsize=8)
ax.set_xlabel("预测类别")
ax.set_ylabel("真实类别")
ax.set_title("类别加权随机森林混淆矩阵（seed=42，对数色标）")
for i in range(len(classes)):
    for j in range(len(classes)):
        val = int(cm_rf[i, j])
        if val > 0:
            ax.text(j, i, str(val), ha="center", va="center", fontsize=6,
                    color="white" if val > vmax * 0.12 else "black")
fig.colorbar(im, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(OUT / "fig5_confusion_weighted_rf.png", dpi=200)
plt.close(fig)

print(f"\n全部产物已保存至 {OUT}")
