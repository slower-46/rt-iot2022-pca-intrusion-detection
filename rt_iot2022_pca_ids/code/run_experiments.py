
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
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

# ---------------- 固定配置（保证可复现） ----------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "rt_iot2022.csv"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

SEEDS = [42, 2024, 2026]        # 三次重复实验的随机种子
PCA_DIMS = [10, 20, 40]         # 降维方案
SAMPLE_SIZE = 30000             # 分层抽样规模
TEST_SIZE = 0.3
K = 5                           # KNN 邻居数

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------- 1. 读取与清洗 ----------------
df = pd.read_csv(DATA_PATH)
n_raw = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"清洗：原始 {n_raw} 行 -> 去重后 {len(df)} 行（删除 {n_raw - len(df)} 行重复记录）")
print(f"缺失值总数：{int(df.isna().sum().sum())}")
df.to_csv(ROOT / "data" / "rt_iot2022_clean.csv", index=False)  # 清洗后全量数据

TARGET = "Attack_type"
y_all = df[TARGET]
X_all = df.drop(columns=[TARGET])

# 图1：类别分布
counts = y_all.value_counts()
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(range(len(counts)), counts.values, color="#4C78A8")
ax.set_xticks(range(len(counts)))
ax.set_xticklabels(counts.index, rotation=45, ha="right", fontsize=8)
ax.set_yscale("log")
ax.set_ylabel("样本数（对数刻度）")
ax.set_title("RT-IoT2022 去重后各类别样本分布（N=%d）" % len(df))
fig.tight_layout()
fig.savefig(OUT / "fig1_class_distribution.png", dpi=200)
plt.close(fig)

# ---------------- 2. 分层抽样 ----------------
if SAMPLE_SIZE < len(df):
    X_s, _, y_s, _ = train_test_split(
        X_all, y_all, train_size=SAMPLE_SIZE, stratify=y_all, random_state=42)
else:
    X_s, y_s = X_all, y_all
print(f"分层抽样：{len(y_s)} 条，最小类样本数 = {y_s.value_counts().min()}")
pd.concat([X_s, y_s], axis=1).to_csv(
    ROOT / "data" / "rt_iot2022_sample30k.csv", index=False)  # 实验实际使用的抽样数据

cat_cols = X_s.select_dtypes(include=["object"]).columns.tolist()
num_cols = X_s.select_dtypes(exclude=["object"]).columns.tolist()
print(f"特征：数值 {len(num_cols)} 个，类别 {len(cat_cols)} 个（{cat_cols}）")

# ---------------- 3. 重复实验 ----------------
records = []
cm_baseline = None
classes = None

for seed in SEEDS:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_s, y_s, test_size=TEST_SIZE, stratify=y_s, random_state=seed)

    # 预处理仅在训练集上拟合
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    Z_tr = pre.fit_transform(X_tr)
    Z_te = pre.transform(X_te)
    full_dim = Z_tr.shape[1]
    if seed == SEEDS[0]:
        print(f"编码后总维数：{full_dim}；训练集 {Z_tr.shape[0]}，测试集 {Z_te.shape[0]}")

    schemes = [("基准：全维KNN", None)] + [(f"PCA-{d}维+KNN", d) for d in PCA_DIMS]
    for name, dim in schemes:
        t0 = time.perf_counter()
        if dim is None:
            A_tr, A_te = Z_tr, Z_te
            pca = None
        else:
            pca = PCA(n_components=dim, random_state=seed)
            A_tr = pca.fit_transform(Z_tr)   # PCA 仅用训练集拟合
        knn = KNeighborsClassifier(n_neighbors=K, n_jobs=-1)
        knn.fit(A_tr, y_tr)
        train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        if pca is not None:
            A_te = pca.transform(Z_te)       # 降维耗时计入预测总耗时
        y_pred = knn.predict(A_te)
        pred_time = time.perf_counter() - t0

        acc = accuracy_score(y_te, y_pred)
        f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)
        records.append({
            "seed": seed, "方案": name, "维数": full_dim if dim is None else dim,
            "准确率": acc, "宏平均F1": f1,
            "训练耗时s": train_time, "预测耗时s(含降维)": pred_time,
        })
        print(f"  seed={seed} {name:<14} acc={acc:.4f} macroF1={f1:.4f} "
              f"train={train_time:.2f}s pred={pred_time:.2f}s")

        if seed == SEEDS[0] and dim is None:
            cm_baseline = confusion_matrix(y_te, y_pred, labels=sorted(y_s.unique()))
            classes = sorted(y_s.unique())

res = pd.DataFrame(records)
res.to_csv(OUT / "experiment_runs_raw.csv", index=False, encoding="utf-8-sig")

# ---------------- 4. 汇总表（均值±标准差） ----------------
summary = res.groupby("方案", sort=False).agg(
    维数=("维数", "first"),
    准确率均值=("准确率", "mean"), 准确率标准差=("准确率", "std"),
    宏平均F1均值=("宏平均F1", "mean"), 宏平均F1标准差=("宏平均F1", "std"),
    训练耗时均值s=("训练耗时s", "mean"), 预测耗时均值s=("预测耗时s(含降维)", "mean"),
    预测耗时标准差s=("预测耗时s(含降维)", "std"),
).reset_index()
summary.to_csv(OUT / "experiment_summary.csv", index=False, encoding="utf-8-sig")
print("\n===== 汇总（3 个种子均值±标准差） =====")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# 图2：维数—宏平均F1—预测耗时 关系图
order = ["基准：全维KNN"] + [f"PCA-{d}维+KNN" for d in PCA_DIMS]
summary["方案"] = pd.Categorical(summary["方案"], categories=order, ordered=True)
summary = summary.sort_values("维数")
fig, ax1 = plt.subplots(figsize=(7, 4.5))
ax2 = ax1.twinx()
x = summary["维数"].astype(int)
labels = [f"{d}" for d in x]
ax1.errorbar(range(len(x)), summary["宏平均F1均值"], yerr=summary["宏平均F1标准差"],
             marker="o", color="#4C78A8", capsize=4, label="宏平均 F1")
ax2.errorbar(range(len(x)), summary["预测耗时均值s"], yerr=summary["预测耗时标准差s"],
             marker="s", color="#E45756", capsize=4, label="预测耗时（含降维）")
ax1.set_xticks(range(len(x)))
ax1.set_xticklabels([f"{d}维" + ("\n（基准全维）" if i == len(x) - 1 else "")
                     for i, d in enumerate(x)])
ax1.set_xlabel("特征维数")
ax1.set_ylabel("宏平均 F1", color="#4C78A8")
ax2.set_ylabel("预测耗时 / s", color="#E45756")
ax1.set_title("PCA 降维对 KNN 检测精度与预测耗时的影响（3 次重复均值）")
fig.tight_layout()
fig.savefig(OUT / "fig2_pca_tradeoff.png", dpi=200)
plt.close(fig)

# 图3：基准模型混淆矩阵（用于误差分析）
# 类别极度不平衡（最大类约6875条 vs 最小类2条），采用对数色标并在格内标注样本数，
# 使少数类的混淆情况也清晰可见；色深仍表示样本数。
from matplotlib.colors import LogNorm
fig, ax = plt.subplots(figsize=(9, 7.5))
vmax = max(int(cm_baseline.max()), 2)
im = ax.imshow(cm_baseline, cmap="Blues", norm=LogNorm(vmin=1, vmax=vmax))
ax.set_xticks(range(len(classes)))
ax.set_yticks(range(len(classes)))
ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(classes, fontsize=8)
ax.set_xlabel("预测类别")
ax.set_ylabel("真实类别")
ax.set_title("基准全维 KNN 混淆矩阵（seed=42，对数色标）")
for i in range(len(classes)):
    for j in range(len(classes)):
        val = int(cm_baseline[i, j])
        if val > 0:
            ax.text(j, i, str(val), ha="center", va="center", fontsize=6,
                    color="white" if val > vmax * 0.12 else "black")
fig.colorbar(im, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(OUT / "fig3_confusion_baseline.png", dpi=200)
plt.close(fig)

print(f"\n全部产物已保存至 {OUT}")
