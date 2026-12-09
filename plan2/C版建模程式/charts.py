"""分析圖表：資料探索、迴歸預測、殘差常態性、分類、115/11 預測"""
import os, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from scipy import stats
from sklearn.metrics import roc_curve, auc
from common import *

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f and "Regular" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False,
                     "figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 9})
OUT = "charts"; os.makedirs(OUT, exist_ok=True)
MT = pickle.load(open("out_metrics.pkl", "rb"))
ml = pickle.load(open("out_ml.pkl", "rb"))
cl = pickle.load(open("out_cls.pkl", "rb"))
import collect as C
P = build_panel()
M = MT["M"]
COL = {"實際": "#222222", "V1 Ridge+RF平均": "#1f77b4", "V2 XGBoost": "#d62728", "V2 線性迴歸": "#2ca02c", "V2 隨機森林": "#9467bd",
       "SARIMAX": "#ff7f0e", "Prophet": "#8c564b", "基準(上月×季節步長)": "#7f7f7f"}
ORDER = ["基準(上月×季節步長)", "V1 Ridge+RF平均", "V2 線性迴歸", "V2 隨機森林", "V2 XGBoost", "SARIMAX", "Prophet"]
GCOL = {"A": "#c0392b", "B": "#e67e22", "C": "#2e86c1", "D": "#7f8c8d"}
def dt(t): return pd.to_datetime([f"{x // 12}-{x % 12 + 1:02d}-01" for x in np.atleast_1d(t)])
def covid_band(ax):
    ax.axvspan(dt(COVID[0])[0], dt(COVID[1])[0], color="#eeeeee", zorder=0)
def th_lines(ax, horiz=True, lw=0.8):
    for v, g in zip(GRADE_TH, ["D/C 5萬", "C/B 10萬", "B/A 20萬"]):
        (ax.axhline if horiz else ax.axvline)(v, color="#999", ls="--", lw=lw, zorder=1)
def save(fig, name):
    top = 1 - 0.45 / fig.get_size_inches()[1] if fig._suptitle else 1
    fig.tight_layout(rect=(0, 0, 1, top)); fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
NOTES = {}

# ===================== A 資料探索 =====================
D = P[P.set.isin(["train", "test", "valid", "drop"]) & P.y.notna()]
fig, axs = plt.subplots(2, 5, figsize=(17, 6.5), sharex=True)
for ax, c in zip(axs.flat, CITIES):
    g = D[D.city == c]
    covid_band(ax)
    ax.plot(dt(g.t), g.y / 1e4, color="#1f77b4", lw=1.1)
    ax.set_title(c); ax.set_ylabel("萬人次")
    ax.xaxis.set_major_locator(mdates.YearLocator(3)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for v in GRADE_TH: ax.axhline(v / 1e4, color="#999", ls="--", lw=0.7)
fig.suptitle("A1 各機場月出境旅客量（100/01–115/10）｜灰底＝疫情捨棄期，虛線＝5萬／10萬／20萬分級門檻", fontweight="bold")
save(fig, "A1_各機場旅客量折線圖")

ND = P[P.set.isin(["train", "test", "valid"])]
fig, ax = plt.subplots(figsize=(12, 5))
order = ND.groupby("city").y.median().sort_values(ascending=False).index
ax.boxplot([ND[ND.city == c].y / 1e4 for c in order], tick_labels=order, patch_artist=True,
           boxprops=dict(facecolor="#d6e6f5"), medianprops=dict(color="#c0392b"), flierprops=dict(markersize=3))
for v in GRADE_TH: ax.axhline(v / 1e4, color="#999", ls="--", lw=0.8)
ax.set_ylabel("萬人次"); ax.set_title("A2 各機場月旅客量盒鬚圖（排除疫情期，152 個月）")
save(fig, "A2_各機場旅客量盒鬚圖")

fig, axs = plt.subplots(2, 5, figsize=(17, 6.5))
for ax, c in zip(axs.flat, CITIES):
    y = ND[ND.city == c].y / 1e4
    ax.hist(y, bins=18, density=True, color="#9ecae1", edgecolor="white")
    xs = np.linspace(y.min(), y.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, y.mean(), y.std()), color="#c0392b", lw=1.5)
    p = stats.shapiro(y).pvalue
    ax.set_title(f"{c}\nShapiro p={p:.3f}"); ax.set_xlabel("萬人次")
fig.suptitle("A3 各機場旅客量直方圖與常態曲線（紅線＝同平均、同標準差的常態分配）", fontweight="bold")
save(fig, "A3_各機場旅客量直方圖_常態")

fig, axs = plt.subplots(2, 5, figsize=(17, 6.5))
for ax, c in zip(axs.flat, CITIES):
    r = ND[ND.city == c].tgt.dropna()
    ax.hist(r * 100, bins=20, density=True, color="#a1d99b", edgecolor="white")
    xs = np.linspace(r.min() * 100, r.max() * 100, 200)
    ax.plot(xs, stats.norm.pdf(xs, r.mean() * 100, r.std() * 100), color="#c0392b", lw=1.5)
    ax.set_title(f"{c}\nShapiro p={stats.shapiro(r).pvalue:.3f}"); ax.set_xlabel("月變化率 %")
fig.suptitle("A4 各機場「月變化率」直方圖與常態曲線（模型實際預測的目標）", fontweight="bold")
save(fig, "A4_各機場月變化率直方圖_常態")

fig, ax = plt.subplots(figsize=(12, 5))
ND2 = ND.copy(); ND2["m"] = ND2.t % 12 + 1
data = [ND2[ND2.m == m].tgt.dropna() * 100 for m in range(1, 13)]
ax.boxplot(data, tick_labels=[f"{m}月" for m in range(1, 13)], patch_artist=True, boxprops=dict(facecolor="#fde0c5"),
           medianprops=dict(color="#c0392b"), flierprops=dict(markersize=3))
ax.axhline(0, color="#666", lw=0.8); ax.set_ylabel("相對上月變化 %")
ax.set_title("A5 各月份旅客量月變化率盒鬚圖（10 機場合併）｜季節性來源")
save(fig, "A5_月份季節盒鬚圖")

S = ml["stl"]["valid"] * 100
fig, axs = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [1.3, 1]})
for c in CITIES:
    axs[0].plot(range(1, 13), S[c], marker="o", ms=3, lw=1.2, label=c)
axs[0].axhline(0, color="#666", lw=0.8); axs[0].set_xticks(range(1, 13)); axs[0].set_xlabel("月份"); axs[0].set_ylabel("季節指數（約 %）")
axs[0].legend(ncol=2, fontsize=8); axs[0].set_title("STL 季節指數折線")
im = axs[1].imshow(S.T.values, cmap="RdBu_r", vmin=-20, vmax=20, aspect="auto")
axs[1].set_xticks(range(12)); axs[1].set_xticklabels(range(1, 13)); axs[1].set_yticks(range(10)); axs[1].set_yticklabels(S.columns)
for i in range(10):
    for j in range(12):
        axs[1].text(j, i, f"{S.T.values[i, j]:.0f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=axs[1], shrink=0.8); axs[1].set_title("STL 季節指數熱圖（紅＝旺季，藍＝淡季）")
fig.suptitle("A6 各機場季節分析（STL，100/01–109/01 估計）", fontweight="bold")
save(fig, "A6_STL季節指數")

DESC = MT["DESC"].set_index("機場").reindex(CITIES)
fig, ax = plt.subplots(figsize=(12, 4.5))
x = np.arange(10); w = 0.38
ax.bar(x - w / 2, DESC["疫情前平均(100–108)"] / 1e4, w, label="疫情前 100–108 平均", color="#9ecae1")
ax.bar(x + w / 2, DESC["疫情後平均(112/04–115/10)"] / 1e4, w, label="疫情後 112/04–115/10 平均", color="#3182bd")
for i, r in enumerate(DESC["疫情後/疫情前"]):
    ax.text(i + w / 2, DESC["疫情後平均(112/04–115/10)"].iloc[i] / 1e4 + 0.5, f"{r:.0%}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(CITIES); ax.set_ylabel("萬人次"); ax.legend()
ax.set_title("A7 疫情前後各機場平均月旅客量（標示＝疫情後／疫情前）")
save(fig, "A7_疫情前後比較")

# ===================== B 迴歸預測 =====================
V = M[M.protocol == "valid"]
fig, axs = plt.subplots(5, 2, figsize=(16, 17), sharex=True)
for ax, c in zip(axs.flat, CITIES):
    g = V[V.city == c]
    a = g.drop_duplicates("t").sort_values("t")
    ax.plot(dt(a.t), a.y / 1e4, color="k", lw=2, label="實際")
    for s in ["V1 Ridge+RF平均", "V2 XGBoost", "SARIMAX", "Prophet"]:
        h = g[g.短名 == s].sort_values("t")
        ax.plot(dt(h.t), h.pred / 1e4, color=COL[s], lw=1.1, label=s, alpha=0.9)
    for v in GRADE_TH:
        if a.y.min() * 0.8 < v < a.y.max() * 1.2: ax.axhline(v / 1e4, color="#999", ls="--", lw=0.7)
    ax.set_title(c); ax.set_ylabel("萬人次")
axs[0, 0].legend(ncol=5, fontsize=8, loc="upper left")
fig.suptitle("B1 驗證集 實際 vs 預測 折線圖（112/04–115/10，逐月一步預測）", fontweight="bold")
save(fig, "B1_驗證集實際vs預測折線圖")

fig, axs = plt.subplots(2, 4, figsize=(17, 8.5))
for ax, s in zip(axs.flat, ORDER):
    g = V[V.短名 == s]
    for c in CITIES:
        h = g[g.city == c]; ax.scatter(h.y / 1e4, h.pred / 1e4, s=9, alpha=0.7)
    lim = [0, g[["y", "pred"]].max().max() / 1e4 * 1.05]
    ax.plot(lim, lim, color="k", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    r = MT["REG"];
    ax.set_title(f"{s}\nMAPE {np.mean(abs(g.y - g.pred) / g.y) * 100:.2f}%"); ax.set_xlabel("實際（萬）"); ax.set_ylabel("預測（萬）")
axs.flat[-1].axis("off")
axs.flat[-1].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=f"C{i}", label=c) for i, c in enumerate(CITIES)], loc="center", title="機場", fontsize=9)
fig.suptitle("B2 驗證集 實際 vs 預測 散佈圖（越貼近對角線越準）", fontweight="bold")
save(fig, "B2_實際vs預測散佈圖")

R = MT["REG"]
fig, axs = plt.subplots(1, 2, figsize=(16, 5.5))
mods = [("版本1", "Ridge"), ("版本1", "ElasticNet"), ("版本1", "RandomForest"), ("版本1", "HistGB"), ("版本1", "Ridge+RF平均"),
        ("版本2", "LinearRegression"), ("版本2", "XGBoost"), ("共用", "SARIMA／SARIMAX"), ("版本2", "Prophet")]
tasks = ["任務一 基本", "任務一 假日篩選", "任務二 假日＋季節篩選"]
for ax, sset in zip(axs, ["測試集", "驗證集"]):
    x = np.arange(len(mods)); w = 0.27
    for k, t in enumerate(tasks):
        vals = [R[(R.版本 == v) & (R.模型 == n) & (R.任務 == t) & (R.集合 == sset)]["MAPE(%)"].squeeze() if len(R[(R.版本 == v) & (R.模型 == n) & (R.任務 == t) & (R.集合 == sset)]) else np.nan for v, n in mods]
        ax.bar(x + (k - 1) * w, vals, w, label=t, color=["#c6dbef", "#6baed6", "#08519c"][k])
    b = R[(R.模型 == "基準 上月×季節步長") & (R.集合 == sset)]["MAPE(%)"].squeeze()
    ax.axhline(b, color="#c0392b", ls="--", lw=1); ax.text(len(mods) - 0.5, b + 0.15, f"基準 上月×季節步長 {b:.2f}%", color="#c0392b", ha="right", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{v[:3]}\n{n}" for v, n in mods], fontsize=8); ax.set_ylabel("MAPE %"); ax.set_title(sset)
    ax.legend(fontsize=8)
fig.suptitle("B3 各模型 MAPE：任務一基本 → 任務一假日篩選 → 任務二加季節（Prophet 驗證集為每月重訓）", fontweight="bold")
save(fig, "B3_MAPE模型任務比較")

fig, ax = plt.subplots(figsize=(13, 5))
k = [V[V.短名 == s].pipe(lambda g: abs(g.y - g.pred) / g.y * 100) for s in ORDER]
bp = ax.boxplot(k, tick_labels=ORDER, patch_artist=True, showmeans=True, medianprops=dict(color="k"),
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="k", markersize=5), flierprops=dict(markersize=3))
for patch, s in zip(bp["boxes"], ORDER): patch.set_facecolor(COL[s]); patch.set_alpha(0.55)
ax.set_ylabel("絕對百分比誤差 APE %"); ax.set_title("B4 驗證集各模型誤差盒鬚圖（菱形＝平均＝MAPE，線＝中位數）")
save(fig, "B4_模型誤差盒鬚圖")

CT = MT["CITY"]; CT = CT[CT.集合 == "驗證集"].pivot(index="機場", columns="模型", values="MAPE(%)").reindex(CITIES)[ORDER]
fig, ax = plt.subplots(figsize=(12, 6))
im = ax.imshow(CT.values, cmap="RdYlGn_r", aspect="auto", vmin=3, vmax=14)
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(ORDER, rotation=20, ha="right"); ax.set_yticks(range(10)); ax.set_yticklabels(CT.index)
for i in range(10):
    for j in range(len(ORDER)):
        ax.text(j, i, f"{CT.values[i, j]:.1f}", ha="center", va="center", fontsize=9)
fig.colorbar(im, ax=ax, label="MAPE %"); ax.set_title("B5 各機場 × 模型 驗證集 MAPE 熱圖（綠＝準，紅＝差）")
save(fig, "B5_各機場MAPE熱圖")

fig, ax = plt.subplots(figsize=(13, 5))
g = V[V.短名 == "V1 Ridge+RF平均"]
order = g.groupby("city").apply(lambda h: np.mean(abs(h.y - h.pred) / h.y)).sort_values().index
ax.boxplot([g[g.city == c].pipe(lambda h: (h.pred - h.y) / h.y * 100) for c in order], tick_labels=order, patch_artist=True,
           boxprops=dict(facecolor="#c6dbef"), medianprops=dict(color="#c0392b"), showmeans=True,
           meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="k", markersize=4))
ax.axhline(0, color="#666", lw=0.8); ax.set_ylabel("百分比誤差 %（正＝高估）")
ax.set_title("B6 各機場預測誤差盒鬚圖（V1 Ridge+RF 平均，驗證集）｜依 MAPE 由小到大排序")
save(fig, "B6_各機場誤差盒鬚圖")

NM = MT["NORM"]
fig, axs = plt.subplots(2, 4, figsize=(17, 8))
for ax, s in zip(axs.flat, ORDER):
    r = (np.log(V[V.短名 == s].y) - np.log(V[V.短名 == s].pred)) * 100
    ax.hist(r, bins=30, density=True, color=COL[s], alpha=0.6, edgecolor="white")
    xs = np.linspace(r.min(), r.max(), 200); ax.plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), color="k", lw=1.3)
    n = NM[(NM.模型 == s) & (NM.集合 == "驗證集") & (NM.機場 == "全部")].iloc[0]
    ax.set_title(f"{s}\n偏態 {n['偏態']:.2f}｜超額峰態 {n['超額峰態']:.2f}｜SW p={n['Shapiro-Wilk p值']:.3f}", fontsize=9)
    ax.set_xlabel("log 殘差 ×100（≈ % 誤差）")
axs.flat[-1].axis("off")
fig.suptitle("B7 驗證集殘差直方圖與常態曲線（黑線＝常態分配）", fontweight="bold")
save(fig, "B7_殘差直方圖_常態")

fig, axs = plt.subplots(2, 4, figsize=(17, 8))
for ax, s in zip(axs.flat, ORDER):
    r = np.log(V[V.短名 == s].y) - np.log(V[V.短名 == s].pred)
    (osm, osr), (sl, ic, rr) = stats.probplot(r, dist="norm")
    ax.scatter(osm, osr, s=8, color=COL[s], alpha=0.7); ax.plot(osm, sl * osm + ic, color="k", lw=1)
    ax.set_title(f"{s}  (r={rr:.3f})"); ax.set_xlabel("理論常態分位數"); ax.set_ylabel("樣本殘差分位數")
axs.flat[-1].axis("off")
fig.suptitle("B8 殘差常態 Q-Q 圖（點越貼近直線越接近常態；兩端翹起＝厚尾，有極端誤差）", fontweight="bold")
save(fig, "B8_殘差QQ圖")

fig, ax = plt.subplots(figsize=(14, 5))
for s in ORDER:
    g = V[V.短名 == s].groupby("t").apply(lambda h: np.mean(abs(h.y - h.pred) / h.y) * 100)
    ax.plot(dt(g.index), g.values, color=COL[s], lw=1.8 if s.startswith("V1") else 1.1, label=s, marker="o" if s.startswith("V1") else None, ms=3)
ax.axvline(dt(VALID_B[0])[0], color="#666", ls=":", lw=1); ax.text(dt(VALID_B[0])[0], ax.get_ylim()[1] * 0.92, " 驗證後段 113/04 起", fontsize=8)
ax.set_ylabel("當月 10 機場平均 APE %"); ax.legend(ncol=4, fontsize=8)
ax.set_title("B9 驗證期各月誤差折線圖（看模型在疫情後多久恢復準確）")
save(fig, "B9_驗證期逐月誤差折線圖")

fig, axs = plt.subplots(1, 3, figsize=(18, 6))
for ax, (key, lab) in zip(axs[:2], [(("V2", "XGBoost", "任務二 假日＋季節篩選"), "V2 XGBoost"), (("V2", "RandomForest", "任務二 假日＋季節篩選"), "V2 隨機森林")]):
    s = ml["importance"][key].sort_values().tail(15)
    ax.barh(s.index, s.values, color=COL[lab]); ax.set_title(f"{lab} 特徵重要度（前 15）")
c = ml["coef"][("V2", "LinearRegression", "任務二 假日＋季節篩選")]
c = c[~c.index.str.startswith("c_")].sort_values()
axs[2].barh(c.index, c.values, color=["#c0392b" if v < 0 else "#2ca02c" for v in c.values]); axs[2].axvline(0, color="k", lw=0.8)
axs[2].set_title("V2 線性迴歸係數（不含機場虛擬變數）")
fig.suptitle("B10 特徵重要度與係數（任務二最終模型）", fontweight="bold")
save(fig, "B10_特徵重要度與係數")

fig, ax = plt.subplots(figsize=(13, 5))
sub = R[(R.任務.isin(["任務二 假日＋季節篩選", "—"])) & (R.集合 == "驗證集")]
sub = sub[~((sub.版本 == "版本1") & (sub.模型 == "RandomForest"))]
sub = sub[sub.模型 != "基準 Naive上月"]
names = sub.版本.str.replace("共用", "") + " " + sub.模型
x = np.arange(len(sub)); w = 0.27
for k, (col, cc) in enumerate([("R²(人數)", "#c6dbef"), ("R²(各機場平均)", "#6baed6"), ("R²(月變化率)", "#08519c")]):
    ax.bar(x + (k - 1) * w, sub[col].clip(lower=-0.5), w, label=col, color=cc)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8); ax.axhline(0, color="k", lw=0.8)
ax.set_ylim(-0.5, 1.05); ax.legend(); ax.set_title("B11 驗證集三種 R² 比較（負值截在 −0.5；去年同月基準的變化率 R² 實際為 −100）")
save(fig, "B11_R平方比較")

fig, axs = plt.subplots(1, 2, figsize=(16, 5.5))
for ax, key, lab in [(axs[0], ("V2", "LinearRegression"), "V2 線性迴歸"), (axs[1], ("V2", "XGBoost"), "V2 XGBoost")]:
    a = ml["selection"][key]["ablation"].iloc[1:].set_index("特徵組")["相對基本"]
    ax.barh(a.index, a.values, color=["#2ca02c" if v < 0 else "#c0392b" for v in a.values]); ax.axvline(0, color="k", lw=0.8)
    ax.invert_yaxis(); ax.set_xlabel("測試集 MAPE 變化（百分點，負＝改善）"); ax.set_title(lab)
fig.suptitle("B12 單組特徵消融：在基本特徵上只加入一組時，測試集 MAPE 的變化", fontweight="bold")
save(fig, "B12_特徵消融")

# ===================== C 分類 =====================
pairs = [("valid", "迴歸再分級(V1 Ridge+RF平均)"), ("valid", "XGBoost分類"), ("valid", "有序邏輯斯(Frank-Hall)"), ("valid", "基準：上月等級")]
fig, axs = plt.subplots(1, 4, figsize=(19, 4.8))
for ax, k in zip(axs, pairs):
    cm = cl["cm"][k]; n = cm.sum(1, keepdims=True)
    ax.imshow(cm / np.maximum(n, 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{cm[i, j] / max(n[i, 0], 1):.0%}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] / max(n[i, 0], 1) > 0.5 else "k")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"預測{g}" for g in "ABCD"]); ax.set_yticks(range(4)); ax.set_yticklabels([f"實際{g}" for g in "ABCD"])
    acc = np.trace(cm) / cm.sum(); ax.set_title(f"{k[1]}\n準確率 {acc:.3f}", fontsize=9)
fig.suptitle("C1 驗證集混淆矩陣（數字＝筆數與該實際等級中的比例；對角線＝判對）", fontweight="bold")
save(fig, "C1_混淆矩陣")

CR = MT["CR"]; cv = CR[CR.集合 == "驗證集"].set_index("模型")
mo = ["基準：上月等級", "基準：機場眾數", "多元邏輯斯迴歸", "隨機森林分類", "XGBoost分類", "有序邏輯斯(Frank-Hall)", "迴歸再分級(V2 XGBoost)", "迴歸再分級(V1 Ridge+RF平均)"]
fig, ax = plt.subplots(figsize=(15, 5.2))
mets = ["準確率", "平衡準確率", "Macro F1", "加權Kappa(二次)", "MCC"]
x = np.arange(len(mo)); w = 0.16
for k, m in enumerate(mets):
    ax.bar(x + (k - 2) * w, cv.loc[mo, m], w, label=m, color=plt.cm.viridis(k / 5))
ax.set_xticks(x); ax.set_xticklabels([m.replace("(", "\n(") for m in mo], fontsize=8); ax.set_ylim(0, 1); ax.legend(ncol=5, fontsize=8, loc="lower right")
ax.set_title("C2 驗證集分類指標比較")
save(fig, "C2_分類指標比較")

PC = MT["PERCLASS"]; pv = PC[(PC.集合 == "驗證集")]
fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for ax, name in zip(axs, ["迴歸再分級(V1 Ridge+RF平均)", "XGBoost分類", "基準：上月等級"]):
    d = pv[pv.模型 == name].set_index("等級")
    x = np.arange(4); w = 0.27
    for k, m in enumerate(["Precision", "Recall", "F1"]):
        ax.bar(x + (k - 1) * w, d[m], w, label=m, color=["#9ecae1", "#3182bd", "#08519c"][k])
    ax.set_xticks(x); ax.set_xticklabels([f"{g}\n(n={d.loc[g, '實際筆數']})" for g in "ABCD"]); ax.set_title(name, fontsize=9); ax.set_ylim(0, 1.05)
axs[0].legend(fontsize=8)
fig.suptitle("C3 各等級 Precision／Recall／F1（驗證集）", fontweight="bold")
save(fig, "C3_各等級PRF")

fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for ax, name in zip(axs, ["XGBoost分類", "有序邏輯斯(Frank-Hall)"]):
    pr = cl["probs"][("valid", name)]
    d = cl["preds"][(cl["preds"].protocol == "valid") & (cl["preds"].model == name)]
    y = d.actual.values.astype(int)
    for k, g in zip([3, 2, 1, 0], "ABCD"):
        fpr, tpr, _ = roc_curve((y == k).astype(int), pr[g].values)
        ax.plot(fpr, tpr, color=GCOL[g], label=f"{g} 級 AUC={auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], color="#999", ls="--"); ax.set_xlabel("偽陽性率"); ax.set_ylabel("真陽性率"); ax.legend(); ax.set_title(name)
fig.suptitle("C4 ROC 曲線（一對其餘，驗證集）", fontweight="bold")
save(fig, "C4_ROC曲線")

dist = cl["dist"].reindex(["train", "test", "valid"])
fig, ax = plt.subplots(figsize=(9, 4.5))
pct = dist.div(dist.sum(1), axis=0) * 100; left = np.zeros(3)
for g in "ABCD":
    ax.barh(["訓練 100–106", "測試 107–109/01", "驗證 112/04–115/10"], pct[g], left=left, color=GCOL[g], label=g)
    for i, v in enumerate(pct[g]):
        if v > 4: ax.text(left[i] + v / 2, i, f"{g}\n{v:.0f}%", ha="center", va="center", color="white", fontsize=8)
    left += pct[g].values
ax.invert_yaxis(); ax.set_xlabel("%"); ax.set_title("C5 各期間等級分布（等級組成明顯移動）")
save(fig, "C5_等級分布")

fig, axs = plt.subplots(1, 3, figsize=(18, 4.8))
for ax, c in zip(axs, ["香港", "首爾仁川", "曼谷蘇凡納布"]):
    g = V[(V.city == c) & (V.短名 == "V1 Ridge+RF平均")].sort_values("t")
    ax.plot(dt(g.t), g.y / 1e4, color="k", lw=2, label="實際")
    ax.plot(dt(g.t), g.pred / 1e4, color=COL["V1 Ridge+RF平均"], lw=1.3, label="V1 預測")
    for v in GRADE_TH:
        if g.y.min() * 0.7 < v < g.y.max() * 1.3: ax.axhline(v / 1e4, color="#c0392b", ls="--", lw=1)
    wrong = g[[grade(a) != grade(b) for a, b in zip(g.y, g.pred)]]
    ax.scatter(dt(wrong.t), wrong.pred / 1e4, color="#c0392b", zorder=5, s=25, label="分級判錯")
    ax.set_title(f"{c}（判錯 {len(wrong)} / {len(g)} 個月）"); ax.set_ylabel("萬人次"); ax.legend(fontsize=8)
fig.suptitle("C6 邊界機場：預測人數 vs 分級門檻（紅虛線）｜等級錯誤集中在門檻附近", fontweight="bold")
save(fig, "C6_邊界機場門檻")

CC = MT["CCITY"]; cc = CC[CC.集合 == "驗證集"].pivot(index="機場", columns="模型", values="準確率").reindex(CITIES)
fig, ax = plt.subplots(figsize=(13, 4.8))
x = np.arange(10); w = 0.27
for k, (m, col) in enumerate([("基準：上月等級", "#bdbdbd"), ("XGBoost分類", "#d62728"), ("迴歸再分級(V1 Ridge+RF平均)", "#1f77b4")]):
    ax.bar(x + (k - 1) * w, cc[m], w, label=m, color=col)
ax.set_xticks(x); ax.set_xticklabels(CITIES); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="lower left"); ax.set_ylabel("準確率")
ax.set_title("C7 各機場分類準確率（驗證集 43 個月）")
save(fig, "C7_各機場分類準確率")

# ===================== D 115/11 =====================
FC = C.fcst_table()
fig, ax = plt.subplots(figsize=(13, 5))
x = np.arange(10); w = 0.27
ax.bar(x - w, FC["114/11實際(去年同月)"] / 1e4, w, label="114/11 實際", color="#d9d9d9")
ax.bar(x, FC["115/10實際"] / 1e4, w, label="115/10 實際", color="#9ecae1")
ax.bar(x + w, FC["建議預測值(V1 Ridge+RF平均)"] / 1e4, w, label="115/11 預測（V1）", color="#08519c")
lo = FC[["V1 Ridge+RF平均", "V2 XGBoost", "SARIMAX", "V2 線性迴歸", "V2 隨機森林"]].min(1) / 1e4
hi = FC[["V1 Ridge+RF平均", "V2 XGBoost", "SARIMAX", "V2 線性迴歸", "V2 隨機森林"]].max(1) / 1e4
ax.errorbar(x + w, FC["建議預測值(V1 Ridge+RF平均)"] / 1e4, yerr=[FC["建議預測值(V1 Ridge+RF平均)"] / 1e4 - lo, hi - FC["建議預測值(V1 Ridge+RF平均)"] / 1e4],
            fmt="none", ecolor="k", capsize=3, lw=1)
for i, g in enumerate(FC["建議等級(迴歸再分級)"]):
    ax.text(i + w, FC["建議預測值(V1 Ridge+RF平均)"].iloc[i] / 1e4 + 1.2, g, ha="center", fontweight="bold", color=GCOL[g])
for v in GRADE_TH: ax.axhline(v / 1e4, color="#c0392b", ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(FC.index); ax.set_ylabel("萬人次"); ax.legend()
ax.set_title("D1 115 年 11 月預測（黑線＝5 個主要模型預測範圍，字母＝預測等級，紅虛線＝門檻）")
save(fig, "D1_115年11月預測")
print("done", len(os.listdir(OUT)))
