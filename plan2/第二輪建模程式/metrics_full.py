"""完整評分：迴歸（R²、MSE、RMSE、MAE、MAPE、MedAPE、偏誤、方向正確率、MASE）、殘差常態性、
分類（準確率、平衡準確率、Precision／Recall／F1、Kappa、MCC、AUC、Log loss），含各機場"""
import pickle
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import (r2_score, accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             cohen_kappa_score, matthews_corrcoef, roc_auc_score, log_loss, f1_score)
from common import *

ml = pickle.load(open("out_ml.pkl", "rb"))
ts = pickle.load(open("out_ts.pkl", "rb"))
cl = pickle.load(open("out_cls.pkl", "rb"))
P = build_panel()
PREV = P.set_index(["city", "t"])["l1"]

# ---------- 統一預測表 ----------
def unify():
    rows = []
    pr = ml["preds"]
    lab = {"上月×去年同期季節步長": ("共用", "基準 上月×季節步長", "—"), "Naive 上月": ("共用", "基準 Naive上月", "—"),
           "Seasonal Naive 去年同月": ("共用", "基準 去年同月", "—")}
    for m, g in pr[pr.protocol.isin(["test", "valid"])].groupby("model"):
        if m in lab:
            v, n, t = lab[m]
        else:
            v, n, t = m.split("|")
            v = "版本1" if v == "V1" else "版本2"
        rows.append(g.assign(版本=v, 模型=n, 任務=t))
    tm = {"無外生變數": "任務一 基本", "任務一 假日篩選": "任務一 假日篩選", "任務二 假日＋季節篩選": "任務二 假日＋季節篩選"}
    s = ts["sarima"]; s = s[s.protocol.isin(["test", "valid"])]
    rows.append(s.assign(版本="共用", 模型="SARIMA／SARIMAX", 任務=s.task.map(tm)))
    p = ts["prophet"]; p = p[p.protocol.isin(["test", "valid_refit"])].copy(); p["protocol"] = p.protocol.replace({"valid_refit": "valid"})
    rows.append(p.assign(版本="版本2", 模型="Prophet", 任務=p.task.map(tm)))
    U = pd.concat(rows)[["版本", "模型", "任務", "protocol", "city", "t", "y", "pred"]]
    U["l1"] = PREV.reindex(list(zip(U.city, U.t))).values
    return U.reset_index(drop=True)

U = unify()

def reg_metrics(d):
    y, p, l1 = d.y.values, d.pred.values, d.l1.values
    ly, lp = np.log(y), np.log(p)
    chg_a, chg_p = ly - l1, lp - l1
    naive_mae = np.mean(np.abs(y - np.exp(l1)))
    ape = np.abs(y - p) / y
    r = {"樣本數": len(d), "R²(人數)": r2_score(y, p),
         "R²(各機場平均)": np.nanmean([r2_score(g.y, g.pred) if len(g) > 2 else np.nan for _, g in d.groupby("city")]),
         "R²(月變化率)": r2_score(chg_a, chg_p),
         "MSE": np.mean((y - p) ** 2), "RMSE": np.sqrt(np.mean((y - p) ** 2)), "MAE": np.mean(np.abs(y - p)),
         "MAPE(%)": ape.mean() * 100, "MedAPE(%)": np.median(ape) * 100, "偏誤MPE(%)": np.mean((p - y) / y) * 100,
         "方向正確率": np.mean(np.sign(chg_a) == np.sign(chg_p)), "MASE(相對上月Naive)": np.mean(np.abs(y - p)) / naive_mae,
         "誤差>10%比例": np.mean(ape > 0.10)}
    return r

def normality(res):
    res = np.asarray(res)
    sw = stats.shapiro(res) if 3 <= len(res) <= 5000 else (np.nan, np.nan)
    jb = stats.jarque_bera(res)
    return {"殘差平均": res.mean(), "殘差標準差": res.std(ddof=1), "偏態": stats.skew(res), "超額峰態": stats.kurtosis(res),
            "Shapiro-Wilk p值": sw[1], "Jarque-Bera p值": jb.pvalue,
            "常態判定(5%)": "接近常態" if sw[1] >= 0.05 else "非常態"}

MAIN = [("共用", "基準 上月×季節步長", "—"), ("版本1", "Ridge+RF平均", "任務二 假日＋季節篩選"),
        ("版本2", "LinearRegression", "任務二 假日＋季節篩選"), ("版本2", "RandomForest", "任務二 假日＋季節篩選"),
        ("版本2", "XGBoost", "任務二 假日＋季節篩選"), ("共用", "SARIMA／SARIMAX", "任務二 假日＋季節篩選"),
        ("版本2", "Prophet", "任務二 假日＋季節篩選")]
SHORT = {"基準 上月×季節步長": "基準(上月×季節步長)", "Ridge+RF平均": "V1 Ridge+RF平均", "LinearRegression": "V2 線性迴歸",
         "RandomForest": "V2 隨機森林", "XGBoost": "V2 XGBoost", "SARIMA／SARIMAX": "SARIMAX", "Prophet": "Prophet"}

def main_df():
    out = []
    for v, n, t in MAIN:
        d = U[(U.版本 == v) & (U.模型 == n) & (U.任務 == t)].copy()
        if n == "RandomForest":
            d = d.drop_duplicates(["protocol", "city", "t"])
        out.append(d.assign(短名=SHORT[n]))
    return pd.concat(out)

if __name__ == "__main__":
    # 1. 全模型評分
    rows = []
    for (v, n, t, prot), d in U.groupby(["版本", "模型", "任務", "protocol"]):
        if v == "版本1" and n in ("RandomForest",):
            pass
        rows.append({"版本": v, "模型": n, "任務": t, "集合": {"test": "測試集", "valid": "驗證集"}[prot], **reg_metrics(d)})
    REG = pd.DataFrame(rows)
    # 版本1/版本2 的 RF 結果相同，保留兩列方便對照
    M = main_df()
    # 2. 各機場評分（主要模型）
    CITY = []
    for (s, prot, c), d in M.groupby(["短名", "protocol", "city"]):
        CITY.append({"模型": s, "集合": {"test": "測試集", "valid": "驗證集"}[prot], "機場": c, **reg_metrics(d)})
    CITY = pd.DataFrame(CITY)
    # 3. 殘差常態性（log 殘差＝log實際−log預測）
    NORM = []
    for (s, prot), d in M.groupby(["短名", "protocol"]):
        NORM.append({"模型": s, "集合": {"test": "測試集", "valid": "驗證集"}[prot], "機場": "全部", **normality(np.log(d.y) - np.log(d.pred))})
    for (s, c), d in M[M.protocol == "valid"].groupby(["短名", "city"]):
        NORM.append({"模型": s, "集合": "驗證集", "機場": c, **normality(np.log(d.y) - np.log(d.pred))})
    NORM = pd.DataFrame(NORM)
    # 4. 原始資料描述統計（各機場，非疫情期 100/01–115/10）
    D = P[P.set.isin(["train", "test", "valid"])]
    DESC = []
    for c, g in D.groupby("city"):
        y = g.y
        DESC.append({"機場": c, "月數": len(y), "平均": y.mean(), "中位數": y.median(), "標準差": y.std(), "變異係數": y.std() / y.mean(),
                     "最小": y.min(), "Q1": y.quantile(.25), "Q3": y.quantile(.75), "最大": y.max(),
                     "偏態": stats.skew(y), "超額峰態": stats.kurtosis(y),
                     "Shapiro p值(人數)": stats.shapiro(y).pvalue, "Shapiro p值(月變化率)": stats.shapiro(g.tgt.dropna()).pvalue,
                     "疫情前平均(100–108)": g[g.t < ym(109, 1)].y.mean(), "疫情後平均(112/04–115/10)": g[g.set == "valid"].y.mean()})
    DESC = pd.DataFrame(DESC)
    DESC["疫情後/疫情前"] = DESC["疫情後平均(112/04–115/10)"] / DESC["疫情前平均(100–108)"]
    # 5. 分類評分
    CR, PERCLASS, CCITY = [], [], []
    preds = cl["preds"]
    for (prot, name), d in preds.groupby(["protocol", "model"]):
        y, p = d.actual.values.astype(int), d.pred.values.astype(int)
        r = {"模型": name, "集合": {"test": "測試集", "valid": "驗證集"}[prot], "樣本數": len(d), "準確率": accuracy_score(y, p),
             "平衡準確率": balanced_accuracy_score(y, p),
             "Macro Precision": precision_recall_fscore_support(y, p, labels=[0, 1, 2, 3], average="macro", zero_division=0)[0],
             "Macro Recall": precision_recall_fscore_support(y, p, labels=[0, 1, 2, 3], average="macro", zero_division=0)[1],
             "Macro F1": f1_score(y, p, labels=[0, 1, 2, 3], average="macro", zero_division=0),
             "Weighted F1": f1_score(y, p, labels=[0, 1, 2, 3], average="weighted", zero_division=0),
             "Cohen Kappa": cohen_kappa_score(y, p), "加權Kappa(二次)": cohen_kappa_score(y, p, weights="quadratic"),
             "MCC": matthews_corrcoef(y, p)}
        if (prot, name) in cl["probs"]:
            pr = cl["probs"][(prot, name)][list("DCBA")].values
            pr = np.clip(pr, 1e-6, 1); pr = pr / pr.sum(1, keepdims=True)
            present = sorted(set(y))
            r["Macro AUC(OvR)"] = np.mean([roc_auc_score((y == k).astype(int), pr[:, k]) for k in present if 0 < (y == k).sum() < len(y)])
            r["Log loss"] = log_loss(y, pr, labels=[0, 1, 2, 3])
        CR.append(r)
        pp, rr, ff, ss = precision_recall_fscore_support(y, p, labels=[3, 2, 1, 0], zero_division=0)
        for k, g in enumerate("ABCD"):
            PERCLASS.append({"模型": name, "集合": r["集合"], "等級": g, "Precision": pp[k], "Recall": rr[k], "F1": ff[k], "實際筆數": int(ss[k])})
        for c, g in d.groupby("city"):
            chg = g.actual != g.g_prev if "g_prev" in g else None
            CCITY.append({"模型": name, "集合": r["集合"], "機場": c, "準確率": accuracy_score(g.actual, g.pred), "錯誤數": int((g.actual != g.pred).sum())})
    CR, PERCLASS, CCITY = pd.DataFrame(CR), pd.DataFrame(PERCLASS), pd.DataFrame(CCITY)
    pickle.dump({"U": U, "M": M, "REG": REG, "CITY": CITY, "NORM": NORM, "DESC": DESC, "CR": CR, "PERCLASS": PERCLASS, "CCITY": CCITY},
                open("out_metrics.pkl", "wb"))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    show = REG[REG.任務.isin(["—", "任務二 假日＋季節篩選"])]
    print(show[["版本", "模型", "集合", "R²(人數)", "R²(各機場平均)", "R²(月變化率)", "RMSE", "MAPE(%)", "MedAPE(%)", "偏誤MPE(%)", "方向正確率", "MASE(相對上月Naive)"]].round(3).to_string())
    print(NORM[NORM.機場 == "全部"].round(3).to_string())
    print(DESC.round(2).to_string())
    print(CR.round(3).to_string())
