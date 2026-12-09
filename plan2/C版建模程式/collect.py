"""整合 out_ml / out_ts / out_cls 結果成報表用的 DataFrame"""
import pickle
import numpy as np, pandas as pd
from common import *

ml = pickle.load(open("out_ml.pkl", "rb"))
ts = pickle.load(open("out_ts.pkl", "rb"))
cl = pickle.load(open("out_cls.pkl", "rb"))
P = build_panel()

TASKMAP = {"無外生變數": "任務一 基本", "任務一 假日篩選": "任務一 假日篩選", "任務二 假日＋季節篩選": "任務二 假日＋季節篩選"}

def ts_rows(df, name, ver, role):
    rows = []
    for task, g in df[df.protocol != "fcst"].groupby("task"):
        r = {"版本": ver, "角色": role, "模型": name, "任務": TASKMAP[task],
             "特徵組": "、".join(c for c in ts["exog"][task]) or "（無外生變數）"}
        fixed = "valid" in set(g.protocol)
        for prot in ["test", "valid", "valid_refit"]:
            d = g[g.protocol == prot]
            if len(d):
                for k, v in metrics(d.y, d.pred).items():
                    r[f"{prot}_{k}"] = v
        v = g[g.protocol == ("valid" if fixed else "valid_refit")]
        for k, rng in [("valid_A", VALID_A), ("valid_B", VALID_B)]:
            d = v[in_rng(v.t, rng)]
            r[f"{k}_MAPE"] = metrics(d.y, d.pred)["MAPE"]
        rows.append(r)
    return rows

def model_table():
    rows = []
    b = ml["baselines"]
    for name in b["模型"].unique():
        r = {"版本": "共用", "角色": "簡單基準", "模型": name, "任務": "—", "特徵組": "—"}
        for _, x in b[b["模型"] == name].iterrows():
            for k in ["MAPE", "RMSE", "MAE"]:
                r[f"{x['集合']}_{k}"] = x[k]
            if x["集合"] == "valid":
                r["valid_A_MAPE"], r["valid_B_MAPE"] = x["MAPE_A"], x["MAPE_B"]
        rows.append(r)
    from ml_models import ROLE
    for _, x in ml["results"].iterrows():
        r = {"版本": x["版本"], "角色": ROLE[x["版本"]][x["模型"]], "模型": x["模型"], "任務": x["任務"], "特徵組": x["特徵組"]}
        for c in x.index:
            if c.startswith(("test_", "valid")):
                r[c] = x[c]
        rows.append(r)
    rows += ts_rows(ts["sarima"], "SARIMA／SARIMAX", "V1＋V2", "時間序列基準")
    rows += ts_rows(ts["prophet"], "Prophet", "V2", "時間序列對照")
    T = pd.DataFrame(rows)
    T["版本"] = T["版本"].replace({"V1": "版本1 建議", "V2": "版本2 指定"})
    return T

def city_table():
    out = {}
    pr = ml["preds"]
    def city_mape(d):
        return d.groupby("city").apply(lambda g: metrics(g.y, g.pred)["MAPE"])
    out["上月×去年同期季節步長"] = city_mape(pr[(pr.model == "上月×去年同期季節步長") & (pr.protocol == "valid")])
    out["V1 Ridge+RF平均"] = city_mape(pr[(pr.model == "V1|Ridge+RF平均|任務二 假日＋季節篩選") & (pr.protocol == "valid")])
    out["V2 XGBoost"] = city_mape(pr[(pr.model == "V2|XGBoost|任務二 假日＋季節篩選") & (pr.protocol == "valid")])
    out["V2 線性迴歸"] = city_mape(pr[(pr.model == "V2|LinearRegression|任務二 假日＋季節篩選") & (pr.protocol == "valid")])
    s = ts["sarima"]
    out["SARIMAX"] = city_mape(s[(s.task == "任務二 假日＋季節篩選") & (s.protocol == "valid")])
    p = ts["prophet"]
    out["Prophet(每月重訓)"] = city_mape(p[(p.task == "任務二 假日＋季節篩選") & (p.protocol == "valid_refit")])
    return pd.DataFrame(out)

def fcst_table():
    pr = ml["preds"]
    last = P[P.t == VALID[1]].set_index("city").y
    ly = P[P.t == ym(114, 11)].set_index("city").y
    F = pd.DataFrame({"115/10實際": last, "114/11實際(去年同月)": ly})
    for lab, mdl in [("V1 Ridge+RF平均", "V1|Ridge+RF平均|任務二 假日＋季節篩選"), ("V1 Ridge", "V1|Ridge|任務二 假日＋季節篩選"),
                     ("V2 線性迴歸", "V2|LinearRegression|任務二 假日＋季節篩選"), ("V2 隨機森林", "V2|RandomForest|任務二 假日＋季節篩選"),
                     ("V2 XGBoost", "V2|XGBoost|任務二 假日＋季節篩選")]:
        d = pr[(pr.model == mdl) & (pr.protocol == "fcst")]
        if not len(d):   # 組合模型：由兩者平均
            a = pr[(pr.model == "V1|Ridge|任務二 假日＋季節篩選") & (pr.protocol == "fcst")].set_index("city").pred
            b = pr[(pr.model == "V1|RandomForest|任務二 假日＋季節篩選") & (pr.protocol == "fcst")].set_index("city").pred
            F[lab] = (a + b) / 2
        else:
            F[lab] = d.set_index("city").pred
    s, p = ts["sarima"], ts["prophet"]
    F["SARIMAX"] = s[(s.task == "任務二 假日＋季節篩選") & (s.protocol == "fcst")].set_index("city").pred
    F["Prophet"] = p[(p.task == "任務二 假日＋季節篩選") & (p.protocol == "fcst")].set_index("city").pred
    F["建議預測值(V1 Ridge+RF平均)"] = F["V1 Ridge+RF平均"]
    F["建議等級(迴歸再分級)"] = F["V1 Ridge+RF平均"].apply(grade)
    c = cl["fcst"].set_index("city")
    for col in ["多元邏輯斯迴歸", "隨機森林分類", "XGBoost分類", "有序邏輯斯(Frank-Hall)", "RF P(A)", "RF P(B)", "RF P(C)", "RF P(D)"]:
        F[col] = c[col]
    return F.reindex(CITIES)

if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    T = model_table()
    print(T[["版本", "模型", "任務", "test_MAPE", "valid_MAPE", "valid_A_MAPE", "valid_B_MAPE", "valid_refit_MAPE"]].round(2).to_string())
    print(city_table().round(2))
    print(fcst_table().round(0).to_string())
    for k in [("V2", "LinearRegression", "任務二 假日＋季節篩選")]:
        print(ml["coef"][k].round(4).to_string())
    print([x for x in ts["sarima"].dropna(subset=["exog_p"] if "exog_p" in ts["sarima"] else []).itertuples()][:0])
    s = ts["sarima"]
    if "exog_p" in s:
        print(s.dropna(subset=["exog_p"])[["city", "task", "exog_coef", "exog_p"]].to_string())
