"""任務一、二：機器學習模型（兩個版本）＋假日／季節特徵篩選
版本1（建議）：Ridge、ElasticNet、RandomForest、HistGradientBoosting、Ridge+RF 平均
版本2（指定）：LinearRegression（基準）、RandomForest（對照）、XGBoost（主要）
SARIMA／Prophet 另見 ts_models.py
"""
import json, pickle
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, ElasticNet, LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from statsmodels.tsa.seasonal import STL
from xgboost import XGBRegressor
from common import *

SEED = 42
MODELS = {
    "V1": {
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "ElasticNet": lambda: make_pipeline(StandardScaler(), ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=20000)),
        "RandomForest": lambda: RandomForestRegressor(500, min_samples_leaf=5, max_features=0.5, random_state=SEED, n_jobs=-1),
        "HistGB": lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20, random_state=SEED),
    },
    "V2": {
        "LinearRegression": lambda: LinearRegression(),
        "RandomForest": lambda: RandomForestRegressor(500, min_samples_leaf=5, max_features=0.5, random_state=SEED, n_jobs=-1),
        "XGBoost": lambda: XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
                                        colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                                        random_state=SEED, n_jobs=-1, verbosity=0),
    },
}
ROLE = {"V1": {"Ridge": "主要（線性）", "ElasticNet": "線性＋自動篩選", "RandomForest": "樹模型對照",
               "HistGB": "提升樹對照", "Ridge+RF平均": "組合"},
        "V2": {"LinearRegression": "基準模型", "RandomForest": "對照模型", "XGBoost": "主要模型"}}

P = build_panel()
CITY_D = [f"c_{c}" for c in CITIES]
MON_D = [f"m_{m}" for m in range(1, 13)]
for c in CITIES:
    P[f"c_{c}"] = (P.city == c).astype(float)
for m in range(1, 13):
    P[f"m_{m}"] = (P["月份"] == m).astype(float)
BASE = CITY_D + ["f_mom1", "f_mom2"]

# ---------- 季節分析（STL） ----------
def stl_index(fit_end):
    """以 100/01–fit_end 的資料，對各機場 log 旅客量做 STL，回傳 12 個月平均季節指數"""
    out = {}
    for c in CITIES:
        s = P[(P.city == c) & (P.t <= fit_end) & (P.t >= T_START)].set_index("t")["ly"]
        r = STL(s.values, period=12, robust=True).fit()
        sea = pd.Series(r.seasonal, index=s.index)
        idx = sea.groupby(sea.index % 12 + 1).mean()
        out[c] = idx - idx.mean()
    return pd.DataFrame(out)          # index 月份 1..12, columns 城市

STL_TEST = stl_index(TRAIN[1])                # 測試期用：只用訓練期
STL_VALID = stl_index(TEST[1])                # 驗證期用：訓練＋測試期

def add_stl(D, idx):
    D = D.copy()
    cur = [idx.loc[m, c] for c, m in zip(D.city, D["月份"])]
    prv = [idx.loc[(m - 2) % 12 + 1, c] for c, m in zip(D.city, D["月份"])]
    D["s_stlstep"] = np.array(cur) - np.array(prv)
    D["s_stlidx"] = cur
    rank = idx.rank(ascending=False)
    D["s_peak"] = [float(rank.loc[m, c] <= 3) for c, m in zip(D.city, D["月份"])]
    D["s_off"] = [float(rank.loc[m, c] >= 10) for c, m in zip(D.city, D["月份"])]
    return D

SEA_GROUPS = {
    "S1 月份虛擬變數": MON_D,
    "S2 去年同期季節步長": ["s_lagstep"],
    "S3 STL季節指數步長": ["s_stlstep", "s_stlidx"],
    "S4 旺季／淡季標記": ["s_peak", "s_off"],
}

def frames(protocol):
    """回傳 (訓練資料, 評估資料)"""
    if protocol == "test":
        tr = add_stl(P[P.set == "train"], STL_TEST)
        ev = add_stl(P[P.set == "test"], STL_TEST)
    else:
        tr = add_stl(P[P.set.isin(["train", "test"])], STL_VALID)
        ev = add_stl(P[P.set == "valid"], STL_VALID)
    return tr, ev

FR = {k: frames(k) for k in ["test", "valid"]}
FR_FC = (add_stl(P[P.set.isin(["train", "test", "valid"])], STL_VALID), add_stl(P[P.set == "fcst"], STL_VALID))

def fit_pred(mk, cols, tr, ev):
    tr = tr.dropna(subset=cols + ["tgt"])
    m = mk()
    m.fit(tr[cols].values, tr["tgt"].values)
    return np.exp(ev["l1"].values + m.predict(ev[cols].fillna(0).values)), m

def score(mk, cols, protocol="test"):
    tr, ev = FR[protocol]
    p, _ = fit_pred(mk, cols, tr, ev)
    return metrics(ev["y"], p)["MAPE"]

def feats(groups, table):
    out = []
    for g in groups:
        out += table[g]
    return out

ALLG = {**HOL_GROUPS, **SEA_GROUPS}
MIN_GAIN = 0.02     # 改善低於 0.02 個百分點視為雜訊

def forward(mk, start_groups, cand, tag):
    sel = list(start_groups)
    cur = score(mk, BASE + feats(sel, ALLG))
    path = [{"步驟": 0, "動作": "起點", "特徵組": "基本特徵" + ("" if not sel else "＋" + "、".join(sel)), "測試集MAPE": cur}]
    trials = []
    rem = [g for g in cand if g not in sel]
    step = 0
    while rem:
        res = {g: score(mk, BASE + feats(sel + [g], ALLG)) for g in rem}
        for g, v in res.items():
            trials.append({"步驟": step + 1, "嘗試加入": g, "測試集MAPE": v, "相對目前": v - cur})
        g, v = min(res.items(), key=lambda kv: kv[1])
        if cur - v < MIN_GAIN:
            break
        step += 1
        sel.append(g); rem.remove(g); cur = v
        path.append({"步驟": step, "動作": "加入", "特徵組": g, "測試集MAPE": v})
    return sel, cur, pd.DataFrame(path), pd.DataFrame(trials)

def backward(mk, sel, removable):
    cur = score(mk, BASE + feats(sel, ALLG))
    path = []
    changed = True
    while changed:
        changed = False
        for g in [g for g in sel if g in removable]:
            s2 = [x for x in sel if x != g]
            v = score(mk, BASE + feats(s2, ALLG))
            if v <= cur + 0.005:      # 移除後不變差 -> 移除
                path.append({"動作": "移除", "特徵組": g, "測試集MAPE": v, "移除前": cur})
                sel, cur, changed = s2, v, True
                break
    return sel, cur, pd.DataFrame(path)

def evaluate(mk, cols):
    """固定模型：測試集、驗證集（含前後段）、驗證集每月重訓"""
    out, preds = {}, []
    for prot in ["test", "valid"]:
        tr, ev = FR[prot]
        p, m = fit_pred(mk, cols, tr, ev)
        out[prot] = metrics(ev.y, p)
        preds.append(ev[["city", "t", "y"]].assign(pred=p, protocol=prot))
    pv = preds[1]
    out["valid_A"] = metrics(pv[in_rng(pv.t, VALID_A)].y, pv[in_rng(pv.t, VALID_A)].pred)
    out["valid_B"] = metrics(pv[in_rng(pv.t, VALID_B)].y, pv[in_rng(pv.t, VALID_B)].pred)
    # 每月重訓（擴張視窗）
    trv, evv = FR["valid"]
    rp = []
    for t in sorted(evv.t.unique()):
        tr2 = pd.concat([trv, evv[evv.t < t]])
        e = evv[evv.t == t]
        p, _ = fit_pred(mk, cols, tr2, e)
        rp.append(e[["city", "t", "y"]].assign(pred=p, protocol="valid_refit"))
    rp = pd.concat(rp)
    out["valid_refit"] = metrics(rp.y, rp.pred)
    preds.append(rp)
    # 115/11 預測（以至 115/10 全部非疫情資料重訓）
    p, m = fit_pred(mk, cols, *FR_FC)
    fc = FR_FC[1][["city", "t"]].assign(pred=p, protocol="fcst")
    preds.append(fc)
    return out, pd.concat(preds), m

def baselines():
    rows, preds = [], []
    for prot, ev in [("test", FR["test"][1]), ("valid", FR["valid"][1])]:
        for name, p in [("Naive 上月", np.exp(ev.l1)), ("Seasonal Naive 去年同月", np.exp(ev.l12)),
                        ("上月×去年同期季節步長", np.exp(ev.l1 + ev.s_lagstep))]:
            r = {"模型": name, "集合": prot, **metrics(ev.y, p)}
            if prot == "valid":
                for k, rng in [("A", VALID_A), ("B", VALID_B)]:
                    m = in_rng(ev.t, rng).values
                    r[f"MAPE_{k}"] = metrics(ev.y[m], p[m])["MAPE"]
            rows.append(r)
            preds.append(ev[["city", "t", "y"]].assign(pred=np.asarray(p), protocol=prot, model=name))
    return pd.DataFrame(rows), pd.concat(preds)

if __name__ == "__main__":
    R = {"selection": {}, "results": [], "preds": [], "coef": {}, "importance": {}}
    R["baselines"], bp = baselines()
    R["preds"].append(bp)
    R["stl"] = {"test": STL_TEST, "valid": STL_VALID}
    hol = list(HOL_GROUPS)
    sea = list(SEA_GROUPS)
    for ver, models in MODELS.items():
        for name, mk in models.items():
            print(ver, name, flush=True)
            # 各假日組單獨加入（消融）
            base_s = score(mk, BASE)
            abl = [{"特徵組": "基本特徵", "測試集MAPE": base_s, "相對基本": 0.0}]
            for g in hol + sea:
                v = score(mk, BASE + ALLG[g])
                abl.append({"特徵組": "＋" + g, "測試集MAPE": v, "相對基本": v - base_s})
            # 任務一：假日特徵前向篩選
            s1, v1, path1, tr1 = forward(mk, [], hol, "T1")
            # 任務二：在任務一結果上加入季節特徵，再檢查假日特徵是否仍有用
            s2, v2, path2, tr2 = forward(mk, s1, sea, "T2")
            s2b, v2b, back2 = backward(mk, s2, hol)
            R["selection"][(ver, name)] = dict(ablation=pd.DataFrame(abl), t1_sel=s1, t1_path=path1, t1_trials=tr1,
                                               t2_sel=s2b, t2_path=path2, t2_trials=tr2, t2_back=back2)
            for task, sel in [("任務一 基本", []), ("任務一 假日篩選", s1), ("任務二 假日＋季節篩選", s2b)]:
                cols = BASE + feats(sel, ALLG)
                out, pr, m = evaluate(mk, cols)
                R["results"].append({"版本": ver, "模型": name, "任務": task, "特徵組": "、".join(sel) or "（僅基本特徵）",
                                     "特徵數": len(cols), **{f"{k}_{mm}": v[mm] for k, v in out.items() for mm in v}})
                R["preds"].append(pr.assign(model=f"{ver}|{name}|{task}"))
                if task != "任務一 基本":
                    est = m[-1] if hasattr(m, "steps") else m
                    if hasattr(est, "coef_"):
                        R["coef"][(ver, name, task)] = pd.Series(est.coef_, index=cols)
                    elif hasattr(est, "feature_importances_"):
                        R["importance"][(ver, name, task)] = pd.Series(est.feature_importances_, index=cols)
            print("  T1", s1, round(v1, 2), "| T2", s2b, round(v2b, 2), flush=True)
    # 版本1 組合：Ridge + RandomForest 平均
    pr = pd.concat(R["preds"])
    for task in ["任務一 假日篩選", "任務二 假日＋季節篩選"]:
        a = pr[pr.model == f"V1|Ridge|{task}"].set_index(["protocol", "city", "t"])
        b = pr[pr.model == f"V1|RandomForest|{task}"].set_index(["protocol", "city", "t"])
        avg = a.assign(pred=(a.pred + b.pred) / 2).reset_index()
        out = {}
        for prot in ["test", "valid", "valid_refit"]:
            d = avg[avg.protocol == prot]
            out[prot] = metrics(d.y, d.pred)
        d = avg[avg.protocol == "valid"]
        out["valid_A"] = metrics(d[in_rng(d.t, VALID_A)].y, d[in_rng(d.t, VALID_A)].pred)
        out["valid_B"] = metrics(d[in_rng(d.t, VALID_B)].y, d[in_rng(d.t, VALID_B)].pred)
        R["results"].append({"版本": "V1", "模型": "Ridge+RF平均", "任務": task, "特徵組": "各自篩選結果",
                             "特徵數": None, **{f"{k}_{mm}": v[mm] for k, v in out.items() for mm in v}})
        R["preds"].append(avg.assign(model=f"V1|Ridge+RF平均|{task}"))
    R["preds"] = pd.concat(R["preds"])
    R["results"] = pd.DataFrame(R["results"])
    with open("out_ml.pkl", "wb") as f:
        pickle.dump(R, f)
    pd.set_option("display.width", 250)
    print(R["baselines"].round(2))
    print(R["results"][["版本", "模型", "任務", "特徵組", "test_MAPE", "valid_MAPE", "valid_A_MAPE", "valid_B_MAPE", "valid_refit_MAPE"]].round(2).to_string())
