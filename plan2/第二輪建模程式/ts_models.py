"""任務一、二：時間序列模型 SARIMA／SARIMAX、Prophet
- SARIMA：每機場一個模型，log 旅客量；109/02–111/12 設為缺值（卡爾曼濾波可直接跳過），
  112/01–03 保留作為輸入（與機器學習模型使用「上月實際值」一致）
- 外生變數（假日）沿用線性模型篩出的假日特徵組
- Prophet：沒有「上月實際值」輸入，因此每月以截至上月的資料重新訓練（疫情期間不納入）
"""
import pickle, itertools, logging
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX
from common import *

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

P = build_panel()
ml = pickle.load(open("out_ml.pkl", "rb"))
def groups_to_cols(gs):
    return [c for g in gs if g in HOL_GROUPS for c in HOL_GROUPS[g]]
# 外生變數：任務一用 V2 線性迴歸篩出的假日組；任務二用加入季節後仍保留的假日組
EXOG = {
    "無外生變數": [],
    "任務一 假日篩選": groups_to_cols(ml["selection"][("V2", "LinearRegression")]["t1_sel"]),
    "任務二 假日＋季節篩選": groups_to_cols(ml["selection"][("V2", "LinearRegression")]["t2_sel"]),
}
print(EXOG)

def series(city):
    d = P[P.city == city].set_index("t").sort_index()
    y = d["ly"].copy()
    y[in_rng(y.index, (COVID[0], ym(111, 12)))] = np.nan     # 疫情期設缺值（112/01–03 保留作輸入）
    y[y.index == FCST] = np.nan
    return y, d

def sarima_city(city):
    y, d = series(city)
    tr_end, te_end = TRAIN[1], TEST[1]
    # 階數：在訓練期依 AIC 從小網格挑選
    best = None
    for p, q, P_, Q in itertools.product([0, 1], [0, 1], [0, 1], [0, 1]):
        try:
            r = SARIMAX(y[y.index <= tr_end].values, order=(p, 1, q), seasonal_order=(P_, 1, Q, 12)).fit(disp=False, maxiter=200)
            if best is None or r.aic < best[0]:
                best = (r.aic, (p, 1, q), (P_, 1, Q, 12))
        except Exception:
            pass
    _, order, sorder = best
    rows = []
    for task, cols in EXOG.items():
        X = d[cols].fillna(0).values.astype(float) if cols else None
        def fit(end):
            m = y.index <= end
            return SARIMAX(y[m].values, exog=None if X is None else X[m], order=order, seasonal_order=sorder).fit(disp=False, maxiter=200)
        def onestep(res, end, idx_from, idx_to):
            m = y.index <= end
            mod = SARIMAX(y[m].values, exog=None if X is None else X[m], order=order, seasonal_order=sorder)
            f = mod.filter(res.params)
            pr = f.get_prediction(start=int(np.where(y.index[m] == idx_from)[0][0]), end=int(np.where(y.index[m] == idx_to)[0][0])).predicted_mean
            return pd.Series(pr, index=y.index[(y.index >= idx_from) & (y.index <= idx_to)])
        r_tr = fit(tr_end)
        p_test = onestep(r_tr, te_end, TEST[0], TEST[1])
        r_tt = fit(te_end)
        p_val = onestep(r_tt, FCST, VALID[0], FCST)       # 含 115/11
        # 驗證期每月重訓
        refit = {}
        sp = r_tt.params
        for t in range(VALID[0], VALID[1] + 1):
            r = SARIMAX(y[y.index < t].values, exog=None if X is None else X[y.index < t], order=order,
                        seasonal_order=sorder).fit(start_params=sp, disp=False, maxiter=100)
            sp = r.params
            refit[t] = onestep(r, t, t, t).iloc[0]
        r_all = fit(VALID[1])
        fc = onestep(r_all, FCST, FCST, FCST).iloc[0]
        for prot, s in [("test", p_test), ("valid", p_val[p_val.index <= VALID[1]]), ("valid_refit", pd.Series(refit))]:
            for t, v in s.items():
                rows.append({"city": city, "t": t, "y": d.loc[t, "y"], "pred": np.exp(v), "protocol": prot, "task": task})
        rows.append({"city": city, "t": FCST, "y": np.nan, "pred": np.exp(fc), "protocol": "fcst", "task": task})
        if task != "無外生變數" and cols:
            rows[-1]["exog_coef"] = dict(zip(cols, r_all.params[:len(cols)]))
            rows[-1]["exog_p"] = dict(zip(cols, r_all.pvalues[:len(cols)]))
    return pd.DataFrame(rows), (city, order, sorder)

def prophet_city(city):
    from prophet import Prophet
    d = P[P.city == city].set_index("t").sort_index()
    d["ds"] = pd.to_datetime([f"{t // 12}-{t % 12 + 1:02d}-01" for t in d.index])
    ok = d.set.isin(["train", "test", "valid"])
    rows = []
    for task, cols in EXOG.items():
        for prot, rng in [("test", TEST), ("valid_refit", VALID), ("fcst", (FCST, FCST))]:
            for t in range(rng[0], rng[1] + 1):
                hist = d[ok & (d.index < t)][["ds", "ly"] + cols].rename(columns={"ly": "y"}).fillna(0)
                m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
                for c in cols:
                    m.add_regressor(c)
                m.fit(hist)
                fut = d.loc[[t], ["ds"] + cols].fillna(0)
                p = float(np.exp(m.predict(fut)["yhat"].iloc[0]))
                rows.append({"city": city, "t": t, "y": d.loc[t, "y"], "pred": p, "protocol": prot, "task": task})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    import time
    t0 = time.time()
    out = Parallel(n_jobs=-1)(delayed(sarima_city)(c) for c in CITIES)
    sar = pd.concat([o[0] for o in out]); orders = [o[1] for o in out]
    print("SARIMA done", round(time.time() - t0), "s", orders, flush=True)
    t0 = time.time()
    pro = pd.concat(Parallel(n_jobs=-1)(delayed(prophet_city)(c) for c in CITIES))
    print("Prophet done", round(time.time() - t0), "s", flush=True)
    pickle.dump({"sarima": sar, "orders": orders, "prophet": pro, "exog": EXOG}, open("out_ts.pkl", "wb"))
    for name, df in [("SARIMA", sar), ("Prophet", pro)]:
        for (task, prot), g in df[df.protocol != "fcst"].groupby(["task", "protocol"]):
            m = metrics(g.y, g.pred)
            ga, gb = g[in_rng(g.t, VALID_A)], g[in_rng(g.t, VALID_B)]
            extra = f" A={metrics(ga.y, ga.pred)['MAPE']:.2f} B={metrics(gb.y, gb.pred)['MAPE']:.2f}" if len(ga) else ""
            print(name, task, prot, round(m["MAPE"], 2), extra)
