# -*- coding: utf-8 -*-
"""任務一：月旅客量預測。基準(SeasonalNaive/上月Naive)、ETS、SARIMAX、Ridge、RandomForest 與兩種組合。"""
from features import *
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 疫情期處理：移除 109/02–112/01 共 36 個月(3×12)後接上 112/02 起，保持月份相位
CIDX = [p for p in IDX if p <= LAST and not (COVID_RM[0] <= p <= COVID_RM[1])]
CPOS = {p: i for i, p in enumerate(CIDX)}
NTR = {'test': sum(p <= P('2017-12') for p in CIDX), 'valid': sum(p <= TEST[1] for p in CIDX)}  # 訓練筆數


# ---------------------------------------------------------------- ETS（Holt-Winters，自行遞推以固定參數只更新狀態）
def ets_fit_filter(y, ntr, m=12):
    res = ExponentialSmoothing(y[:ntr], trend='add', damped_trend=True, seasonal='add', seasonal_periods=m,
                               initialization_method='estimated').fit()
    q = res.params
    a, b, g, phi = q['smoothing_level'], q['smoothing_trend'], q['smoothing_seasonal'], q['damping_trend']
    l, bt = q['initial_level'], q['initial_trend']
    S = list(q['initial_seasons']) + [np.nan] * len(y)
    n = len(y); Lv = np.zeros(n); Bv = np.zeros(n); fc = np.zeros(n)
    for t in range(n):
        base = l + phi * bt
        fc[t] = base + S[t]
        l_new = a * (y[t] - S[t]) + (1 - a) * base
        b_new = b * (l_new - l) + (1 - b) * phi * bt
        S[t + m] = g * (y[t] - base) + (1 - g) * S[t]
        l, bt = l_new, b_new; Lv[t] = l; Bv[t] = bt
    chk = np.abs(fc[:ntr] - np.asarray(res.fittedvalues)).max()      # 自我檢查：遞推結果需與 statsmodels 擬合值一致
    return dict(fc=fc, L=Lv, B=Bv, S=np.array(S), phi=phi, check=chk)


def ets_forecast(st, i, h):
    ph = sum(st['phi'] ** j for j in range(1, h + 1))
    return st['L'][i] + st['B'][i] * ph + st['S'][i + h]


# ---------------------------------------------------------------- SARIMAX
def sarimax_fit_apply(y, ex, ntr):
    mod = sm.tsa.SARIMAX(y[:ntr], exog=ex[:ntr], order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))
    res = mod.fit(disp=False, maxiter=300)
    res2 = res.apply(y, exog=ex, refit=False)
    return res, res2


def stat_models(city):
    """回傳 {split: {'ETS':state, 'SARIMAX':(res,res2), 'y','ex'}}"""
    y = np.log(WIDE[city].reindex(CIDX).values.astype(float))
    ex = TWX.reindex(CIDX).values
    out = {}
    for sp in ('test', 'valid'):
        st = ets_fit_filter(y, NTR[sp])
        res, res2 = sarimax_fit_apply(y, ex, NTR[sp])
        out[sp] = dict(ETS=st, SARIMAX=(res, res2), y=y, ex=ex)
    return out


# ---------------------------------------------------------------- Ridge / RandomForest（跨機場合併訓練）
def make_reg(kind):
    if kind == 'Ridge':
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=42)


def fit_reg(kind, Xtr, ytr):
    m = make_reg(kind); m.fit(Xtr, ytr); return m


def pred_level(model, rows, cols):
    """預測 dy 後還原成人次：expm1(ln_o + dy_hat)"""
    return np.expm1(rows['ln_o'].values + model.predict(rows[cols].values))


# ---------------------------------------------------------------- 任務一：一步預測（測試集／驗證集）
def run_one_step(feats=MAIN, verbose=True):
    X1 = make_xy(1)
    ok = X1.dropna(subset=feats + ['dy'])
    stat = {c: stat_models(c) for c in CITIES}
    if verbose:
        print('ETS 遞推與 statsmodels 擬合值最大差：', max(stat[c][sp]['ETS']['check'] for c in CITIES for sp in stat[c]))
    rows = []
    for sp, (a, b), trn in (('test', TEST, ['train']), ('valid', VALID, ['train', 'test'])):
        tr = ok[ok.split.isin(trn)]
        reg = {k: fit_reg(k, tr[feats].values, tr['dy'].values) for k in ('Ridge', 'RandomForest')}
        ev = ok[(ok.date >= a) & (ok.date <= b)].copy()
        for k in reg:                                   # 整批預測（逐列呼叫 RandomForest 會非常慢）
            ev[k] = pred_level(reg[k], ev, feats)
        lk = ev.set_index(['城市', 'date'])
        for c in CITIES:
            s = WIDE[c]
            ets_fc = np.exp(stat[c][sp]['ETS']['fc']); sx_fc = np.exp(np.asarray(stat[c][sp]['SARIMAX'][1].fittedvalues))
            for p in pd.period_range(a, b, freq='M'):
                i = CPOS[p]
                rec = {'集合': sp, '城市': c, '年月': p, '實際值': s[p],
                       'SeasonalNaive': s[p - 12], '上月Naive': s[p - 1], 'ETS': ets_fc[i], 'SARIMAX': sx_fc[i],
                       'Ridge': lk.loc[(c, p), 'Ridge'], 'RandomForest': lk.loc[(c, p), 'RandomForest']}
                rec['ETS+SARIMAX'] = (rec['ETS'] + rec['SARIMAX']) / 2
                rec['四模型平均'] = np.mean([rec['ETS'], rec['SARIMAX'], rec['Ridge'], rec['RandomForest']])
                rows.append(rec)
    return pd.DataFrame(rows), stat, reg


def seasonal_naive_periods(periods=(1, 3, 6, 12)):
    rows = []
    for p in pd.period_range(TEST[0], TEST[1], freq='M').tolist() + pd.period_range(VALID[0], VALID[1], freq='M').tolist():
        for c in CITIES:
            rec = {'集合': 'test' if p <= TEST[1] else 'valid', '城市': c, '年月': p, '實際值': WIDE[c][p]}
            for k in periods:
                rec[f'週期{k}'] = WIDE[c][p - k]
            rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 多步預測 h=1,3,6
def run_multi_step(stat, hs=(1, 3, 6), feats=MAIN):
    rows = []
    for h in hs:
        Xh = make_xy(h).dropna(subset=feats + ['dy'])
        tr = Xh[Xh.split.isin(['train', 'test'])]
        reg = {k: fit_reg(k, tr[feats].values, tr['dy'].values) for k in ('Ridge', 'RandomForest')}
        ev = Xh[(Xh.date >= MULTI[0]) & (Xh.date <= MULTI[1])].copy()
        for k in reg:
            ev[k] = pred_level(reg[k], ev, feats)
        lk = ev.set_index(['城市', 'date'])
        for c in CITIES:
            s = WIDE[c]; stv = stat[c]['valid']; res2 = stv['SARIMAX'][1]
            for p in pd.period_range(*MULTI, freq='M'):
                o = p - h; i = CPOS[o]
                ets = np.exp(ets_forecast(stv['ETS'], i, h))
                pm = res2.get_prediction(start=i + 1, end=i + h, dynamic=0).predicted_mean
                sx = float(np.exp(np.asarray(pm)[-1]))
                rg = lk.loc[(c, p), 'Ridge']; rf = lk.loc[(c, p), 'RandomForest']
                rows.append({'h': h, '城市': c, '年月': p, '實際值': s[p], 'Seasonal Naive': s[p - 12], '上期Naive': s[o],
                             'Ridge(直接多步)': rg, 'RandomForest(直接多步)': rf, 'ETS(遞迴)': ets, 'SARIMAX(遞迴)': sx,
                             'ETS+SARIMAX+RF平均': np.mean([ets, sx, rf])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 特徵消融
def feature_ablation():
    X1 = make_xy(1); out = []
    for name, cols in FEATSETS.items():
        ok = X1.dropna(subset=cols + ['dy']); tr = ok[ok.split.isin(['train', 'test'])]; te = ok[(ok.split == 'valid') & ok.y.notna()]
        rec = {'特徵組': name}
        for k in ('Ridge', 'RandomForest'):
            m = fit_reg(k, tr[cols].values, tr['dy'].values)
            rec[f'{k}驗證MAPE'] = ape(te['y'].values, pred_level(m, te, cols)).mean()
        out.append(rec)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 115/11 預測
def forecast_next(stat, feats=MAIN):
    X1 = make_xy(1).dropna(subset=feats + ['dy'])
    tr = X1[X1.split.isin(['train', 'test', 'valid']) & X1.y.notna()]
    reg = {k: fit_reg(k, tr[feats].values, tr['dy'].values) for k in ('Ridge', 'RandomForest')}
    Xn = make_xy(1); nxt = P('2026-11')
    fut = TWX.reindex([P('2026-11'), P('2026-12')]).values
    rows = []
    for c in CITIES:
        stv = stat[c]['valid']; i = len(CIDX) - 1
        ets1 = np.exp(ets_forecast(stv['ETS'], i, 1)); ets2 = np.exp(ets_forecast(stv['ETS'], i, 2))
        fc = stv['SARIMAX'][1].get_forecast(steps=2, exog=fut).predicted_mean
        sx1, sx2 = float(np.exp(np.asarray(fc)[0])), float(np.exp(np.asarray(fc)[1]))
        r = Xn[(Xn.城市 == c) & (Xn.date == nxt)]
        rg = pred_level(reg['Ridge'], r, feats)[0]; rf = pred_level(reg['RandomForest'], r, feats)[0]
        avg = np.mean([ets1, sx1, rg, rf])
        rows.append({'機場': c, '115/10實際': WIDE[c][LAST], 'ETS 115/11': ets1, 'SARIMAX 115/11': sx1, 'Ridge 115/11': rg,
                     'RandomForest 115/11': rf, '四模型平均 115/11': avg, 'ETS+SARIMAX 115/12': (ets2 + sx2) / 2,
                     '115/11依預測量分級': grade(avg)})
    return pd.DataFrame(rows)
