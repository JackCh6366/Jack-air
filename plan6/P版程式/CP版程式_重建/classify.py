# -*- coding: utf-8 -*-
"""任務二：月旅客量等級分類（A≥20萬、B≥10萬、C≥5萬、D<5萬）。
版本A：預測次月等級（可用上月以前的自身歷史）；版本B：當月即時估計（不用自身近期落後值，改用同月其他機場資訊）。
模型：LogReg、RandomForest、HistGB；基準：上月等級=本月等級、迴歸預測再依門檻分級。"""
from features import *
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ORD = {'D': 0, 'C': 1, 'B': 2, 'A': 3}
INV = {v: k for k, v in ORD.items()}
FEAT_A = BASE + CAL + ['lag1等級', 'lag12等級']
FEAT_B = ['ln_lag12', 'ln_滾動均12', 'm_sin', 'm_cos', '週末天數'] + CAL + ['lag12等級', '同月其他機場log均值', '同月其他機場月增率中位數']
_PEER = L.set_index(['城市', 'date'])[['同月其他機場log均值', '同月其他機場月增率中位數']]


def build():
    X = make_xy(1)
    X['等級'] = X['y'].map(grade)
    g = X.groupby('城市')['y']
    X['lag1等級'] = g.shift(1).map(grade).map(ORD)
    X['lag12等級'] = g.shift(12).map(grade).map(ORD)
    X = X.merge(_PEER.reset_index(), on=['城市', 'date'], how='left')
    return X


def make_clf(name):
    if name == 'LogReg':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    if name == 'RandomForest':
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=42)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42)


def score(yt, yp):
    yt = np.asarray(yt); yp = np.asarray(yp)
    d = np.abs(yt - yp); err = d > 0
    return {'準確率': float((d == 0).mean()), 'MacroF1': float(f1_score(yt, yp, average='macro')),
            '相鄰錯誤占錯誤比': float((d[err] == 1).mean()) if err.any() else 1.0, '跨2級以上錯誤數': int((d >= 2).sum())}


def run_task2(onestep_df):
    X = build(); X['yo'] = X['等級'].map(ORD)
    rows, store = [], {}
    for ver, feats0 in (('版本A 預測次月等級', FEAT_A), ('版本B 當月即時估計', FEAT_B)):
        for with_c in (True, False):
            feats = feats0 + (CDUM if with_c else [])
            for sp, trn in (('test', ['train']), ('valid', ['train', 'test'])):
                tr = X[X.split.isin(trn) & X.yo.notna()]
                te = X[(X.split == sp) & X.yo.notna()]
                med = tr[feats].median()
                for name in ('LogReg', 'RandomForest', 'HistGB'):
                    m = make_clf(name).fit(tr[feats].fillna(med).values, tr.yo.values.astype(int))
                    pr = m.predict(te[feats].fillna(med).values)
                    rows.append({'版本': ver, '含機場欄位': with_c, '模型': name, '集合': sp, **score(te.yo.values, pr)})
                    store[(ver, with_c, name, sp)] = (te[['城市', 'date']].copy(), te.yo.values, pr, m)
    # 基準
    os_ = onestep_df.copy(); os_['yo'] = os_['實際值'].map(grade).map(ORD)
    for sp in ('test', 'valid'):
        te = X[(X.split == sp) & X.yo.notna() & X['lag1等級'].notna()]
        rows.append({'版本': '基準', '含機場欄位': '-', '模型': '上月等級=本月等級', '集合': sp, **score(te.yo.values, te['lag1等級'].values.astype(int))})
        o = os_[os_.集合 == sp]
        rows.append({'版本': '基準', '含機場欄位': '-', '模型': '迴歸預測再依門檻分級', '集合': sp,
                     **score(o.yo.values, o['四模型平均'].map(grade).map(ORD).values)})
    cmp_ = pd.DataFrame(rows)
    cmp_['_o'] = cmp_['集合'].map({'test': 0, 'valid': 1})
    cmp_ = cmp_.sort_values(['_o', 'MacroF1'], ascending=[True, False]).drop(columns='_o').reset_index(drop=True)
    # 混淆矩陣：測試集 版本A RF（含機場欄位）
    idx, yt, yp, _ = store[('版本A 預測次月等級', True, 'RandomForest', 'test')]
    cm = confusion_matrix(yt, yp, labels=[3, 2, 1, 0])
    cm = pd.DataFrame(cm, index=['實際A', '實際B', '實際C', '實際D'], columns=['預測A', '預測B', '預測C', '預測D'])
    # 115/11 次月等級（版本A、RF、含機場欄位；用全部非疫情資料訓練）
    feats = FEAT_A + CDUM
    tr = X[X.split.isin(['train', 'test', 'valid']) & X.yo.notna()]; med = tr[feats].median()
    m = make_clf('RandomForest').fit(tr[feats].fillna(med).values, tr.yo.values.astype(int))
    nx = X[X.date == P('2026-11')].set_index('城市').reindex(CITIES)
    nxt = pd.Series([INV[int(v)] for v in m.predict(nx[feats].fillna(med).values)], index=CITIES)
    return cmp_, cm, nxt, store
