# -*- coding: utf-8 -*-
"""執行 model_v2.py，並把網站需要的數字寫入 ../public/data.js"""
import os, json, runpy, numpy as np
from sklearn.metrics import roc_curve, auc
from sklearn.tree import DecisionTreeRegressor
HERE = os.path.dirname(os.path.abspath(__file__))
g = runpy.run_path(os.path.join(HERE, 'model_v2.py'))
AP, DS, BEST, FSETS, ym, T = g['AP'], g['DS'], g['BEST'], g['FSETS'], g['ym'], g['T']
EVAL, FIT, PRED, CLS, TRAINPRED, Y, L = g['EVAL'], g['FIT'], g['PRED'], g['CLS'], g['TRAINPRED'], g['Y'], g['L']
grade, mape = g['grade'], g['mape']
K = ['M0', 'SN', 'SG', 'ridge', 'gb', 'tree']
ri = lambda a: [int(round(float(v))) for v in a]
rows = {n: [dict(ap=AP.index(r.ap), m=ym(r.target), y=int(r.y), a=int(r.ny),
                 p=ri([PRED[n][k][i] for k in K]), sn3=int(Y[(r.ap, r.target-3)]), sn6=int(Y[(r.ap, r.target-6)]),
                 rf=str(CLS[n]['rf'][i]), hgb=str(CLS[n]['hgb'][i]))
            for i, r in enumerate(EVAL[n].itertuples())] for n in DS}
train = {n: {k: round(mape(TRAINPRED[n][k], FIT[n].ny.values), 3) for k in ['SG','ridge','gb','tree']} for n in DS}
history = [[ym(t)] + [int(Y[(a, t)]) for a in AP] for t in range(T(100,1), T(115,10)+1)]
nxt = [dict(last=int(g['NEXT'].y.iloc[i]), ly=int(Y[(a, T(114,11))]), p=ri([g['NEXTP'][k][i] for k in K])) for i, a in enumerate(AP)]
imp = [dict(f=r[0], v=r[2]) for r in g['imp']]
# 決策樹範例（東京成田）
F = [c for c in FSETS[BEST['tree'][0]] if not c.startswith('A_')]
tr, _ = g['add_si'](FIT['測試集2'], EVAL['測試集2']); d = tr[tr.ap == '東京成田']
m = DecisionTreeRegressor(random_state=g['SEED'], max_depth=3, min_samples_leaf=BEST['tree'][1]['min_samples_leaf']).fit(d[F], d.g)
t = m.tree_
def node(i):
    o = dict(n=int(t.n_node_samples[i]), v=round(float(t.value[i][0][0]), 3))
    if t.children_left[i] >= 0:
        o.update(f=F[t.feature[i]], th=round(float(t.threshold[i]), 3), l=node(t.children_left[i]), r=node(t.children_right[i]))
    return o
# ROC：近期 120 筆合併，各等級一對其他，再取平均
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
a_, b_ = g['add_si'](FIT['測試集2'], EVAL['測試集2'])
y = grade(b_.ny.values); FPR = np.linspace(0, 1, 101)
def macro(prob, classes):
    curves, aucs = [], {}
    for c in 'ABCD':
        fpr, tpr, _ = roc_curve(y == c, prob[:, list(classes).index(c)])
        aucs[c] = round(float(auc(fpr, tpr)), 3); curves.append(np.interp(FPR, fpr, tpr))
    t = np.mean(curves, axis=0); t[0] = 0
    return dict(auc=round(float(np.mean(list(aucs.values()))), 3), by=aucs,
                fpr=[0] + [round(float(v), 2) for v in FPR], tpr=[0] + [round(float(v), 3) for v in t])
roc = {}
for kind in ['rf', 'hgb']:
    fn, p = BEST[kind]; FF = FSETS[fn]
    mdl = (RandomForestClassifier(n_estimators=300, random_state=g['SEED'], **p) if kind == 'rf' else
           HistGradientBoostingClassifier(learning_rate=.03, early_stopping=False, random_state=g['SEED'], **p)).fit(a_[FF], grade(a_.ny.values))
    roc[kind] = macro(mdl.predict_proba(b_[FF]), mdl.classes_)
# 基準：只看航點（用訓練資料中該航點各等級的比例）
ytr = grade(a_.ny.values)
freq = {z: [float(np.mean(ytr[(a_.ap == z).values] == c)) for c in 'ABCD'] for z in AP}
roc['ap'] = macro(np.array([freq[z] for z in b_.ap]), 'ABCD')
out = dict(airports=AP, rows=rows, train=train, history=history, next=nxt, imp=imp, tree=node(0), roc=roc,
           ci={f'{k}|{r}': [round(float(x)*100,2) for x in v] for (k, r), v in g['CI'].items()})
with open(os.path.join(HERE, '..', 'public', 'data.js'), 'w', encoding='utf-8') as f:
    f.write('window.DATA=' + json.dumps(out, ensure_ascii=False, separators=(',', ':')) + ';')
print('GB test2', round(mape(PRED['測試集2']['gb'], EVAL['測試集2'].ny.values), 2), 'roc', {k: (v['auc'], v['by']) for k, v in roc.items()})
