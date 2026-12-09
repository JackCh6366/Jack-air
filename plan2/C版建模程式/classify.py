"""任務三：次月等級 ABCD 分類
A ≥ 20萬、B 10–20萬、C 5–10萬、D < 5萬；資料 100/01–115/10，排除疫情期 109/02–112/03
切分沿用任務一：訓練 100/01–106/12、測試 107/01–109/01、驗證 112/04–115/10
"""
import pickle
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import ml_models as M
from common import *

P = M.P.copy()
ORD = {g: i for i, g in enumerate(GRADES)}          # D0 C1 B2 A3
P["g_ord"] = P["grade"].map(ORD)
P["gp_ord"] = P["g_prev"].map(ORD)
for i, th in enumerate(GRADE_TH):
    P[f"dist{i}"] = P["l1"] - np.log(th)              # 上月量距各門檻（log）
CLS_FEATS = M.CITY_D + ["gp_ord", "l1", "dist0", "dist1", "dist2", "f_mom1", "f_mom2",
                        "s_lagstep", "s_stlstep", "s_stlidx", "s_peak", "s_off"] + M.MON_D + \
            HOL_GROUPS["G4 春節(台灣+目的地)"] + HOL_GROUPS["G5 目的地假日天數"]

def frames(prot):
    tr, ev = M.FR[prot]
    tr = tr.merge(P[["city", "t", "g_ord", "gp_ord", "dist0", "dist1", "dist2"]], on=["city", "t"])
    ev = ev.merge(P[["city", "t", "g_ord", "gp_ord", "dist0", "dist1", "dist2"]], on=["city", "t"])
    return tr.dropna(subset=CLS_FEATS + ["g_ord"]), ev

FR = {k: frames(k) for k in ["test", "valid"]}
fc_tr, fc_ev = M.FR_FC
fc_tr = fc_tr.merge(P[["city", "t", "g_ord", "gp_ord", "dist0", "dist1", "dist2"]], on=["city", "t"]).dropna(subset=CLS_FEATS + ["g_ord"])
fc_ev = fc_ev.merge(P[["city", "t", "gp_ord", "dist0", "dist1", "dist2"]], on=["city", "t"])

class Ordinal:
    """Frank & Hall 有序分類：3 個二元邏輯斯迴歸估計 P(y > k)"""
    def fit(self, X, y, sample_weight=None):
        self.ms = [make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, (y > k).astype(int)) for k in range(3)]
        return self
    def predict_proba(self, X):
        g = np.column_stack([m.predict_proba(X)[:, 1] for m in self.ms])
        g = np.minimum.accumulate(g, axis=1)
        p = np.column_stack([1 - g[:, 0], g[:, 0] - g[:, 1], g[:, 1] - g[:, 2], g[:, 2]])
        return np.clip(p, 0, 1)
    def predict(self, X):
        return self.predict_proba(X).argmax(1)

class XGBWrap:
    """XGBoost 需要連續的類別代碼；訓練資料若缺某級仍保留 4 欄機率"""
    def __init__(self):
        self.m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                               min_child_weight=3, random_state=42, n_jobs=-1, verbosity=0)
    def fit(self, X, y, sample_weight=None):
        self.cls = np.sort(np.unique(y)); mp = {c: i for i, c in enumerate(self.cls)}
        self.m.fit(X, np.vectorize(mp.get)(y), sample_weight=sample_weight); return self
    def predict_proba(self, X):
        p = np.zeros((len(X), 4)); p[:, self.cls] = self.m.predict_proba(X); return p
    def predict(self, X):
        return self.predict_proba(X).argmax(1)

class Wrap:
    def __init__(self, m): self.m = m
    def fit(self, X, y, sample_weight=None):
        self.m.fit(X, y, **({"sample_weight": sample_weight} if sample_weight is not None else {}))
        self.cls = self.m.classes_ if hasattr(self.m, "classes_") else self.m[-1].classes_; return self
    def predict_proba(self, X):
        p = np.zeros((len(X), 4)); p[:, self.cls] = self.m.predict_proba(X); return p
    def predict(self, X): return self.predict_proba(X).argmax(1)

CLFS = {
    "多元邏輯斯迴歸": lambda: Wrap(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))),
    "隨機森林分類": lambda: Wrap(RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1)),
    "XGBoost分類": lambda: XGBWrap(),
    "有序邏輯斯(Frank-Hall)": lambda: Ordinal(),
}

def clf_metrics(y, p, prev):
    y, p, prev = np.asarray(y), np.asarray(p), np.asarray(prev)
    err = y != p
    chg = y != prev
    return {"準確率": accuracy_score(y, p), "MacroF1": f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0),
            "錯誤數": int(err.sum()), "相鄰錯誤占比": (np.abs(y - p)[err] == 1).mean() if err.any() else 1.0,
            "跨2級錯誤數": int((np.abs(y - p) >= 2).sum()),
            "等級變動月數": int(chg.sum()), "變動月準確率": (y[chg] == p[chg]).mean() if chg.any() else np.nan}

def run(name, mk, tr, ev):
    sw = compute_sample_weight("balanced", tr.g_ord) if name == "XGBoost分類" else None
    m = mk().fit(tr[CLS_FEATS].values, tr.g_ord.values.astype(int), sample_weight=sw)
    return m.predict(ev[CLS_FEATS].fillna(0).values), m.predict_proba(ev[CLS_FEATS].fillna(0).values), m

if __name__ == "__main__":
    ml = pickle.load(open("out_ml.pkl", "rb"))
    rows, preds, cms, probs = [], [], {}, {}
    for prot in ["test", "valid"]:
        tr, ev = FR[prot]
        y, prev = ev.g_ord.values.astype(int), ev.gp_ord.values.astype(int)
        cand = {"基準：上月等級": prev}
        mode = tr.groupby("city").g_ord.agg(lambda s: s.value_counts().index[0])
        cand["基準：機場眾數"] = ev.city.map(mode).values
        for mdl in ["V1|Ridge+RF平均|任務二 假日＋季節篩選", "V2|XGBoost|任務二 假日＋季節篩選"]:
            pr = ml["preds"]; d = pr[(pr.model == mdl) & (pr.protocol == prot)].set_index(["city", "t"]).pred
            cand[f"迴歸再分級({mdl.split('|')[0]} {mdl.split('|')[1]})"] = np.array(
                [ORD[grade(v)] for v in d.reindex(list(zip(ev.city, ev.t))).values])
        for name, mk in CLFS.items():
            p, pp, _ = run(name, mk, tr, ev)
            cand[name] = p
            probs[(prot, name)] = pp
        for name, p in cand.items():
            r = {"模型": name, "集合": prot, **clf_metrics(y, p, prev)}
            if prot == "valid":
                for k, rng in [("A", VALID_A), ("B", VALID_B)]:
                    m = in_rng(ev.t, rng).values
                    r[f"準確率_{k}"] = accuracy_score(y[m], p[m])
                    r[f"MacroF1_{k}"] = f1_score(y[m], p[m], average="macro", labels=[0, 1, 2, 3], zero_division=0)
            rows.append(r)
            cms[(prot, name)] = confusion_matrix(y, p, labels=[3, 2, 1, 0])
            preds.append(ev[["city", "t", "y"]].assign(actual=y, pred=p, protocol=prot, model=name))
    # 驗證期每月重訓
    trv, evv = FR["valid"]
    for name, mk in CLFS.items():
        ps = []
        for t in sorted(evv.t.unique()):
            tr2 = pd.concat([trv, evv[evv.t < t]]); e = evv[evv.t == t]
            p, _, _ = run(name, mk, tr2, e)
            ps.append(e[["city", "t", "y", "g_ord", "gp_ord"]].assign(pred=p))
        ps = pd.concat(ps)
        rows.append({"模型": name, "集合": "valid_refit", **clf_metrics(ps.g_ord.astype(int), ps.pred, ps.gp_ord.astype(int))})
    R = pd.DataFrame(rows)
    # 分布
    dist = P[P.set.isin(["train", "test", "valid"])].groupby(["set", "grade"]).size().unstack(fill_value=0)[["A", "B", "C", "D"]]
    city_dist = P[P.set.isin(["train", "test", "valid"])].groupby(["city", "set"]).grade.agg(lambda s: "、".join(f"{k}{v}" for k, v in s.value_counts().sort_index().items())).unstack()[["train", "test", "valid"]]
    # 115/11 預測（以至 115/10 全部非疫情資料重訓）
    fc = fc_ev[["city"]].copy()
    fc["115/10實際"] = P[P.t == VALID[1]].set_index("city").y.reindex(fc.city).values
    fc["115/10等級"] = P[P.t == VALID[1]].set_index("city").grade.reindex(fc.city).values
    for name, mk in CLFS.items():
        p, pp, _ = run(name, mk, fc_tr, fc_ev)
        fc[name] = [GRADES[i] for i in p]
        if name == "隨機森林分類":
            for i, g in enumerate(GRADES):
                fc[f"RF P({g})"] = pp[:, i].round(3)
    probs_df = {k: pd.DataFrame(v, columns=list("DCBA")).assign(city=FR[k[0]][1].city.values, t=FR[k[0]][1].t.values) for k, v in probs.items()}
    pickle.dump({"results": R, "probs": probs_df, "cm": cms, "preds": pd.concat(preds), "dist": dist, "city_dist": city_dist, "fcst": fc, "feats": CLS_FEATS}, open("out_cls.pkl", "wb"))
    pd.set_option("display.width", 250)
    print(dist); print(city_dist)
    print(R.round(3).to_string())
    print(fc.to_string())
