# -*- coding: utf-8 -*-
"""下月旅客數預測 v2：讀取上一層資料夾的原始 Excel，輸出 新版建模數據_v2.xlsx"""
import glob, os, itertools, warnings
import numpy as np, pandas as pd, sklearn
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score, cohen_kappa_score
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(os.path.dirname(HERE), 'data')
SEED = 0
def T(y, m): return (y + 1911) * 12 + m - 1          # 民國年月 -> 月序號
def ym(t): return f'{t//12-1911}/{t%12+1}'

# ---------- 1. 旅客資料 ----------
raw = pd.read_excel(glob.glob(os.path.join(SRC, '11511*.xlsx'))[0])
AP = list(raw.columns[2:])
L = raw.melt(['年度', '月份'], AP, 'ap', 'y')
L['t'] = [T(a, b) for a, b in zip(L['年度'], L['月份'])]
Y = {(r.ap, r.t): r.y for r in L.itertuples()}

# ---------- 2. 假期資料（2015 年起） ----------
x = glob.glob(os.path.join(SRC, '11地*.xlsx'))[0]
h = pd.read_excel(x, '假期總表')
cal = pd.read_excel(x, '台灣辦公日曆', header=None)
k = cal.index[cal[0].astype(str) == '日期'][0]
cal.columns = cal.iloc[k]; cal = cal.iloc[k + 1:].dropna(subset=['日期']).copy()
cal['日期'] = pd.to_datetime(cal['日期'])
cal['t'] = cal['日期'].dt.year * 12 + cal['日期'].dt.month - 1
cal['off'] = (cal['狀態'] == '放假').astype(int)
def longest(s):
    best = cur = 0
    for v in s:
        cur = cur + 1 if v else 0; best = max(best, cur)
    return best
g = cal.groupby('t')
TW = {'tw_off': g.off.sum(), 'tw_long': g.off.apply(longest),
      'tw_cny': g['假期名稱'].apply(lambda s: int(s.fillna('').str.contains('春節|除夕').any())),
      'tw_hol': g['類型'].apply(lambda s: int(s.isin(['放假', '補假', '調整放假']).sum()))}
h['t'] = h['日期'].dt.year * 12 + h['日期'].dt.month - 1
h = h[h['類型'].isin(['放假', '補假', '調整放假', '放假（選舉）'])]
DST = {}
for a in AP:
    loc = [l for l in h['地點'].unique() if a[:2] in l]
    assert len(loc) == 1, (a, loc)
    DST[a] = h[h['地點'] == loc[0]].groupby('t')['日期'].nunique()

# ---------- 3. 樣本與特徵（一列 = 一機場 × 一個「被預測月份」） ----------
EXC = set(range(T(109, 2), T(112, 3) + 1))
def split_of(t):
    if T(100, 1) <= t <= T(106, 4) or T(112, 4) <= t <= T(113, 12): return '訓練集'
    if T(106, 5) <= t <= T(109, 1): return '測試集1'
    if T(114, 1) <= t <= T(114, 10): return '驗證集'
    if T(114, 11) <= t <= T(115, 10): return '測試集2'
    return None
def make_row(a, tg):
    b = tg - 1
    r = dict(ap=a, base=b, target=tg, y=Y[(a, b)], mom=Y[(a, b)] / Y[(a, b - 1)] - 1,
             lp=np.log(Y[(a, b)]), ms=np.sin(2*np.pi*(tg % 12+1)/12), mc=np.cos(2*np.pi*(tg % 12+1)/12),
             ny=Y.get((a, tg), np.nan), ly=Y.get((a, tg - 12), np.nan))
    has = tg >= 2015 * 12
    for n, s in TW.items(): r[n] = s.get(tg, 0) if has else 0
    r['dst_hol'] = DST[a].get(tg, 0) if has else 0
    r['has_hol'] = int(has)
    for z in AP: r['A_' + z] = float(z == a)
    return r
rows = []
for a in AP:
    for tg in range(T(100, 3), T(115, 10) + 1):
        if split_of(tg) is None or {tg - 1, tg - 2} & EXC: continue   # 本月、上月不可落在疫情段
        r = make_row(a, tg); r['ds'] = split_of(tg); rows.append(r)
D = pd.DataFrame(rows); D['g'] = D.ny / D.y
TR = D[D.ds == '訓練集']; VA = D[D.ds == '驗證集']; T1 = D[D.ds == '測試集1']; T2 = D[D.ds == '測試集2']
TRVA = pd.concat([TR, VA]); PRE = TR[TR.target <= T(106, 4)]
FIT = {'驗證集': TR, '測試集1': PRE, '測試集2': TRVA}
EVAL = {'驗證集': VA, '測試集1': T1, '測試集2': T2}
for n in EVAL: assert FIT[n].target.max() < EVAL[n].target.min(), '時間洩漏 ' + n

# ---------- 4. 模型 ----------
BASE = ['mom', 'lp', 'ms', 'mc'] + ['A_' + a for a in AP]
HOL = ['tw_off', 'tw_long', 'tw_cny', 'tw_hol', 'dst_hol', 'has_hol']
FSETS = {'基本': BASE, '基本+假期': BASE + HOL, '基本+季節指數': BASE + ['si'], '基本+假期+季節指數': BASE + HOL + ['si']}
def season_table(tr):
    return tr.assign(m=tr.target % 12).groupby(['ap', 'm']).g.mean().to_dict()
def add_si(tr, te):
    tab = season_table(tr)
    f = lambda d: d.assign(si=[tab[(a, t % 12)] for a, t in zip(d.ap, d.target)])
    return f(tr), f(te)
def reg(kind, p, F, tr, te):
    """回傳下月人數預測值（模型預測成長倍數，再乘回本月人數）"""
    tr, te = add_si(tr, te)
    if kind == 'gb':
        m = GradientBoostingRegressor(learning_rate=.03, random_state=SEED, **p).fit(tr[F], tr.g)
        return m.predict(te[F]) * te.y.values
    F = [c for c in F if not c.startswith('A_')]
    out = np.zeros(len(te))
    for a in AP:
        i = (te.ap == a).values; d = tr[tr.ap == a]
        if not i.any(): continue
        if kind == 'ridge':
            mu = d[F].mean(); sd = d[F].std(ddof=0).replace(0, 1)
            m = Ridge(**p).fit((d[F] - mu) / sd, d.g); out[i] = m.predict((te[i][F] - mu) / sd)
        else:
            m = DecisionTreeRegressor(random_state=SEED, **p).fit(d[F], d.g); out[i] = m.predict(te[i][F])
    return out * te.y.values
def grade(v): return np.where(v >= 200000, 'A', np.where(v >= 100000, 'B', np.where(v >= 50000, 'C', 'D')))
def clf(kind, p, F, tr, te):
    tr, te = add_si(tr, te)
    if kind == 'rf': m = RandomForestClassifier(n_estimators=300, random_state=SEED, **p)
    else: m = HistGradientBoostingClassifier(learning_rate=.03, early_stopping=False, random_state=SEED, **p)
    return m.fit(tr[F], grade(tr.ny.values)).predict(te[F])
def mape(p, a): return float(np.mean(np.abs(p - a) / a) * 100)

# ---------- 5. 只用驗證集挑特徵與參數 ----------
def grid(d): return [dict(zip(d, v)) for v in itertools.product(*d.values())]
GRIDS = {'ridge': grid({'alpha': [1, 3, 10, 30, 100]}),
         'tree': grid({'max_depth': [2, 3, 4], 'min_samples_leaf': [5, 8, 12, 20]}),
         'gb': grid({'n_estimators': [100, 200, 400], 'max_depth': [2, 3], 'min_samples_leaf': [1, 8, 20]}),
         'rf': grid({'max_depth': [3, 4, 6], 'min_samples_leaf': [5, 10]}),
         'hgb': grid({'max_leaf_nodes': [3, 7, 15], 'min_samples_leaf': [10, 20], 'max_iter': [100, 200]})}
BEST, LOG = {}, []
for kind, gr in GRIDS.items():
    best = None
    for (fn, F), p in itertools.product(FSETS.items(), gr):
        if kind in ('rf', 'hgb'):
            pred = clf(kind, p, F, TR, VA); sc = f1_score(grade(VA.ny.values), pred, average='macro'); key = -sc; met = 'Macro-F1'
        else:
            sc = mape(reg(kind, p, F, TR, VA), VA.ny.values); key = sc; met = 'MAPE(%)'
        LOG.append(dict(模型=kind, 特徵組=fn, 參數=str(p), 驗證指標=met, 驗證分數=round(float(sc), 4)))
        if best is None or key < best[0] - 1e-12: best = (key, fn, p)
    BEST[kind] = best[1:]

NAMES = {'M0': 'M0 持續性', 'SN': 'Seasonal Naive(12)', 'SG': '季節成長倍數法', 'ridge': '線性迴歸(Ridge)', 'gb': '梯度提升回歸', 'tree': '決策樹'}
def predict_all(tr, te):
    tab = season_table(tr)
    o = {'M0': te.y.values.astype(float), 'SN': te.ly.values.astype(float),
         'SG': np.array([y * tab[(a, t % 12)] for a, t, y in zip(te.ap, te.target, te.y)])}
    for k in ['ridge', 'gb', 'tree']: o[k] = reg(k, BEST[k][1], FSETS[BEST[k][0]], tr, te)
    return o
PRED = {n: predict_all(FIT[n], EVAL[n]) for n in EVAL}
TRAINPRED = {n: predict_all(FIT[n], FIT[n]) for n in EVAL}
CLS = {n: {k: clf(k, BEST[k][1], FSETS[BEST[k][0]], FIT[n], EVAL[n]) for k in ['rf', 'hgb']} for n in EVAL}
# 下月預測（115/11，尚無實際值）：用 115/10 以前全部可用資料
NEXT = pd.DataFrame([make_row(a, T(115, 11)) for a in AP])
NEXTP = predict_all(pd.concat([TRVA, T2]), NEXT)

# ---------- 6. 輸出 Excel ----------
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter as CL
OUT = os.path.join(HERE, '新版建模數據_v2.xlsx')
wb = Workbook(); wb.remove(wb.active)
def sheet(name, header, data, widths=None, fmt=None, note=None):
    ws = wb.create_sheet(name); ws.append(header)
    for r in data: ws.append(list(r))
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name='Arial', size=10); c.alignment = Alignment(vertical='top', wrap_text=True)
    for c in ws[1]:
        c.font = Font(name='Arial', size=10, bold=True, color='FFFFFF'); c.fill = PatternFill('solid', fgColor='1F4E79')
    for i, h_ in enumerate(header, 1):
        ws.column_dimensions[CL(i)].width = widths[i-1] if widths else 16
    for col, f in (fmt or {}).items():
        for r in range(2, ws.max_row + 1): ws[f'{col}{r}'].number_format = f
    ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
    if note:
        ws.append([]); ws.append([note]); ws.cell(ws.max_row, 1).font = Font(name='Arial', size=9, italic=True)
    return ws
DS = ['驗證集', '測試集1', '測試集2']
RK = ['M0', 'SN', 'SG', 'ridge', 'gb', 'tree']

counts = {n: (FIT[n], EVAL[n]) for n in DS}
sheet('1_說明', ['項目', '內容'], [
 ['目的', '以本月以前的資料，預測 10 個航點下個月的旅客數，並判斷等級 A~D'],
 ['資料來源', '11511監督式學習專案資料處理調整內容1204_已補齊.xlsx（旅客數）；11地假期辦公日曆與選舉日_2015-2026.xlsx（假期）'],
 ['旅客數定義', '交通部民用航空局《民航統計月報》表 33-1：臺灣桃園國際機場定期航班出境載客人數（不含包機；曼谷僅蘇凡納布）'],
 ['切分原則', '依「被預測月份」切分，不隨機；109/2~112/3 疫情段排除（本月與上月也不可落在該段）'],
 ['訓練集', f'100/1~106/4 與 112/4~113/12；實際可用樣本 {len(TR)} 列'],
 ['驗證集', f'114/1~114/10；{len(VA)} 列；只用它挑特徵與參數'],
 ['測試集1', f'106/5~109/1；{len(T1)} 列；只用 106/4 以前資料訓練（{len(PRE)} 列）'],
 ['測試集2', f'114/11~115/10；{len(T2)} 列；用訓練集+驗證集訓練（{len(TRVA)} 列），主要結論以此為準'],
 ['回歸目標', '模型預測「下月÷本月」成長倍數，再乘回本月人數'],
 ['等級切點', 'A≥200,000；B≥100,000；C≥50,000；D<50,000'],
 ['假期缺值', '假期檔自 2015/1 起；之前的假期欄位填 0，並以 has_hol=0 標記'],
 ['已移除特徵', 'rec（以 108 年同月為分母，早年樣本會用到未來資料）'],
 ['限制', '參數用 114 年驗證集挑選後，沿用到測試集1；故測試集1的參數選擇並非完全只用疫情前資訊'],
 ['限制2', '季節指數用訓練樣本的成長倍數計算，訓練集上的表現會略偏樂觀（測試集不受影響）'],
 ['環境', f'scikit-learn {sklearn.__version__}；隨機種子 {SEED}；以 GradientBoosting / HistGradientBoosting 代替 XGBoost / LightGBM；沒有使用 LSTM'],
], widths=[16, 110])

# 預測明細（公式）
det = []
for n in DS:
    e = EVAL[n]
    for i, (_, r) in enumerate(e.iterrows()):
        det.append([n, r.ap, ym(r.base), ym(r.target), r.y, r.ny] + [float(PRED[n][k][i]) for k in RK] + [None]*13 + [CLS[n]['rf'][i], CLS[n]['hgb'][i]])
N = len(det) + 1
for j, row in enumerate(det, 2):
    for m in range(6):
        row[12+m] = f'=ABS({CL(7+m)}{j}-F{j})/F{j}'
    for col, src in zip(range(18, 23), ['F', 'G', 'H', 'I', 'K']):
        row[col] = f'=IF({src}{j}>=200000,"A",IF({src}{j}>=100000,"B",IF({src}{j}>=50000,"C","D")))'
    del row[23:25]
head = ['資料集','航點','本月(民國)','被預測月份','本月人數','下月實際人數'] + ['預測_'+NAMES[k] for k in RK] + ['誤差率_'+NAMES[k] for k in RK] + ['實際等級','等級_M0','等級_SeasonalNaive','等級_季節成長倍數','等級_梯度提升切點','等級_隨機森林','等級_提升分類']
f = {c: '#,##0' for c in 'EFGHIJKL'}; f.update({c: '0.00%' for c in 'MNOPQR'})
dws = sheet('11_預測明細', head, det, widths=[10,13,11,11]+[14]*21, fmt=f)

def rg(c): return f"'11_預測明細'!${c}$2:${c}${N}"
ds_c = rg('A'); act = rg('F')
def grow_r2(n, pred, e):
    gp = pred / e.y.values; return 1 - np.sum((e.g - gp)**2) / np.sum((e.g - e.g.mean())**2)
def within_r2(pred, e):
    mean = e.groupby('ap').ny.transform('mean'); return 1 - np.sum((e.ny - pred)**2) / np.sum((e.ny - mean)**2)
rows_ = []
for n in DS:
    for m, k in enumerate(RK):
        j = len(rows_) + 2; P = rg(CL(7+m)); flag = f'({ds_c}=A{j})'
        rows_.append([n, NAMES[k], f'=COUNTIF({ds_c},A{j})', f'=AVERAGEIFS({rg(CL(13+m))},{ds_c},A{j})',
          f'=SUMPRODUCT({flag}*ABS({P}-{act}))/C{j}', f'=SQRT(SUMPRODUCT({flag}*({P}-{act})^2)/C{j})',
          f'=1-SUMPRODUCT({flag}*({P}-{act})^2)/SUMPRODUCT({flag}*({act}-AVERAGEIFS({act},{ds_c},A{j}))^2)',
          f'=1-D{j}/D{2+DS.index(n)*6}', round(float(grow_r2(n, PRED[n][k], EVAL[n])), 4), round(float(within_r2(PRED[n][k], EVAL[n])), 4)])
sheet('3_回歸總表', ['資料集','方法','筆數','MAPE','MAE(人次)','RMSE(人次)','R2','相對M0的MAPE改善','月成長率R2','航點內R2'], rows_,
      widths=[10,22,8,10,13,13,9,18,13,11], fmt={'D':'0.00%','E':'#,##0','F':'#,##0','G':'0.000','H':'0.0%','I':'0.000','J':'0.000'})

CK = [('M0','M0 持續性','T'),('SN','Seasonal Naive(12) 切點','U'),('SG','季節成長倍數法 切點','V'),('gbc','梯度提升回歸值切等級','W'),('rf','隨機森林分類','X'),('hgb','提升分類','Y')]
rows_ = []; clsm = {}
for n in DS:
    e = EVAL[n]; act_g = grade(e.ny.values)
    preds = {'M0': grade(PRED[n]['M0']), 'SN': grade(PRED[n]['SN']), 'SG': grade(PRED[n]['SG']), 'gbc': grade(PRED[n]['gb']), 'rf': CLS[n]['rf'], 'hgb': CLS[n]['hgb']}
    for k, lab, col in CK:
        j = len(rows_) + 2; flag = f'({ds_c}=A{j})'; p = preds[k]
        clsm[(n,k)] = (float(np.mean(p == act_g)), float(f1_score(act_g, p, average='macro')))
        rows_.append([n, lab, f'=COUNTIF({ds_c},A{j})', f'=SUMPRODUCT({flag}*({rg("S")}={rg(col)}))/C{j}', round(clsm[(n,k)][1], 4),
          round(float(cohen_kappa_score(act_g, p, weights='quadratic', labels=list('ABCD'))), 4),
          f'=SUMPRODUCT({flag}*ABS(CODE({rg("S")})-CODE({rg(col)})))/C{j}'])
sheet('4_分類總表', ['資料集','方法','筆數','準確率','Macro-F1','QWK','有序MAE'], rows_, widths=[10,26,8,10,11,9,10], fmt={'D':'0.0%','E':'0.000','F':'0.000','G':'0.000'})

rows_ = []
for n in DS:
    for k in [z for z in RK if z != 'SN']:      # Seasonal Naive 不需訓練，不列
        tr_, ev_ = FIT[n], EVAL[n]
        a = mape(TRAINPRED[n][k], tr_.ny.values) / 100; b = mape(PRED[n][k], ev_.ny.values) / 100
        j = len(rows_) + 2
        rows_.append([n, NAMES[k], a, b, f'=D{j}-C{j}', round(float(grow_r2(n, TRAINPRED[n][k], tr_)),4), round(float(grow_r2(n, PRED[n][k], ev_)),4)])
sheet('5_過擬合檢查', ['評估資料集','方法','訓練MAPE','評估MAPE','差距(評估-訓練)','訓練_月成長率R2','評估_月成長率R2'], rows_,
      widths=[12,22,11,11,16,16,16], fmt={'C':'0.00%','D':'0.00%','E':'+0.00%;-0.00%','F':'0.000','G':'0.000'},
      note='說明：M0 不需訓練，其訓練與評估的差異僅反映期間難易不同。Seasonal Naive 不需訓練，故不列。')

rng = np.random.default_rng(SEED); months = sorted(T2.target.unique())
idx = [np.where(T2.target.values == m)[0] for m in months]
draws = [np.concatenate([idx[i] for i in rng.integers(0, len(months), len(months))]) for _ in range(5000)]
ape = {k: np.abs(PRED['測試集2'][k] - T2.ny.values) / T2.ny.values for k in RK}
rows_ = []; CI = {}
for ref in ['M0','SG']:
    for k in ['SN','SG','ridge','gb','tree']:
        if k == ref: continue
        d = ape[ref] - ape[k]; lo, hi = np.percentile([d[i].mean() for i in draws], [2.5, 97.5])
        CI[(k,ref)] = (d.mean(), lo, hi)
        rows_.append([NAMES[k], NAMES[ref], float(d.mean()), float(lo), float(hi), '可區分（較好）' if lo > 0 else ('可區分（較差）' if hi < 0 else '無法區分')])
sheet('6_進步信賴區間', ['方法','比較對象','平均進步(百分點)','95%下界','95%上界','判讀'], rows_, widths=[22,22,18,10,10,18],
      fmt={c:'+0.00%;-0.00%' for c in 'CDE'}, note='測試集2；以「月份」為單位重抽樣 5,000 次。正值代表比比較對象誤差低。只有 12 個月，區間僅供參考。')

rows_ = []
for a in AP:
    j = len(rows_) + 2
    base = f'{ds_c},"測試集2",{rg("B")},A{j}'
    rows_.append([a] + [f'=AVERAGEIFS({rg(CL(13+m))},{base})' for m in range(6)] +
      [f'=SUMPRODUCT(({ds_c}="測試集2")*({rg("B")}=A{j})*(({rg(CL(7+m))}-{act})/{act}))/COUNTIFS({base})' for m in range(6)])
sheet('7_各航點_測試集2', ['航點'] + ['MAPE_'+NAMES[k] for k in RK] + ['偏差_'+NAMES[k] for k in RK], rows_, widths=[14]+[16]*12,
      fmt={**{c:'0.00%' for c in 'BCDEFG'}, **{c:'+0.00%;-0.00%' for c in 'HIJKLM'}}, note='偏差＝平均(預測-實際)/實際；正值代表高估。每航點只有 12 筆。')

rows_ = []
for m, k in enumerate(RK):
    j = len(rows_) + 2
    rows_.append([NAMES[k], f'=COUNTIFS({ds_c},"測試集2",{rg(CL(13+m))},"<=0.07")/COUNTIF({ds_c},"測試集2")',
      f'=COUNTIFS({ds_c},"測試集2",{rg(CL(13+m))},"<=0.1")/COUNTIF({ds_c},"測試集2")',
      float(np.median(ape[k])), float(np.percentile(ape[k],80)), float(np.percentile(ape[k],90)), float(ape[k].max())])
sheet('8_誤差分布_測試集2', ['方法','誤差±7%內比例','誤差±10%內比例','誤差中位數','80%樣本誤差不超過','90%樣本誤差不超過','最大誤差'], rows_,
      widths=[22,16,16,13,20,20,11], fmt={c:'0.0%' for c in 'BCDEFG'})

# 特徵重要度：訓練集擬合，驗證集做排列重要度
fn, p = BEST['gb']; F = FSETS[fn]; tr_, va_ = add_si(TR, VA)
mdl = GradientBoostingRegressor(learning_rate=.03, random_state=SEED, **p).fit(tr_[F], tr_.g)
score = lambda X: mape(mdl.predict(X) * va_.y.values, va_.ny.values) / 100
base_s = score(va_[F]); rng = np.random.default_rng(SEED)
groups = {c: [c] for c in F if not c.startswith('A_')}; groups['航點(10個虛擬變數)'] = [c for c in F if c.startswith('A_')]
imp = []
for name, cols in groups.items():
    vals = []
    for _ in range(30):
        X = va_[F].copy(); perm = rng.permutation(len(X)); X[cols] = X[cols].values[perm]; vals.append(score(X) - base_s)
    imp.append([name, float(sum(mdl.feature_importances_[F.index(c)] for c in cols)), float(np.mean(vals))])
imp.sort(key=lambda r: -r[2])
sheet('9_特徵重要度', ['特徵','模型內建重要度','排列重要度(MAPE增加)'], imp, widths=[24,18,22], fmt={'B':'0.000','C':'+0.00%;-0.00%'},
      note='梯度提升回歸。排列重要度＝打亂該特徵後驗證集 MAPE 增加量。重要度不代表因果。')

sel = {(k): (BEST[k][0], str(BEST[k][1])) for k in BEST}
for r in LOG: r['是否採用'] = '是' if sel[r['模型']] == (r['特徵組'], r['參數']) else ''
sheet('10_調參紀錄', list(LOG[0]), [r.values() for r in LOG], widths=[8,20,62,12,10,10])

sheet('12_下月預測_115年11月', ['航點','115/10實際人數'] + ['預測_'+NAMES[k] for k in RK],
      [[a, NEXT.y.iloc[i]] + [float(NEXTP[k][i]) for k in RK] for i, a in enumerate(AP)], widths=[14,16]+[20]*6,
      fmt={c:'#,##0' for c in 'BCDEFGH'}, note='尚無實際值可核對；使用 115/10 以前全部樣本訓練。公布 115/11 實際值後可做真正的事前檢驗。')

# ---------- 7. 測試 ----------
CHK = []
def chk(name, ok, detail): CHK.append([name, '通過' if ok else '未通過', detail])
chk('原始資料 190 個月 × 10 航點、無重複', len(raw)==190 and len(AP)==10 and not raw[['年度','月份']].duplicated().any(), f'{len(raw)} 列')
for n in DS: chk(f'{n}：訓練最晚月份早於評估最早月份', FIT[n].target.max() < EVAL[n].target.min(), f'{ym(FIT[n].target.max())} < {ym(EVAL[n].target.min())}')
used = pd.concat([D.target, D.base, D.base-1]); chk('樣本的目標、本月、上月皆不在疫情段', not used.isin(EXC).any(), '109/2~112/3')
chk('測試集2 為 12 個月、120 列', len(T2)==120 and T2.target.nunique()==12, f'{T2.target.nunique()} 個月、{len(T2)} 列')
chk('明細實際值與原始檔一致', all(r.ny == Y[(r.ap, r.target)] for r in D.itertuples()), f'{len(D)} 列逐筆比對')
chk('Seasonal Naive 等於原始檔去年同月', all(v == Y[(a, t-12)] for n in DS for v, a, t in zip(PRED[n]['SN'], EVAL[n].ap, EVAL[n].target)), '逐筆比對')
chk('特徵不含 rec 與目標值', not any(c in F_ for F_ in FSETS.values() for c in ['rec','ny','g']), '檢查特徵清單')
again = predict_all(FIT['測試集2'], EVAL['測試集2'])
chk('重跑結果一致（可重現）', all(np.allclose(again[k], PRED['測試集2'][k]) for k in RK), '測試集2 重新訓練比對')
future = TRVA.copy()
chk('資訊：訓練+驗證中沒有假期資料的列數', True, f'{int((future.has_hol==0).sum())} / {len(future)}')
sheet('13_測試紀錄', ['檢查項目','結果','內容'], CHK, widths=[44,10,40])
EXPECT = {(n, NAMES[k]): mape(PRED[n][k], EVAL[n].ny.values)/100 for n in DS for k in RK}

# ---------- 8. 欄位解釋 ----------
M = []
def fd(s, c, m, how=''): M.append([s, c, m, how])
for k, t_, h_ in [('M0','下月＝本月','本月人數'),('SN','下月＝去年同月','被預測月份往前 12 個月'),('SG','本月 × 同航點同月份的歷史平均成長倍數','只用訓練樣本計算'),('ridge','每個航點各一個線性模型', f'特徵組：{BEST["ridge"][0]}；{BEST["ridge"][1]}'),('gb','10 航點合併的梯度提升', f'特徵組：{BEST["gb"][0]}；{BEST["gb"][1]}'),('tree','每個航點各一棵決策樹', f'特徵組：{BEST["tree"][0]}；{BEST["tree"][1]}')]:
    fd('方法', NAMES[k], t_, h_)
fd('方法','隨機森林分類','直接預測 A~D', f'特徵組：{BEST["rf"][0]}；{BEST["rf"][1]}；300 棵')
fd('方法','提升分類','直接預測 A~D', f'特徵組：{BEST["hgb"][0]}；{BEST["hgb"][1]}')
fd('方法','梯度提升回歸值切等級','把預測人數套用等級切點','')
for c, m_, how in [('mom','本月月增率','本月÷上月-1'),('lp','本月人數取自然對數','代表航點目前規模'),('ms、mc','被預測月份的季節位置','月份的正弦、餘弦'),('A_航點','航點虛擬變數','合併模型區分航點'),('si','季節指數','訓練樣本中同航點同月份的平均成長倍數'),('tw_off','台灣當月放假總天數','含週末'),('tw_long','台灣當月最長連休天數',''),('tw_cny','當月是否含春節','0/1'),('tw_hol','台灣當月國定假日天數','不含週末'),('dst_hol','目的地當月假日天數',''),('has_hol','該月是否有假期資料','2015 年起=1')]:
    fd('特徵', c, m_, how)
for c, m_, how in [('MAPE','平均百分比誤差，越低越好','平均(|預測-實際|÷實際)'),('MAE','平均絕對誤差(人次)',''),('RMSE','均方根誤差(人次)，對大誤差敏感',''),('R2','解釋實際人數變異的比例；受航點規模差異墊高',''),('相對M0的MAPE改善','誤差比 M0 少幾成','1-MAPE÷M0的MAPE'),('月成長率R2','解釋「下月變化幅度」的能力；不受規模影響','對成長倍數計算；可為負'),('航點內R2','扣除各航點平均後的解釋力','可為負'),('偏差','正值=平均高估，負值=平均低估',''),('準確率','等級判對比例',''),('Macro-F1','四個等級 F1 的平均，各等級權重相同','0~1'),('QWK','二次加權 Kappa，錯越遠扣越多','-1~1'),('有序MAE','平均差幾個等級','0 最好'),('95%下界/上界','進步幅度的不確定範圍；跨過 0 代表無法區分','')]:
    fd('指標', c, m_, how)
for s, cols in [('11_預測明細', [('資料集','該列屬於哪個評估集'),('航點','目的地機場'),('本月(民國)','做預測時手上最新月份'),('被預測月份','要預測的月份'),('本月人數','本月旅客數'),('下月實際人數','答案'),('預測_*','各方法預測人數'),('誤差率_*','該筆絕對百分比誤差(公式)'),('等級_*','依切點或分類模型得到的 A~D')]),
                ('10_調參紀錄', [('模型','ridge/tree/gb/rf/hgb'),('特徵組','使用哪組特徵'),('參數','模型超參數'),('驗證指標','回歸用 MAPE，分類用 Macro-F1'),('驗證分數','驗證集上的結果'),('是否採用','最後選用的組合')]),
                ('其他工作表', [('筆數','納入計算的樣本數'),('訓練MAPE/評估MAPE','同一模型在訓練與評估資料的誤差'),('模型內建重要度','分裂時降低誤差的貢獻比例'),('排列重要度','打亂特徵後誤差增加量'),('誤差±7%內比例','絕對誤差不超過 7% 的樣本比例')])]:
    for c, m_ in cols: fd(s, c, m_)
sheet('2_欄位解釋', ['類別/工作表','欄位或名稱','意義','計算方式或備註'], M, widths=[14,24,52,62])
# ---------- 8b. Seasonal Naive 3/6/12 獨立比較（不併入基礎比較） ----------
ws = wb.create_sheet('14_SeasonalNaive比較')
MS = [3, 6, 12]; DET = 24
det_rows = [[n, r.ap, ym(r.target), r.ny] + [Y[(r.ap, r.target - m)] for m in MS] for n in DS for r in EVAL[n].itertuples()]
last = DET + len(det_rows)
R = lambda c: f'${c}${DET+1}:${c}${last}'
ws.append(['彙總（MAPE，越小越好）']); ws.append(['資料集', 'Seasonal Naive(3)', 'Seasonal Naive(6)', 'Seasonal Naive(12)'])
for i, n in enumerate(DS):
    j = 3 + i
    ws.append([n] + [f'=AVERAGEIFS({R(c)},{R("A")},$A{j})' for c in 'HIJ'])
ws.append([]); ws.append(['各航點（測試集2）']); ws.append(['航點', 'Seasonal Naive(3)', 'Seasonal Naive(6)', 'Seasonal Naive(12)'])
for i, a in enumerate(AP):
    j = 9 + i
    ws.append([a] + [f'=AVERAGEIFS({R(c)},{R("A")},"測試集2",{R("B")},$A{j})' for c in 'HIJ'])
ws.append([]); ws.append(['說明：Seasonal Naive(m)＝被預測月份往前 m 個月的人數。3、6 個月僅供參考比較，基礎比較只用 12 個月。'])
while ws.max_row < DET - 1: ws.append([''])
ws.append(['資料集', '航點', '被預測月份', '實際人數', '預測_SN3', '預測_SN6', '預測_SN12', '誤差率_SN3', '誤差率_SN6', '誤差率_SN12'])
for r in det_rows:
    j = ws.max_row + 1
    ws.append(r + [f'=ABS({c}{j}-$D{j})/$D{j}' for c in 'EFG'])
for row in ws.iter_rows():
    for c in row: c.font = Font(name='Arial', size=10)
for hr in (2, 8, DET):
    for c in ws[hr]:
        if c.value: c.font = Font(name='Arial', size=10, bold=True, color='FFFFFF'); c.fill = PatternFill('solid', fgColor='1F4E79')
for c in ('A1', 'A7'): ws[c].font = Font(name='Arial', size=11, bold=True)
for r_ in list(range(3, 6)) + list(range(9, 19)):
    for c in 'BCD': ws[f'{c}{r_}'].number_format = '0.00%'
for r_ in range(DET + 1, last + 1):
    for c in 'DEFG': ws[f'{c}{r_}'].number_format = '#,##0'
    for c in 'HIJ': ws[f'{c}{r_}'].number_format = '0.00%'
for c, w in zip('ABCDEFGHIJ', [16, 19, 19, 19, 12, 12, 12, 13, 13, 13]): ws.column_dimensions[c].width = w

order = sorted(wb.sheetnames, key=lambda s: int(s.split('_')[0])); wb._sheets = [wb[s] for s in order]
wb.save(OUT)

if __name__ == '__main__':
    print('BEST', BEST)
    for c in CHK: print(c)
    for k, v in EXPECT.items(): print(k, round(v*100, 2))
    print('CLS', {k: (round(a,3), round(b,3)) for k,(a,b) in clsm.items()})
    print('CI', {k: tuple(round(float(x)*100,2) for x in v) for k,v in CI.items()})
