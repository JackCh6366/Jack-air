# -*- coding: utf-8 -*-
"""產出『重建後建模結果.xlsx』與圖表，全部只寫入 重建後程式生成資料/。
用法：python report.py            # 全部重算（約 1–2 分鐘）
      python report.py --cache    # 使用 _cache 內已算好的結果，只重新出表出圖"""
import sys, datetime
from models import *
import classify as K
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

USE_CACHE = '--cache' in sys.argv
CACHE = os.path.join(OUT, '_cache')
V2 = os.path.join(ROOT, 'P版建模結果_v2.xlsx')          # 只讀取，用來對照
REBUILD_DATE = '2026-12-10'
plt.rcParams.update({'font.sans-serif': ['Microsoft JhengHei', 'Noto Sans CJK TC', 'Noto Sans CJK JP', 'PingFang TC', 'DejaVu Sans'],
                     'axes.unicode_minus': False, 'figure.facecolor': '#f4f4f0', 'axes.facecolor': '#f4f4f0',
                     'axes.grid': True, 'grid.alpha': .25, 'axes.spines.top': False, 'axes.spines.right': False})
C_BLUE, C_RED, C_GRAY = '#1f4e79', '#c00000', '#bfbfbf'


def cp(name): return os.path.join(CACHE, name)


def compute():
    if USE_CACHE and all(os.path.exists(cp(f)) for f in ('one_step.pkl', 'multi_step.pkl', 'ablation.pkl', 'forecast.pkl', 'task2.pkl', 'cm.pkl', 'nxt.pkl')):
        return tuple(pd.read_pickle(cp(f)) for f in ('one_step.pkl', 'multi_step.pkl', 'ablation.pkl', 'forecast.pkl', 'task2.pkl', 'cm.pkl', 'nxt.pkl'))
    os.makedirs(CACHE, exist_ok=True)
    df, stat, _ = run_one_step()
    ms = run_multi_step(stat); ab = feature_ablation(); fc = forecast_next(stat)
    t2, cm, nxt, _ = K.run_task2(df)
    for n, o in (('one_step', df), ('multi_step', ms), ('ablation', ab), ('forecast', fc), ('task2', t2), ('cm', cm), ('nxt', nxt)):
        o.to_pickle(cp(n + '.pkl'))
    return df, ms, ab, fc, t2, cm, nxt


# ======================================================================== 表格
def overall_table(df):
    te = df[df.集合 == 'test']; va = df[df.集合 == 'valid']; vc = va[va.年月 >= VALID_CLEAN]
    return pd.DataFrame({'模型': MODELS1,
                         '測試集107/01–109/01': [ape(te['實際值'], te[m]).mean() for m in MODELS1],
                         '驗證集112/03–115/10': [ape(va['實際值'], va[m]).mean() for m in MODELS1],
                         '驗證集113/03後': [ape(vc['實際值'], vc[m]).mean() for m in MODELS1]})


def per_airport(df, sp):
    rows = []
    for c in CITIES:
        for m in MODELS1:
            d = df[(df.集合 == sp) & (df.城市 == c)]
            rows.append({'集合': {'test': '測試集107/01–109/01', 'valid': '驗證集112/03–115/10'}[sp], '機場': c, '模型': m, **metrics(d['實際值'], d[m])})
    return pd.DataFrame(rows)


def multi_tables(ms):
    cols = list(ms.columns[4:]); rows = []
    for h, g in ms.groupby('h'):
        for m in cols:
            e = g[m] - g['實際值']
            rows.append({'預測期數h': h, '模型': m, 'MAPE(%)': ape(g['實際值'], g[m]).mean(), 'MAE': e.abs().mean(), 'RMSE': np.sqrt((e ** 2).mean()), '筆數': len(g)})
    ov = pd.DataFrame(rows)
    pa = []
    for (h, c), g in ms.groupby(['h', '城市']):
        pa.append({'預測期數h': h, '機場': c, **{m + '_MAPE': ape(g['實際值'], g[m]).mean() for m in
                   ['上期Naive', 'ETS(遞迴)', 'SARIMAX(遞迴)', 'Ridge(直接多步)', 'RandomForest(直接多步)', 'ETS+SARIMAX+RF平均']}})
    pa = pd.DataFrame(pa); pa['_o'] = pa['機場'].map({c: i for i, c in enumerate(CITIES)})
    return ov, pa.sort_values(['預測期數h', '_o']).drop(columns='_o')


def mase_table(df):
    va = df[df.集合 == 'valid']; rows = []
    for c in CITIES:
        s = WIDE[c][:LAST]; d = va[va.城市 == c]
        mae = (d['四模型平均'] - d['實際值']).abs().mean()
        sn = (s - s.shift(12)).abs().mean(); nv = (s - s.shift(1)).abs().mean()
        rows.append({'機場': c, '四模型平均MAE(驗證)': mae, '季節Naive樣本內MAE': sn, '上月Naive樣本內MAE': nv, 'MASE(季節)': mae / sn, 'MASE(上月)': mae / nv})
    return pd.DataFrame(rows)


def normality():
    rows = []
    for c in CITIES:
        s = WIDE[c][:LAST]; s = s[~((s.index >= P('2020-02')) & (s.index <= P('2023-02')))]; ls = np.log(s)
        rows.append({'機場': c, '月數': len(s), '平均': s.mean(), '中位數': s.median(), '標準差': s.std(), '最小': s.min(), '最大': s.max(),
                     '偏度': stats.skew(s), '峰度': stats.kurtosis(s), 'Shapiro p(原始)': stats.shapiro(s)[1],
                     '偏度(對數)': stats.skew(ls), '峰度(對數)': stats.kurtosis(ls), 'Shapiro p(對數)': stats.shapiro(ls)[1]})
    return pd.DataFrame(rows)


def v2_compare(ov, ms):
    """與 v2 結果表對照（只讀）。通過標準：整體 MAPE 差距在 ±1 個百分點內。"""
    if not os.path.exists(V2): return None
    old = pd.read_excel(V2, sheet_name='3.任務一整體MAPE'); rows = []
    for _, r in ov.iterrows():
        o = old[old['模型'] == r['模型']]
        if o.empty: continue
        for col in ov.columns[1:]:
            a, b = float(r[col]), float(o.iloc[0][col])
            rows.append({'項目': f'任務一 {r["模型"]}', '集合': col, 'v2': round(b, 2), '重建版': round(a, 2), '差(重建-v2)': round(a - b, 2), '通過(±1)': '是' if abs(a - b) <= 1 else '否'})
    om = pd.read_excel(V2, sheet_name='9.多步預測(整體)')
    for h, g in ms.groupby('h'):
        a = ape(g['實際值'], g['ETS+SARIMAX+RF平均']).mean(); o = om[(om['預測期數h'] == h) & om['模型'].str.contains('ETS\\+SARIMAX', regex=True)]
        if len(o):
            b = float(o.iloc[0]['MAPE(%)']); rows.append({'項目': '多步預測 ETS+SARIMAX+RF平均', '集合': f'h={h}', 'v2': round(b, 2), '重建版': round(a, 2), '差(重建-v2)': round(a - b, 2), '通過(±1)': '是' if abs(a - b) <= 1 else '否'})
    return pd.DataFrame(rows)


def write_excel(df, ms, ab, fc, t2, cm, nxt, ov, cmpv2):
    fc = fc.copy(); fc['任務二版本A預測等級'] = fc['機場'].map(nxt)
    va = df[df.集合 == 'valid']
    best = ov.set_index('模型')
    ovm, pam = multi_tables(ms); ma = mase_table(df); nm = normality()
    h_avg = {h: ape(g['實際值'], g['ETS+SARIMAX+RF平均']).mean() for h, g in ms.groupby('h')}
    n_pass = int((cmpv2['通過(±1)'] == '是').sum()) if cmpv2 is not None else 0
    n_all = len(cmpv2) if cmpv2 is not None else 0
    concl = pd.DataFrame([
        ('資料', '曼谷為「曼谷蘇凡納布」單一機場口徑；使用 數據資料/ 內 1204_已補齊 與假期日曆'),
        ('任務一（驗證集）', '、'.join(f'{m} {best.loc[m, "驗證集112/03–115/10"]:.2f}%' for m in ['ETS+SARIMAX', 'SARIMAX', '四模型平均', '上月Naive'])),
        ('任務一較乾淨區間(113/03後)', '、'.join(f'{m} {best.loc[m, "驗證集113/03後"]:.2f}%' for m in ['四模型平均', 'Ridge', 'SARIMAX'])),
        ('任務一測試集', '、'.join(f'{m} {best.loc[m, "測試集107/01–109/01"]:.2f}%' for m in ['四模型平均', 'ETS+SARIMAX', 'SARIMAX'])),
        ('多步預測', '、'.join(f'h={h} {v:.2f}%' for h, v in h_avg.items()) + '（ETS+SARIMAX+RF平均）'),
        ('任務二（測試集）', '、'.join(f'{r.模型}({r.版本[:3]}) 準確率{r.準確率:.3f}/F1 {r.MacroF1:.3f}' for r in t2[(t2.集合 == 'test')].head(3).itertuples())),
        ('與 v2 對照', f'{n_pass}/{n_all} 項在 ±1 個百分點內；詳見工作表「0.重建對照v2」'),
        ('注意', '本檔為重建結果，原程式遺失；模型參數為推測值，詳見 README 與工作表 A.重建說明'),
    ], columns=['項目', '結論'])
    settings = pd.DataFrame([
        ('ETS', 'Holt-Winters 加法趨勢(阻尼)＋加法季節(12)，取對數(log)；訓練期估參後固定，只更新狀態做一步預測', '已知(v2)：結構；推測：初始化 estimated'),
        ('SARIMAX', '(0,1,1)×(0,1,1,12)＋春節月、平日假日天數、連假次數；取對數', '已知(v2)'),
        ('Ridge', '跨機場合併；標準化＋RidgeCV(alpha 0.01–1000)；目標＝ln(1+y_τ)−ln(1+y_o)；特徵=base+日曆+機場虛擬變數', '推測：alpha 與目標形式'),
        ('RandomForest', '500 棵樹、min_samples_leaf=2、max_features=0.5、random_state=42；同 Ridge 特徵與目標', '推測：全部超參數'),
        ('疫情期處理', '移除 109/02–112/01 共36個月(3×12)後接上 112/02，保持月份相位；112/02 僅用於狀態更新', 'v2 文字寫 109/02–111/12，但 36 個月且保持相位只能是 109/02–112/01，採此解讀'),
        ('訓練／評估', '測試：100/01–106/12 估參，評估 107/01–109/01；驗證：100/01–109/01 估參，評估 112/03–115/10；一步預測', '已知(v2)'),
        ('多步預測', 'ETS／SARIMAX 遞迴；Ridge／RF 每個 h 各訓練直接模型；目標月 112/09–115/10', '已知(v2)'),
        ('任務二', '版本A：自身落後值＋日曆＋上月/去年同月等級；版本B：不用自身近期落後值，改用同月其他機場資訊；LogReg／RF／HistGB', '推測：版本A/B 的特徵內容'),
        ('未重建', '2.曼谷新舊比較、2b.整體新舊比較、12.離群值處理實驗、12b、圖15（曼谷新舊版本比較）、PDF 說明', '需舊口徑資料或原實驗設定'),
    ], columns=['項目', '設定', '來源／備註'])
    note = pd.DataFrame([
        ('重建日期', REBUILD_DATE), ('重建原因', '原 CP版程式（common/features/models/classify/report.py）遺失，依 P版建模結果_v2.xlsx 的設定重寫'),
        ('程式位置', 'P版程式/CP版程式_重建/'), ('產出位置', '重建後程式生成資料/（原 P版圖表、原結果檔均未改動）'),
        ('重建內容', 'prep2.py(修正路徑)、common.py、features.py、models.py、classify.py、report.py、README.md'),
        ('驗證標準', '主要模型整體 MAPE 與 v2 差在 ±1 個百分點內；結果見 0.重建對照v2'),
    ], columns=['項目', '內容'])
    path = os.path.join(OUT, '重建後建模結果.xlsx')
    detail = df.copy(); detail['年月'] = detail['年月'].astype(str)
    with pd.ExcelWriter(path, engine='xlsxwriter') as w:
        def put(name, d, **kw):
            d = d.copy()
            for c in d.columns:
                if d[c].dtype.kind == 'f': d[c] = d[c].round(2)
            d.to_excel(w, sheet_name=name, index=False, **kw)
            ws = w.sheets[name]; hdr = w.book.add_format({'bold': True, 'bg_color': '#dde6f0', 'border': 1})
            for j, c in enumerate(d.columns):
                ws.write(0, j, c, hdr); ws.set_column(j, j, max(10, min(44, len(str(c)) * 2 + 2)))
            ws.freeze_panes(1, 0)
        if cmpv2 is not None: put('0.重建對照v2', cmpv2)
        put('1.結論', concl); w.sheets['1.結論'].set_column(1, 1, 110)
        put('3.任務一整體MAPE', ov)
        put('4.各機場MAPE(驗證)', va.groupby('城市')[MODELS1].apply(lambda g: pd.Series({m: ape(va.loc[g.index, '實際值'], g[m]).mean() for m in MODELS1})).reindex(CITIES).reset_index().rename(columns={'城市': '機場'}))
        put('5.各機場指標(驗證)', per_airport(df, 'valid')); put('5b.各機場指標(測試)', per_airport(df, 'test'))
        put('6.指標說明', pd.DataFrame([('MAPE', '平均絕對百分比誤差', '跨機場可直接比較'), ('MAE', '平均絕對誤差（人次）', '平均每月差幾人'),
                                       ('RMSE', '均方根誤差（人次）', '對大錯誤敏感'), ('偏誤_平均誤差/偏誤率_ME', '預測−實際的平均', '負＝低估，正＝高估'),
                                       ('sMAPE', '對稱式MAPE', '與MAPE接近代表沒有極端低值問題')], columns=['指標', '定義', '解讀']))
        put('7.逐月預測明細', detail)
        put('8.模型設定', settings); w.sheets['8.模型設定'].set_column(1, 2, 70)
        put('9.多步預測(整體)', ovm); put('9b.多步預測(各機場)', pam)
        put('10.任務二模型比較', t2)
        cmo = cm.reset_index().rename(columns={'index': '測試集 版本A RF'}); put('11.任務二混淆矩陣', cmo)
        put('13.MASE', ma)
        score = pd.DataFrame([
            ('MASE(季節Naive)平均', f'{ma["MASE(季節)"].mean():.2f}', '<1 通過' if ma['MASE(季節)'].mean() < 1 else '未通過'),
            ('MASE(上月Naive)平均', f'{ma["MASE(上月)"].mean():.2f}', ('<1 通過；' if ma['MASE(上月)'].mean() < 1 else '未通過；') + '、'.join(f'{r.機場}{r._6:.2f}' for r in ma.rename(columns={'MASE(上月)': '_6'}).itertuples() if r._6 >= 0.9) + ' 需觀察'),
            ('贏過上月Naive', f'四模型平均{best.loc["四模型平均", "驗證集112/03–115/10"]:.2f}% vs {best.loc["上月Naive", "驗證集112/03–115/10"]:.2f}%', '通過' if best.loc['四模型平均', '驗證集112/03–115/10'] < best.loc['上月Naive', '驗證集112/03–115/10'] else '未通過'),
            ('多步預測', ' '.join(f'h={h} {v:.1f}%' for h, v in h_avg.items()), 'h=6僅供規劃'),
            ('統計顯著性/滾動回測', '尚未做', '未達'), ('監控與重訓', '尚未建立', '未達')], columns=['檢查項目', '結果', '評等'])
        put('13b.MLOps計分卡', score)
        put('14.115年11月預測', fc)
        put('15.常態性統計', nm)
        put('16.特徵消融(任務一)', ab)
        put('A.重建說明', note); w.sheets['A.重建說明'].set_column(1, 1, 100)
    return path


# ======================================================================== 圖表
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(CHART, name), dpi=130); plt.close(fig)


def grid(n=10):
    fig, ax = plt.subplots(5, 2, figsize=(13, 14)); return fig, ax.ravel()


def noncovid(c):
    s = WIDE[c][:LAST]; return s[~((s.index >= P('2020-02')) & (s.index <= P('2023-02')))]


def charts(df, ms, cm, t2):
    va = df[df.集合 == 'valid']; allp = df
    # 01 折線圖
    fig, ax = grid()
    for a, c in zip(ax, CITIES):
        s = WIDE[c][:LAST]; a.plot(s.index.to_timestamp(), s.values / 1e4, color=C_BLUE, lw=1.3)
        a.axvspan(pd.Timestamp('2020-02-01'), pd.Timestamp('2023-02-28'), color='gray', alpha=.18); a.set_title(c); a.set_ylabel('萬人次')
    save(fig, '01_折線圖.png')
    # 02 直方圖＋常態曲線 / 03 QQ
    fig, ax = grid(); fig2, ax2 = grid()
    for a, a2, c in zip(ax, ax2, CITIES):
        s = noncovid(c) / 1e4; a.hist(s, bins=20, density=True, color=C_GRAY, edgecolor='white')
        x = np.linspace(s.min(), s.max(), 200); a.plot(x, stats.norm.pdf(x, s.mean(), s.std()), color=C_RED); a.set_title(c)
        stats.probplot(s, dist='norm', plot=a2); a2.set_title(c); a2.get_lines()[0].set_color(C_BLUE); a2.get_lines()[1].set_color(C_RED)
    save(fig, '02_直方圖_常態曲線.png'); save(fig2, '03_QQ圖.png')
    # 04 盒鬚圖 機場
    fig, a = plt.subplots(figsize=(9, 5)); a.boxplot([noncovid(c).values / 1e4 for c in CITIES], vert=False, labels=CITIES, patch_artist=True, boxprops=dict(facecolor=C_GRAY))
    a.set_xlabel('萬人次（排除疫情期）'); a.invert_yaxis(); save(fig, '04_盒鬚圖_機場.png')
    # 05 / 06 季節
    rat = []
    for c in CITIES:
        s = WIDE[c][:LAST]; s = s[s.index.year.isin([y for y in range(2011, 2026) if y not in (2020, 2021, 2022, 2023)])]
        r = s / s.groupby(s.index.year).transform('mean')
        rat.append(pd.DataFrame({'城市': c, '月': s.index.month, '指數': r.values}))
    R = pd.concat(rat)
    fig, a = plt.subplots(figsize=(11, 5)); a.boxplot([R[R.月 == m]['指數'] for m in range(1, 13)], labels=range(1, 13), patch_artist=True, boxprops=dict(facecolor=C_GRAY))
    a.axhline(1, color=C_RED, lw=1); a.set_xlabel('月份'); a.set_ylabel('季節指數(該月/當年平均)'); save(fig, '05_盒鬚圖_季節月份.png')
    fig, a = plt.subplots(figsize=(11, 5.5)); piv = R.pivot_table(index='城市', columns='月', values='指數').reindex(CITIES)
    sns.heatmap(piv, annot=True, fmt='.2f', cmap='RdBu_r', center=1, ax=a, cbar_kws={'label': '季節指數'}); a.grid(False); save(fig, '06_季節指數熱圖.png')
    # 07 相關性
    D = pd.DataFrame({c: np.log(noncovid(c)).diff() for c in CITIES}).dropna()
    fig, a = plt.subplots(figsize=(8.5, 7)); sns.heatmap(D.corr(), annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, ax=a); a.grid(False)
    a.set_title('機場月增率(對數差分)相關性'); save(fig, '07_機場相關性.png')
    # 08 等級分布
    G = pd.DataFrame({c: noncovid(c).map(grade).value_counts() for c in CITIES}).reindex(GRADES).fillna(0).T
    fig, a = plt.subplots(figsize=(10, 5)); G.plot(kind='bar', stacked=True, ax=a, color=['#1f4e79', '#4f81bd', '#bfbfbf', '#c00000']); a.set_ylabel('月數'); a.set_xlabel(''); plt.setp(a.get_xticklabels(), rotation=30)
    save(fig, '08_等級分布.png')
    # 09 預測 vs 實際
    fig, ax = grid()
    for a, c in zip(ax, CITIES):
        d = va[va.城市 == c]; t = d['年月'].dt.to_timestamp()
        a.plot(t, d['實際值'] / 1e4, color=C_BLUE, label='實際'); a.plot(t, d['四模型平均'] / 1e4, color=C_RED, ls='--', label='四模型平均'); a.set_title(c); a.set_ylabel('萬人次')
    ax[0].legend(); save(fig, '09_預測vs實際.png')
    # 10 誤差分布
    e = (allp['四模型平均'] - allp['實際值']) / allp['實際值'] * 100
    fig, ax = plt.subplots(1, 2, figsize=(12, 5)); ax[0].hist(e, bins=30, density=True, color=C_GRAY, edgecolor='white')
    x = np.linspace(e.min(), e.max(), 200); ax[0].plot(x, stats.norm.pdf(x, e.mean(), e.std()), color=C_RED); ax[0].set_xlabel('誤差率(%)'); ax[0].set_title('四模型平均 誤差分布(測試+驗證)')
    ax[1].scatter(va['實際值'] / 1e4, va['四模型平均'] / 1e4, s=12, color=C_BLUE, alpha=.7); lim = [0, va['實際值'].max() / 1e4 * 1.05]
    ax[1].plot(lim, lim, color=C_RED, lw=1); ax[1].set_xlabel('實際(萬人次)'); ax[1].set_ylabel('預測(萬人次)'); ax[1].set_title('驗證集 預測 vs 實際'); save(fig, '10_誤差分布_常態與散佈.png')
    # 11 各機場模型 MAPE
    ms_ = ['上月Naive', 'ETS', 'SARIMAX', 'Ridge', 'RandomForest', 'ETS+SARIMAX', '四模型平均']
    M = pd.DataFrame({m: [ape(va[va.城市 == c]['實際值'], va[va.城市 == c][m]).mean() for c in CITIES] for m in ms_}, index=CITIES)
    fig, a = plt.subplots(figsize=(13, 5.5)); M.plot(kind='bar', ax=a, width=.85, color=[C_GRAY, '#4f81bd', C_BLUE, '#9bbb59', '#f79646', '#8064a2', C_RED]); a.set_ylabel('MAPE(%)'); plt.setp(a.get_xticklabels(), rotation=30)
    a.set_title('驗證集各機場 MAPE'); save(fig, '11_各機場模型MAPE.png')
    # 12 多步預測誤差
    ovm, _ = multi_tables(ms); fig, a = plt.subplots(figsize=(9, 5.5))
    for m, col in zip(['上期Naive', 'Ridge(直接多步)', 'RandomForest(直接多步)', 'ETS(遞迴)', 'SARIMAX(遞迴)', 'ETS+SARIMAX+RF平均'], [C_GRAY, '#9bbb59', '#f79646', '#4f81bd', C_BLUE, C_RED]):
        d = ovm[ovm.模型 == m]; a.plot(d['預測期數h'], d['MAPE(%)'], marker='o', label=m, color=col)
    a.set_xticks([1, 3, 6]); a.set_xlabel('預測期數 h(月)'); a.set_ylabel('MAPE(%)'); a.legend(); save(fig, '12_多步預測誤差.png')
    # 13 誤差率熱圖
    va2 = va.copy(); va2['誤差率'] = (va2['四模型平均'] - va2['實際值']) / va2['實際值'] * 100
    pv = va2.pivot_table(index='城市', columns='年月', values='誤差率').reindex(CITIES); pv.columns = [roc(p) for p in pv.columns]
    fig, a = plt.subplots(figsize=(16, 5)); sns.heatmap(pv, cmap='RdBu_r', center=0, vmin=-30, vmax=30, ax=a, cbar_kws={'label': '誤差率(%)  正=高估'}); a.grid(False)
    plt.setp(a.get_xticklabels(), rotation=90, fontsize=7); save(fig, '13_誤差率熱圖.png')
    # 14 特徵重要度
    X1 = make_xy(1).dropna(subset=MAIN + ['dy']); tr = X1[X1.split.isin(['train', 'test'])]
    rf = fit_reg('RandomForest', tr[MAIN].values, tr['dy'].values); imp = pd.Series(rf.feature_importances_, index=MAIN).sort_values().tail(15)
    fig, a = plt.subplots(figsize=(9, 6)); a.barh(imp.index, imp.values, color=C_BLUE); a.set_xlabel('RandomForest 特徵重要度'); save(fig, '14_特徵重要度.png')
    # 16 混淆矩陣
    fig, a = plt.subplots(figsize=(6, 5)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=a, cbar=False); a.grid(False); a.set_title('任務二 測試集 版本A RandomForest'); save(fig, '16_任務二混淆矩陣.png')
    # 17 SeasonalNaive 週期比較
    sn = seasonal_naive_periods(); ks = [1, 3, 6, 12]
    for hi in (3, 6):
        fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
        for a, (ttl, d) in zip(ax, (('測試集 107/01–109/01', sn[sn.集合 == 'test']), ('驗證集 113/03後', sn[(sn.集合 == 'valid') & (sn.年月 >= VALID_CLEAN)]))):
            T = pd.DataFrame({f'週期{k}個月MAPE': [ape(d[d.城市 == c]['實際值'], d[d.城市 == c][f'週期{k}']).mean() for c in CITIES] + [ape(d['實際值'], d[f'週期{k}']).mean()] for k in ks}, index=CITIES + ['全部'])
            T.plot(kind='bar', ax=a, width=.85, color=[C_RED if k == hi else C_BLUE if k == 12 else C_GRAY for k in ks]); a.set_title(ttl); a.set_ylabel('MAPE(%)'); a.set_xlabel('機場'); plt.setp(a.get_xticklabels(), rotation=45)
        save(fig, f'17_SeasonalNaive週期比較_週期{hi}.png')


if __name__ == '__main__':
    df, ms, ab, fc, t2, cm, nxt = compute()
    ov = overall_table(df); cmpv2 = v2_compare(ov, ms)
    p = write_excel(df, ms, ab, fc, t2, cm, nxt, ov, cmpv2); print('Excel →', p, flush=True)
    charts(df, ms, cm, t2); print('圖表 →', CHART, flush=True)
    if cmpv2 is not None: print(cmpv2.to_string())
