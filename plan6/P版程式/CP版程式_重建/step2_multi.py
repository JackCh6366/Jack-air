# 多步預測(h=1,3,6)、特徵消融、115/11 預測，結果快取到 重建後程式生成資料/_cache
import time
from models import *
t = time.time()
df, stat, reg = run_one_step(verbose=False)
ms = run_multi_step(stat); ms.to_pickle(os.path.join(OUT, '_cache', 'multi_step.pkl'))
print('multi', round(time.time() - t, 1), ms.shape, flush=True)
for h, g in ms.groupby('h'):
    print(h, {m: round(ape(g['實際值'], g[m]).mean(), 2) for m in ms.columns[4:]})
print('v2 ETS+SARIMAX+RF平均: h=1 5.84 h=3 8.11 h=6 10.32', flush=True)
ab = feature_ablation(); ab.to_pickle(os.path.join(OUT, '_cache', 'ablation.pkl')); print(ab.round(2).to_string())
print('v2: 不含日曆 10.08/9.36; 主 9.90/8.81; +颱風 9.94/8.80', flush=True)
fc = forecast_next(stat); fc.to_pickle(os.path.join(OUT, '_cache', 'forecast.pkl')); print(fc.round(0).to_string())
