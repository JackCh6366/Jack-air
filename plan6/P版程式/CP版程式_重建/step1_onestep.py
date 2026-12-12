# 執行任務一一步預測並把結果快取（供 report.py 與除錯使用）
import time, pickle, sys
from models import *
t = time.time()
df, stat, reg = run_one_step()
df.to_pickle(os.path.join(OUT, '_cache', 'one_step.pkl'))
print('one-step 完成', round(time.time() - t, 1), '秒', df.shape, flush=True)
def tab(d): return {m: round(ape(d['實際值'], d[m]).mean(), 2) for m in MODELS1}
va = df[df.集合 == 'valid']
print('test ', tab(df[df.集合 == 'test'])); print('valid', tab(va)); print('clean', tab(va[va.年月 >= VALID_CLEAN]), flush=True)
