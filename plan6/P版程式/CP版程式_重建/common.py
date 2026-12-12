# -*- coding: utf-8 -*-
"""共用設定與指標（重建版）。"""
import os, sys, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # plan6 資料夾
DATA = os.path.join(ROOT, '數據資料')
OUT = os.path.join(ROOT, '重建後程式生成資料')           # 所有重建後產出都只寫這裡
CHART = os.path.join(OUT, '圖表')
os.makedirs(CHART, exist_ok=True)
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
P = pd.Period

CITIES = ['香港', '東京成田', '大阪關西', '首爾仁川', '曼谷', '新加坡', '上海浦東', '胡志明市', '馬尼拉', '吉隆坡']
TEST = (P('2018-01'), P('2020-01'))     # 民國107/01–109/01
VALID = (P('2023-03'), P('2026-10'))    # 民國112/03–115/10
VALID_CLEAN = P('2024-03')              # 113/03 之後
MULTI = (P('2023-09'), P('2026-10'))    # 多步預測目標月 112/09–115/10
COVID_RM = (P('2020-02'), P('2023-01'))  # 移除 36 個月（3×12，保持月份相位）
LAST = P('2026-10')
MODELS1 = ['SeasonalNaive', '上月Naive', 'ETS', 'SARIMAX', 'Ridge', 'RandomForest', 'ETS+SARIMAX', '四模型平均']
GRADES = ['A', 'B', 'C', 'D']


def grade(v):
    return np.nan if pd.isna(v) else 'A' if v >= 200000 else 'B' if v >= 100000 else 'C' if v >= 50000 else 'D'


def roc(p):
    return f'{p.year-1911}/{p.month:02d}'


def ape(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return np.abs(p - y) / y * 100


def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); e = p - y
    return {'月數': len(y), '實際平均': y.mean(), '預測平均': p.mean(), 'MAPE': ape(y, p).mean(),
            'MAE': np.abs(e).mean(), 'RMSE': np.sqrt((e ** 2).mean()), '偏誤_平均誤差': e.mean(),
            '偏誤率_ME': e.mean() / y.mean() * 100, 'sMAPE': (2 * np.abs(e) / (np.abs(y) + np.abs(p))).mean() * 100}
