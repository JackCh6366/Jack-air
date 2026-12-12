# -*- coding: utf-8 -*-
"""特徵：沿用 prep2.py 產生的長表 L，並提供 make_xy(h) 建立 h 步直接預測所需特徵。"""
from common import *
import prep2 as pp

L = pp.L
WIDE = pp.wide_full[CITIES].copy()           # 各機場月旅客量（人次）2011-01 ~ 2026-11（2026-11 為 NaN）
LS = np.log1p(WIDE)
IDX = WIDE.index
BASE = ['ln_lag1', 'ln_lag2', 'ln_lag3', 'ln_lag12', 'ln_滾動均3', 'ln_滾動均12', 'ln_yoy', 'm_sin', 'm_cos', '週末天數']
CAL = ['TW_春節月', 'TW_平日假日天數', 'TW_補班天數', 'TW_連假次數(≥3天含平日假)', 'TW_最長連假天數', 'TW_選舉月',
       '目的地_平日假日天數', '目的地_最長連假天數']
TY = ['颱風_全日停班課天數', '颱風_半日停班課天數', '颱風_分區停班課天數']
CDUM = ['c_' + c for c in CITIES]
TWX_COLS = ['TW_春節月', 'TW_平日假日天數', 'TW_連假次數(≥3天含平日假)']   # SARIMAX 外生變數
TWX = pp.tw[TWX_COLS].astype(float)
FEATSETS = {'不含日曆': BASE + CDUM, '主模型(+假日選舉)': BASE + CAL + CDUM, '+颱風': BASE + CAL + TY + CDUM}
MAIN = FEATSETS['主模型(+假日選舉)']
_CALT = L.set_index(['城市', 'date'])


def split_of(p):
    return 'train' if p <= P('2017-12') else 'test' if p <= TEST[1] else 'skip' if p <= P('2023-02') else 'valid'


def make_xy(h=1):
    """每列 = (城市, 目標月τ)；特徵只用到起點 o=τ-h 以前的資料。dy = ln(1+y_τ) - ln(1+y_o)。"""
    out = []
    for c in CITIES:
        s = WIDE[c]; ls = LS[c]
        f = pd.DataFrame(index=IDX)
        f['城市'] = c; f['date'] = IDX; f['y'] = s.values
        f['ln_o'] = ls.shift(h); f['ln_y'] = ls; f['dy'] = ls - ls.shift(h)
        f['ln_lag1'] = ls.shift(h); f['ln_lag2'] = ls.shift(h + 1); f['ln_lag3'] = ls.shift(h + 2); f['ln_lag12'] = ls.shift(12)
        f['ln_滾動均3'] = np.log1p(s.rolling(3).mean().shift(h)); f['ln_滾動均12'] = np.log1p(s.rolling(12).mean().shift(h))
        f['ln_yoy'] = np.log((s.shift(h) / s.shift(h + 12)).replace([np.inf, -np.inf], np.nan).clip(1e-3, 1e3))
        f['m_sin'] = np.sin(2 * np.pi * IDX.month / 12); f['m_cos'] = np.cos(2 * np.pi * IDX.month / 12)
        cal = _CALT.loc[c][CAL + TY + ['週末天數']].reindex(IDX)
        for k in CAL + TY + ['週末天數']:
            f[k] = cal[k].values
        for k in CITIES:
            f['c_' + k] = int(k == c)
        out.append(f)
    X = pd.concat(out, ignore_index=True)
    X['split'] = X['date'].map(split_of)
    return X
