# common.py
# -*- coding: utf-8 -*-
"""
common.py
------------------------------------------------------------------
用途：
1. 統一路徑、資料切分、亂數種子與常用參數。
2. 提供共用指標函式：MAPE、MAE、RMSE、MedAPE、MPE、R2、方向正確率、MASE。
3. 提供等級轉換與共用工具，供 features.py、models.py、classify.py、report.py 使用。

注意：
- 颱風特徵只保留在特徵表，不放入任何模型。
- 驗證期起點維持 2023/03，另提供 2023/04 起算的成績。
- 隨機種子固定為 42。
- 任務二為等級分類（A/B/C/D）。
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. 路徑與基本設定
# ------------------------------------------------------------------

# 資料檔案（放在同一資料夾）
DATA_XLSX = "11511Jian-Du-Shi-Xue-Xi-Zhuan-An-Zi-Liao-Chu-Li-Diao-Zheng-Nei-Rong-1204_Yi-Bu-Qi.xlsx"
CAL_XLSX = "11Di-Jia-Qi-Ban-Gong-Ri-Li-Yu-Xuan-Ju-Ri-_2011-2026.xlsx"

# 輸出資料夾與輸出檔案
OUT_DIR = "output_v3"
RESULT_XLSX = "建模結果_v3.xlsx"

# 亂數種子
RANDOM_STATE = 42

# 時間型別
P = pd.Period

# 機場清單（與 prep2.py 一致）
CITIES = [
    "香港",
    "東京成田",
    "大阪關西",
    "首爾仁川",
    "曼谷",
    "新加坡",
    "上海浦東",
    "胡志明市",
    "馬尼拉",
    "吉隆坡",
]

# 曼谷欄位在原始 Excel 的名稱
BANGKOK_RAW = "曼谷蘇凡納布"
BANGKOK_USE = "曼谷"

# 機場對應的假日地點
CITY_TO_LOCATION = {
    "香港": "香港",
    "東京成田": "東京成田・大阪關西",
    "大阪關西": "東京成田・大阪關西",
    "首爾仁川": "首爾仁川",
    "曼谷": "曼谷蘇凡納布",
    "新加坡": "新加坡",
    "上海浦東": "上海浦東",
    "胡志明市": "胡志明市",
    "馬尼拉": "馬尼拉",
    "吉隆坡": "吉隆坡",
}

# ------------------------------------------------------------------
# 2. 資料切分
# ------------------------------------------------------------------

# 任務一、二：訓練期、測試期、疫情期、驗證期
TRAIN_END = P("2017-12")
TEST_START = P("2018-01")
TEST_END = P("2020-01")
COVID_START = P("2020-02")
COVID_END = P("2023-02")
VALID_START = P("2023-03")
VALID_START_ALT = P("2023-04")
LAST_OBS = P("2026-10")
FORECAST_MONTH = P("2026-11")

# 任務二：訓練、驗證、測試
T2_TRAIN_END = P("2022-12")
T2_VALID_END = P("2024-12")

# 驗證期分段
VALID_A_START = P("2023-03")
VALID_A_END = P("2024-03")
VALID_B_START = P("2024-04")
VALID_B_END = P("2026-10")

# ------------------------------------------------------------------
# 3. 共用函式
# ------------------------------------------------------------------

def ensure_output_dir():
    """確保輸出資料夾存在。"""
    if not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR)


def to_period(year, month):
    """把民國年、月轉成 pandas Period。"""
    return P(year=year + 1911, month=month, freq="M")


def month_range(start, end):
    """產生連續月份 PeriodIndex。"""
    return pd.period_range(start, end, freq="M")


def is_covid(period):
    """判斷某月是否落在疫情期 2020/02–2023/02。"""
    return COVID_START <= period <= COVID_END


def label_class(value):
    """
    任務二等級：
    A >= 20 萬
    B >= 10 萬
    C >= 5 萬
    D < 5 萬
    """
    if pd.isna(value):
        return np.nan
    if value >= 200000:
        return "A"
    if value >= 100000:
        return "B"
    if value >= 50000:
        return "C"
    return "D"


CLASS_ORDER = ["A", "B", "C", "D"]
CLASS_TO_NUM = {"A": 3, "B": 2, "C": 1, "D": 0}
NUM_TO_CLASS = {3: "A", 2: "B", 1: "C", 0: "D"}


def class_to_num(series):
    """把等級轉成數字，方便計算 Kappa 與 MCC。"""
    return series.map(CLASS_TO_NUM)


def num_to_class(series):
    """把數字轉回等級。"""
    return series.map(NUM_TO_CLASS)


# ------------------------------------------------------------------
# 4. 疫情期替代
# ------------------------------------------------------------------

def build_covid_adjusted_series(raw: pd.Series):
    """
    raw：單一機場的原始月旅客量，index 為 PeriodIndex（月）。
    回傳 (adjusted, is_replaced)：
    - adjusted：把 2020/02–2023/02 每個月的值，換成 2019 年「同月份」的實際值；
      其他月份不動。
    - is_replaced：布林序列，標記哪些月份被換掉。
    """
    raw = raw.copy()
    adjusted = raw.copy()
    is_replaced = pd.Series(False, index=raw.index)

    for period in raw.index:
        if is_covid(period):
            replacement_period = pd.Period(
                year=2019,
                month=period.month,
                freq="M",
            )
            if replacement_period in raw.index:
                adjusted.loc[period] = raw.loc[replacement_period]
                is_replaced.loc[period] = True

    return adjusted, is_replaced


# ------------------------------------------------------------------
# 5. 迴歸指標
# ------------------------------------------------------------------

def _clean_regression_input(y_true, y_pred):
    """
    回歸指標共用的清理：
    - 轉成 float
    - 排除 y_true <= 0
    - 排除 NaN
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & (y_true > 0)
    )

    return y_true[mask], y_pred[mask]


def mape(y_true, y_pred):
    """平均絕對百分比誤差，自動排除 y_true <= 0。"""
    y_true, y_pred = _clean_regression_input(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred) / y_true) * 100)


def medape(y_true, y_pred):
    """中位數絕對百分比誤差，自動排除 y_true <= 0。"""
    y_true, y_pred = _clean_regression_input(y_true, y_pred)
    return float(np.median(np.abs(y_true - y_pred) / y_true) * 100)


def mpe(y_true, y_pred):
    """平均百分比誤差，負值代表整體低估，自動排除 y_true <= 0。"""
    y_true, y_pred = _clean_regression_input(y_true, y_pred)
    return float(np.mean((y_pred - y_true) / y_true) * 100)


def mae(y_true, y_pred):
    """平均絕對誤差。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def rmse(y_true, y_pred):
    """均方根誤差。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def r2_score_manual(y_true, y_pred):
    """R 平方（合併計算）。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot)


def r2_by_city(df, y_col, pred_col, city_col):
    """
    每個機場各算一次 R²，再取平均。
    """
    r2_list = []
    for city in df[city_col].unique():
        sub = df[df[city_col] == city]
        y_true = sub[y_col].values
        y_pred = sub[pred_col].values
        r2_list.append(r2_score_manual(y_true, y_pred))
    return float(np.mean(r2_list))


def direction_accuracy(y_true, y_pred, y_prev):
    """
    方向正確率：
    sign(y_true - y_prev) 與 sign(y_pred - y_prev) 是否相同。
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_prev = np.asarray(y_prev, dtype=float)

    actual_direction = np.sign(y_true - y_prev)
    predicted_direction = np.sign(y_pred - y_prev)

    mask = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & np.isfinite(y_prev)
    )

    return float(np.mean(actual_direction[mask] == predicted_direction[mask]) * 100)


def regression_metrics(y_true, y_pred, y_prev, naive_mae=None):
    """
    回傳一組迴歸指標。
    naive_mae：同一評估期間、上月 Naive 的 MAE，用來計算 MASE。
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_prev = np.asarray(y_prev, dtype=float)

    mask = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & np.isfinite(y_prev)
        & (y_true > 0)
    )

    y_true = y_true[mask]
    y_pred = y_pred[mask]
    y_prev = y_prev[mask]

    error = y_pred - y_true
    percentage_error = error / y_true * 100

    result = {
        "MAPE": mape(y_true, y_pred),
        "MedAPE": medape(y_true, y_pred),
        "MPE": mpe(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2(合併)": r2_score_manual(y_true, y_pred),
        "方向正確率": direction_accuracy(y_true, y_pred, y_prev),
    }

    if naive_mae is not None and naive_mae > 0:
        result["MASE"] = result["MAE"] / naive_mae
    else:
        result["MASE"] = np.nan

    return result


# ------------------------------------------------------------------
# 6. 分類指標
# ------------------------------------------------------------------

def classification_metrics(y_true, y_pred):
    """
    分類指標：
    - 準確率
    - Macro F1
    - 加權 Kappa
    - MCC
    - 是否系統性往高一級判
    自動排除 y_true 或 y_pred 為空值的列。
    """
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        cohen_kappa_score,
        matthews_corrcoef,
    )

    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)

    mask = (
        pd.notna(y_true)
        & pd.notna(y_pred)
    )

    y_true = y_true[mask]
    y_pred = y_pred[mask]

    y_true_num = np.asarray([CLASS_TO_NUM[x] for x in y_true])
    y_pred_num = np.asarray([CLASS_TO_NUM[x] for x in y_pred])

    accuracy = accuracy_score(y_true_num, y_pred_num)
    macro_f1 = f1_score(
        y_true_num,
        y_pred_num,
        average="macro",
        labels=[0, 1, 2, 3],
        zero_division=0,
    )
    kappa = cohen_kappa_score(y_true_num, y_pred_num, weights="quadratic")
    mcc = matthews_corrcoef(y_true_num, y_pred_num)

    error_mask = y_true_num != y_pred_num
    if error_mask.sum() > 0:
        upward_error_ratio = float(
            np.mean(y_pred_num[error_mask] > y_true_num[error_mask]) * 100
        )
    else:
        upward_error_ratio = np.nan

    return {
        "準確率": accuracy,
        "Macro F1": macro_f1,
        "加權 Kappa": kappa,
        "MCC": mcc,
        "往高一級錯誤比例": upward_error_ratio,
    }


# ------------------------------------------------------------------
# 7. 其他工具
# ------------------------------------------------------------------

def safe_log_ratio(numerator, denominator):
    """
    安全計算 log 比值，避免除以 0 或負數。
    """
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    ratio = numerator / denominator
    ratio = np.where(
        (ratio > 0) & np.isfinite(ratio),
        ratio,
        np.nan,
    )
    return np.log(ratio)