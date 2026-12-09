# models.py
# -*- coding: utf-8 -*-
"""
models.py
------------------------------------------------------------------
用途：
1. 建立 ETS、SARIMAX、Ridge、RandomForest、四模型平均、ETS+SARIMAX 平均。
2. 支援兩種驗證方式：固定模型、擴張視窗每月重訓。
3. 支援多步預測 h=1、3、6。
4. 支援疫情替代版與原始版特徵。
5. 輸出逐月預測明細，供 report.py 使用。

ETS 疫情缺值處理：
- ETS（statsmodels ExponentialSmoothing）不能直接吃缺值。
- 做法：先用 build_covid_adjusted_series() 把疫情月份填成 2019 年同月值，
  再取 log1p，保持月序列連續。
- SARIMAX 把疫情期設為 NaN。

注意：
- ETS／SARIMAX 每個機場各一個，用 log 旅客量。
- Ridge／RandomForest 10 個機場合併，目標 t_mom。
- 防止資料洩漏：測試期只能用訓練期訓練；驗證期固定模型只能用訓練期加測試期。
- 標準化只能在訓練資料上 fit。
"""

import os
import warnings
import time
import pickle
import numpy as np
import pandas as pd

from joblib import Parallel, delayed

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from common import (
    OUT_DIR,
    CITIES,
    RANDOM_STATE,
    P,
    TRAIN_END,
    TEST_START,
    TEST_END,
    COVID_START,
    COVID_END,
    VALID_START,
    VALID_START_ALT,
    LAST_OBS,
    FORECAST_MONTH,
    VALID_A_START,
    VALID_A_END,
    VALID_B_START,
    VALID_B_END,
    is_covid,
    build_covid_adjusted_series,
    regression_metrics,
    r2_by_city,
    mape,
    mae,
    rmse,
    label_class,
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. 基本設定
# ------------------------------------------------------------------

MODEL_NAMES = [
    "上月Naive",
    "去年同月",
    "上月×去年同期季節步長",
    "ETS",
    "SARIMAX",
    "Ridge",
    "RandomForest",
    "ETS+SARIMAX平均",
    "四模型平均",
]

HORIZONS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

# ------------------------------------------------------------------
# 2. ETS／SARIMAX
# ------------------------------------------------------------------

def fit_ets(series, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12):
    """
    擬合 ETS 模型。
    """
    model = ExponentialSmoothing(
        series,
        trend=trend,
        damped_trend=damped_trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    return model.fit()


def fit_sarimax(series, exog=None):
    """
    擬合 SARIMAX 模型。
    """
    model = SARIMAX(
        series,
        exog=exog,
        order=(0, 1, 1),
        seasonal_order=(0, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False, maxiter=200)


def ets_update_state(fitted, new_series):
    """
    用新觀測值更新 ETS 狀態，不重新估計參數。
    """
    params = fitted.params
    model = ExponentialSmoothing(
        new_series,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12,
        initialization_method="known",
        initial_level=params["initial_level"],
        initial_trend=params["initial_trend"],
        initial_seasonal=params["initial_seasons"],
    )
    return model.fit(
        smoothing_level=params["smoothing_level"],
        smoothing_trend=params["smoothing_trend"],
        smoothing_seasonal=params["smoothing_seasonal"],
        damping_trend=params["damping_trend"],
        optimized=False,
    )


def sarimax_update_state(fitted, new_series, exog=None):
    """
    用新觀測值更新 SARIMAX 狀態，不重新估計參數。
    """
    return fitted.apply(new_series, exog=exog, refit=False)


# ------------------------------------------------------------------
# 3. 基準模型
# ------------------------------------------------------------------

def naive_last_month(series, date):
    """上月 Naive。"""
    return series.loc[date - 1]


def naive_same_month_last_year(series, date):
    """去年同月。"""
    return series.loc[date - 12]


def naive_seasonal_step(series, date):
    """
    上月 × 去年同期季節步長。
    - 上月一律用真實值（等同 lag1）。
    - 去年同月或它的前一個月，只要任一個落在疫情期，
      就整組往前退 12 個月，直到兩個月都不在疫情期。
    """
    last_month = date - 1
    same_month_last_year = date - 12
    same_month_last_year_prev = same_month_last_year - 1

    while (
        is_covid(same_month_last_year)
        or is_covid(same_month_last_year_prev)
    ):
        same_month_last_year = same_month_last_year - 12
        same_month_last_year_prev = same_month_last_year - 1

    last_month_value = series.loc[last_month]
    same_month_last_year_value = series.loc[same_month_last_year]
    same_month_last_year_prev_value = series.loc[same_month_last_year_prev]

    seasonal_step = (
        np.log(same_month_last_year_value)
        - np.log(same_month_last_year_prev_value)
    )

    return last_month_value * np.exp(seasonal_step)


# ------------------------------------------------------------------
# 4. Ridge／RandomForest
# ------------------------------------------------------------------

def fit_ridge(X_train, y_train):
    """
    擬合 Ridge。
    """
    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=3),
    )
    model.fit(X_train, y_train)
    return model


def fit_random_forest(X_train, y_train):
    """
    擬合 RandomForest。
    """
    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def predict_ridge(model, X):
    """Ridge 預測 t_mom。"""
    return model.predict(X)


def predict_random_forest(model, X):
    """RandomForest 預測 t_mom。"""
    return model.predict(X)


def convert_t_mom_to_level(ln_lag1, t_mom_pred):
    """
    把 t_mom 預測值換回旅客量。
    """
    return np.expm1(ln_lag1 + t_mom_pred)


# ------------------------------------------------------------------
# 5. 基準模型
# ------------------------------------------------------------------

def build_benchmark_models(long, wide_full):
    """
    建立基準模型，只算測試期與驗證期。
    """
    results = []

    for city in CITIES:
        series = wide_full[city]

        for date in series.index:
            if not (
                (TEST_START <= date <= TEST_END)
                or (VALID_START <= date <= LAST_OBS)
            ):
                continue

            results.append(
                {
                    "模型": "上月Naive",
                    "特徵版本": "無",
                    "驗證方式": "無",
                    "h": 1,
                    "城市": city,
                    "月份": date,
                    "實際": series.loc[date],
                    "預測": naive_last_month(series, date),
                    "上月實際": series.loc[date - 1],
                }
            )

            results.append(
                {
                    "模型": "去年同月",
                    "特徵版本": "無",
                    "驗證方式": "無",
                    "h": 1,
                    "城市": city,
                    "月份": date,
                    "實際": series.loc[date],
                    "預測": naive_same_month_last_year(series, date),
                    "上月實際": series.loc[date - 1],
                }
            )

            results.append(
                {
                    "模型": "上月×去年同期季節步長",
                    "特徵版本": "無",
                    "驗證方式": "無",
                    "h": 1,
                    "城市": city,
                    "月份": date,
                    "實際": series.loc[date],
                    "預測": naive_seasonal_step(series, date),
                    "上月實際": series.loc[date - 1],
                }
            )

    return pd.DataFrame(results)


# ------------------------------------------------------------------
# 6. ETS／SARIMAX：固定模型與擴張視窗每月重訓
# ------------------------------------------------------------------

def ets_fixed_model(series, train_end, valid_start, last_obs):
    """
    ETS 固定模型。
    """
    results = []

    adjusted_series, _ = build_covid_adjusted_series(np.expm1(series))
    adjusted_series = np.log1p(adjusted_series)

    train_series = adjusted_series[adjusted_series.index <= train_end]
    fitted = fit_ets(train_series)

    for date in adjusted_series.index:
        if not (TEST_START <= date <= TEST_END):
            continue

        history = adjusted_series[adjusted_series.index < date]
        updated = ets_update_state(fitted, history)
        forecast = updated.forecast(1).iloc[0]

        results.append(
            {
                "模型": "ETS",
                "特徵版本": "無",
                "驗證方式": "固定模型",
                "h": 1,
                "城市": series.name,
                "月份": date,
                "實際": np.expm1(series.loc[date]),
                "預測": np.expm1(forecast),
                "上月實際": np.expm1(series.loc[date - 1]),
            }
        )

    train_test_series = adjusted_series[adjusted_series.index <= TEST_END]
    fitted = fit_ets(train_test_series)

    for date in adjusted_series.index:
        if not (VALID_START <= date <= last_obs):
            continue

        history = adjusted_series[adjusted_series.index < date]
        updated = ets_update_state(fitted, history)
        forecast = updated.forecast(1).iloc[0]

        results.append(
            {
                "模型": "ETS",
                "特徵版本": "無",
                "驗證方式": "固定模型",
                "h": 1,
                "城市": series.name,
                "月份": date,
                "實際": np.expm1(series.loc[date]),
                "預測": np.expm1(forecast),
                "上月實際": np.expm1(series.loc[date - 1]),
            }
        )

    return results


def ets_expanding_window(series, valid_start, last_obs):
    """
    ETS 擴張視窗每月重訓。
    """
    results = []

    adjusted_series, _ = build_covid_adjusted_series(np.expm1(series))
    adjusted_series = np.log1p(adjusted_series)

    for date in adjusted_series.index:
        if not (VALID_START <= date <= last_obs):
            continue

        history = adjusted_series[adjusted_series.index < date]

        fitted = fit_ets(history)
        forecast = fitted.forecast(1).iloc[0]

        results.append(
            {
                "模型": "ETS",
                "特徵版本": "無",
                "驗證方式": "擴張視窗每月重訓",
                "h": 1,
                "城市": series.name,
                "月份": date,
                "實際": np.expm1(series.loc[date]),
                "預測": np.expm1(forecast),
                "上月實際": np.expm1(series.loc[date - 1]),
            }
        )

    return results


def sarimax_fixed_model(series, train_end, valid_start, last_obs):
    """
    SARIMAX 固定模型。
    """
    results = []

    series_with_nan = series.copy()
    for period in series_with_nan.index:
        if is_covid(period):
            series_with_nan.loc[period] = np.nan

    train_series = series_with_nan[series_with_nan.index <= train_end]
    fitted = fit_sarimax(train_series)

    for date in series.index:
        if not (TEST_START <= date <= TEST_END):
            continue

        history = series_with_nan[series_with_nan.index < date]
        updated = sarimax_update_state(fitted, history)
        forecast = updated.forecast(1).iloc[0]

        results.append(
            {
                "模型": "SARIMAX",
                "特徵版本": "無",
                "驗證方式": "固定模型",
                "h": 1,
                "城市": series.name,
                "月份": date,
                "實際": np.expm1(series.loc[date]),
                "預測": np.expm1(forecast),
                "上月實際": np.expm1(series.loc[date - 1]),
            }
        )

    train_test_series = series_with_nan[series_with_nan.index <= TEST_END]
    fitted = fit_sarimax(train_test_series)

    for date in series.index:
        if not (VALID_START <= date <= last_obs):
            continue

        history = series_with_nan[series_with_nan.index < date]
        updated = sarimax_update_state(fitted, history)
        forecast = updated.forecast(1).iloc[0]

        results.append(
            {
                "模型": "SARIMAX",
                "特徵版本": "無",
                "驗證方式": "固定模型",
                "h": 1,
                "城市": series.name,
                "月份": date,
                "實際": np.expm1(series.loc[date]),
                "預測": np.expm1(forecast),
                "上月實際": np.expm1(series.loc[date - 1]),
            }
        )

    return results


def sarimax_expanding_window(series, valid_start, last_obs):
    """
    SARIMAX 擴張視窗每月重訓。
    """
    results = []

    series_with_nan = series.copy()
    for period in series_with_nan.index:
        if is_covid(period):
            series_with_nan.loc[period] = np.nan

    for date in series_with_nan.index:
        if not (VALID_START <= date <= last_obs):
            continue

        history = series_with_nan[series_with_nan.index < date]

        fitted = fit_sarimax(history)
        forecast = fitted.forecast(1).iloc[0]

        results.append(
            {
                "模型": "SARIMAX",
                "特徵版本": "無",
                "驗證方式": "擴張視窗每月重訓",
                "h": 1,
                "城市": series.name,
                "月份": date,
                "實際": np.expm1(series.loc[date]),
                "預測": np.expm1(forecast),
                "上月實際": np.expm1(series.loc[date - 1]),
            }
        )

    return results


# ------------------------------------------------------------------
# 7. Ridge／RandomForest：固定模型與擴張視窗每月重訓
# ------------------------------------------------------------------

def ridge_random_forest_fixed_model(
    long,
    features,
    feature_version,
    train_end,
    valid_start,
    last_obs,
):
    """
    Ridge／RandomForest 固定模型。
    """
    results = []

    train = long[
        (long["s1"] == "train")
        & long[features].notna().all(axis=1)
        & long["t_mom"].notna()
    ]

    X_train = train[features]
    y_train = train["t_mom"]

    ridge_model = fit_ridge(X_train, y_train)
    rf_model = fit_random_forest(X_train, y_train)

    test = long[
        (long["s1"] == "test")
        & long[features].notna().all(axis=1)
        & long["t_mom"].notna()
    ]

    X_test = test[features]

    ridge_pred = predict_ridge(ridge_model, X_test)
    rf_pred = predict_random_forest(rf_model, X_test)

    for i, (_, row) in enumerate(test.iterrows()):
        results.append(
            {
                "模型": "Ridge",
                "特徵版本": feature_version,
                "驗證方式": "固定模型",
                "h": 1,
                "城市": row["城市"],
                "月份": row["date"],
                "實際": np.expm1(row["ln_y"]),
                "預測": convert_t_mom_to_level(row["ln_lag1"], ridge_pred[i]),
                "上月實際": np.expm1(row["ln_lag1"]),
            }
        )

        results.append(
            {
                "模型": "RandomForest",
                "特徵版本": feature_version,
                "驗證方式": "固定模型",
                "h": 1,
                "城市": row["城市"],
                "月份": row["date"],
                "實際": np.expm1(row["ln_y"]),
                "預測": convert_t_mom_to_level(row["ln_lag1"], rf_pred[i]),
                "上月實際": np.expm1(row["ln_lag1"]),
            }
        )

    train = long[
        (
            (long["s1"] == "train")
            | (long["s1"] == "test")
        )
        & long[features].notna().all(axis=1)
        & long["t_mom"].notna()
    ]

    X_train = train[features]
    y_train = train["t_mom"]

    ridge_model = fit_ridge(X_train, y_train)
    rf_model = fit_random_forest(X_train, y_train)

    valid = long[
        (long["s1"] == "valid")
        & long[features].notna().all(axis=1)
        & long["t_mom"].notna()
    ]

    X_valid = valid[features]

    ridge_pred = predict_ridge(ridge_model, X_valid)
    rf_pred = predict_random_forest(rf_model, X_valid)

    for i, (_, row) in enumerate(valid.iterrows()):
        results.append(
            {
                "模型": "Ridge",
                "特徵版本": feature_version,
                "驗證方式": "固定模型",
                "h": 1,
                "城市": row["城市"],
                "月份": row["date"],
                "實際": np.expm1(row["ln_y"]),
                "預測": convert_t_mom_to_level(row["ln_lag1"], ridge_pred[i]),
                "上月實際": np.expm1(row["ln_lag1"]),
            }
        )

        results.append(
            {
                "模型": "RandomForest",
                "特徵版本": feature_version,
                "驗證方式": "固定模型",
                "h": 1,
                "城市": row["城市"],
                "月份": row["date"],
                "實際": np.expm1(row["ln_y"]),
                "預測": convert_t_mom_to_level(row["ln_lag1"], rf_pred[i]),
                "上月實際": np.expm1(row["ln_lag1"]),
            }
        )

    return results


def ridge_random_forest_expanding_window(
    long,
    features,
    feature_version,
    valid_start,
    last_obs,
):
    """
    Ridge／RandomForest 擴張視窗每月重訓。
    """
    results = []

    for date in long["date"].unique():
        if not (VALID_START <= date <= last_obs):
            continue

        train = long[
            (
                (long["date"] < date)
                & (long["s1"] != "skip")
                & long[features].notna().all(axis=1)
                & long["t_mom"].notna()
            )
        ]

        if len(train) == 0:
            continue

        X_train = train[features]
        y_train = train["t_mom"]

        ridge_model = fit_ridge(X_train, y_train)
        rf_model = fit_random_forest(X_train, y_train)

        current = long[
            (long["date"] == date)
            & long[features].notna().all(axis=1)
            & long["t_mom"].notna()
        ]

        X_current = current[features]

        ridge_pred = predict_ridge(ridge_model, X_current)
        rf_pred = predict_random_forest(rf_model, X_current)

        for i, (_, row) in enumerate(current.iterrows()):
            results.append(
                {
                    "模型": "Ridge",
                    "特徵版本": feature_version,
                    "驗證方式": "擴張視窗每月重訓",
                    "h": 1,
                    "城市": row["城市"],
                    "月份": row["date"],
                    "實際": np.expm1(row["ln_y"]),
                    "預測": convert_t_mom_to_level(
                        row["ln_lag1"],
                        ridge_pred[i],
                    ),
                    "上月實際": np.expm1(row["ln_lag1"]),
                }
            )

            results.append(
                {
                    "模型": "RandomForest",
                    "特徵版本": feature_version,
                    "驗證方式": "擴張視窗每月重訓",
                    "h": 1,
                    "城市": row["城市"],
                    "月份": row["date"],
                    "實際": np.expm1(row["ln_y"]),
                    "預測": convert_t_mom_to_level(
                        row["ln_lag1"],
                        rf_pred[i],
                    ),
                    "上月實際": np.expm1(row["ln_lag1"]),
                }
            )

    return results


# ------------------------------------------------------------------
# 8. 多步預測
# ------------------------------------------------------------------

def ets_multistep(series, horizon, valid_start, last_obs):
    """
    ETS 多步預測（遞迴法）。
    """
    results = []

    adjusted_series, _ = build_covid_adjusted_series(np.expm1(series))
    adjusted_series = np.log1p(adjusted_series)

    train_test_series = adjusted_series[adjusted_series.index <= TEST_END]
    fitted = fit_ets(train_test_series)

    for date in adjusted_series.index:
        if not (VALID_START <= date <= last_obs):
            continue

        target_month = date + (horizon - 1)

        if target_month > last_obs:
            continue

        history = adjusted_series[adjusted_series.index < date]
        updated = ets_update_state(fitted, history)
        forecast = updated.forecast(horizon).iloc[horizon - 1]

        results.append(
            {
                "模型": "ETS",
                "特徵版本": "無",
                "驗證方式": "固定模型",
                "h": horizon,
                "城市": series.name,
                "月份": target_month,
                "實際": np.expm1(series.loc[target_month]),
                "預測": np.expm1(forecast),
                "上月實際": np.expm1(series.loc[date - 1]),
            }
        )

    return results


def sarimax_multistep(series, horizon, valid_start, last_obs):
    """
    SARIMAX 多步預測（遞迴法）。
    """
    results = []

    series_with_nan = series.copy()
    for period in series_with_nan.index:
        if is_covid(period):
            series_with_nan.loc[period] = np.nan

    train_test_series = series_with_nan[series_with_nan.index <= TEST_END]
    fitted = fit_sarimax(train_test_series)

    for date in series.index:
        if not (VALID_START <= date <= last_obs):
            continue

        target_month = date + (horizon - 1)

        if target_month > last_obs:
            continue

        history = series_with_nan[series_with_nan.index < date]
        updated = sarimax_update_state(fitted, history)
        forecast = updated.forecast(horizon).iloc[horizon - 1]

        results.append(
            {
                "模型": "SARIMAX",
                "特徵版本": "無",
                "驗證方式": "固定模型",
                "h": horizon,
                "城市": series.name,
                "月份": target_month,
                "實際": np.expm1(series.loc[target_month]),
                "預測": np.expm1(forecast),
                "上月實際": np.expm1(series.loc[date - 1]),
            }
        )

    return results


def ridge_rf_multistep(
    long,
    features,
    feature_version,
    horizon,
    valid_start,
    last_obs,
):
    """
    Ridge／RandomForest 多步預測（直接法）。
    """
    results = []

    long = long.copy()

    target = f"ln_y_h{horizon}"
    long[target] = long.groupby("城市")["ln_y"].shift(-(horizon - 1))

    long["t_mom_h"] = long[target] - long["ln_lag1"]

    train = long[
        (
            (long["s1"].isin(["train", "test"]))
            & (long["date"] + (horizon - 1) <= TEST_END)
            & long[features].notna().all(axis=1)
            & long["t_mom_h"].notna()
        )
    ]

    X_train = train[features]
    y_train = train["t_mom_h"]

    ridge_model = fit_ridge(X_train, y_train)
    rf_model = fit_random_forest(X_train, y_train)

    valid = long[
        (
            (long["s1"] == "valid")
            & (long["date"] + (horizon - 1) <= last_obs)
            & long[features].notna().all(axis=1)
            & long["t_mom_h"].notna()
        )
    ]

    X_valid = valid[features]

    ridge_pred = predict_ridge(ridge_model, X_valid)
    rf_pred = predict_random_forest(rf_model, X_valid)

    for i, (_, row) in enumerate(valid.iterrows()):
        target_month = row["date"] + (horizon - 1)

        results.append(
            {
                "模型": "Ridge",
                "特徵版本": feature_version,
                "驗證方式": "固定模型",
                "h": horizon,
                "城市": row["城市"],
                "月份": target_month,
                "實際": np.expm1(row[target]),
                "預測": convert_t_mom_to_level(
                    row["ln_lag1"],
                    ridge_pred[i],
                ),
                "上月實際": np.expm1(row["ln_lag1"]),
            }
        )

        results.append(
            {
                "模型": "RandomForest",
                "特徵版本": feature_version,
                "驗證方式": "固定模型",
                "h": horizon,
                "城市": row["城市"],
                "月份": target_month,
                "實際": np.expm1(row[target]),
                "預測": convert_t_mom_to_level(
                    row["ln_lag1"],
                    rf_pred[i],
                ),
                "上月實際": np.expm1(row["ln_lag1"]),
            }
        )

    return results


# ------------------------------------------------------------------
# 9. 平均模型
# ------------------------------------------------------------------

def average_models(all_df, members, average_name, rf_version="替代版"):
    df = all_df[all_df["模型"].isin(members)].copy()
    keep = ((~df["模型"].isin(["Ridge", "RandomForest"])) | (df["特徵版本"] == rf_version))
    df = df[keep]
    keys = ["驗證方式", "h", "城市", "月份"]
    grouped = df.groupby(keys)
    out = grouped.agg(實際=("實際", "first"), 預測=("預測", "mean"), 上月實際=("上月實際", "first"), 模型數=("模型", "nunique")).reset_index()
    n_bad = int((out["模型數"] != len(members)).sum())
    print(f"{average_name}：模型數不足而排除 {n_bad} 組")
    out = out[out["模型數"] == len(members)].drop(columns="模型數")
    out["模型"] = average_name
    out["特徵版本"] = (rf_version if {"Ridge", "RandomForest"} & set(members) else "無")
    return out

# ------------------------------------------------------------------
# 10. 115/11 預測
# ------------------------------------------------------------------

def forecast_next_month(
    long,
    wide_full,
    model_features,
    model_features_原始,
):
    """
    115/11 預測。
    """
    results = []

    for city in CITIES:
        series = np.log1p(wide_full[city])
        series.name = city

        series = series[series.index <= LAST_OBS]

        adjusted_series, _ = build_covid_adjusted_series(
            np.expm1(series)
        )
        adjusted_series = np.log1p(adjusted_series)

        fitted = fit_ets(adjusted_series)
        ets_forecast = fitted.forecast(1).iloc[0]

        assert (
            fitted.forecast(1).index[0] == FORECAST_MONTH
        ), "ETS 預測月份不是 2026/11"

        series_with_nan = series.copy()
        for period in series_with_nan.index:
            if is_covid(period):
                series_with_nan.loc[period] = np.nan

        fitted = fit_sarimax(series_with_nan)
        sarimax_forecast = fitted.forecast(1).iloc[0]

        assert (
            fitted.forecast(1).index[0] == FORECAST_MONTH
        ), "SARIMAX 預測月份不是 2026/11"

        train = long[
            (
                (long["date"] <= LAST_OBS)
                & (long["s1"] != "skip")
                & long[model_features].notna().all(axis=1)
                & long["t_mom"].notna()
            )
        ]

        X_train = train[model_features]
        y_train = train["t_mom"]

        ridge_model = fit_ridge(X_train, y_train)
        rf_model = fit_random_forest(X_train, y_train)

        current = long[
            (long["date"] == FORECAST_MONTH)
            & (long["城市"] == city)
        ]

        X_current = current[model_features]

        ridge_pred = predict_ridge(ridge_model, X_current)[0]
        rf_pred = predict_random_forest(rf_model, X_current)[0]

        ets_level = np.expm1(ets_forecast)
        sarimax_level = np.expm1(sarimax_forecast)
        ridge_level = convert_t_mom_to_level(
            current["ln_lag1"].iloc[0],
            ridge_pred,
        )
        rf_level = convert_t_mom_to_level(
            current["ln_lag1"].iloc[0],
            rf_pred,
        )

        average = np.mean(
            [
                ets_level,
                sarimax_level,
                ridge_level,
                rf_level,
            ]
        )

        thresholds = [50000, 100000, 200000]
        differences = [
            abs(average - threshold) / threshold * 100
            for threshold in thresholds
        ]

        is_boundary = min(differences) <= 5
        nearest_threshold = thresholds[
            differences.index(min(differences))
        ]

        results.append(
            {
                "城市": city,
                "ETS": ets_level,
                "SARIMAX": sarimax_level,
                "Ridge": ridge_level,
                "RandomForest": rf_level,
                "四模型平均": average,
                "等級": label_class(average),
                "是否邊界案例": "是" if is_boundary else "否",
                "最近門檻": nearest_threshold,
            }
        )

    return pd.DataFrame(results)


def forecast_next_12_months(long, wide_full, model_features):
    """
    未來 12 個月預測（2026/11～2027/10）。

    注意：
    - 假日資料只到 2026/12，2027 年的月份 Ridge／RF 只能用預測起點的特徵。
    - ETS／SARIMAX：用 ≤ 2026/10 的全部資料估計一次，再用 forecast(12) 遞迴預測 12 步。
    - Ridge／RF：用直接法，每個 h（1～12）各用 ≤ 2026/10 的全部非疫情資料訓練一個模型，
      特徵取 2026/11 那一列（預測起點），預測第 h 個月。
    """
    results = []

    # ETS
    ets_forecast = {}

    for city in CITIES:
        series = np.log1p(wide_full[city])

        series = series[series.index <= LAST_OBS]

        adjusted, _ = build_covid_adjusted_series(
            np.expm1(series)
        )

        adjusted = np.log1p(adjusted)

        model = fit_ets(adjusted)

        forecast = model.forecast(12)

        ets_forecast[city] = np.expm1(forecast)

    # SARIMAX
    sarimax_forecast = {}

    for city in CITIES:
        series = np.log1p(wide_full[city])

        series = series[series.index <= LAST_OBS]

        series = series.where(
            ~series.index.map(is_covid)
        )

        model = fit_sarimax(series)

        forecast = model.forecast(12)

        sarimax_forecast[city] = np.expm1(forecast)

    # Ridge、RandomForest
    ridge_forecast = {}

    rf_forecast = {}

    for h in range(1, 13):
        tmp = long.copy()

        tmp["target"] = tmp.groupby("城市")["ln_y"].shift(
            -(h - 1)
        ) - tmp["ln_lag1"]

        train = tmp[
            (tmp["s1"] != "skip")
            & (tmp["date"] + (h - 1) <= LAST_OBS)
            & ~(tmp["date"] + (h - 1)).map(is_covid)
            & tmp[model_features].notna().all(axis=1)
            & tmp["target"].notna()
        ]

        X_train = train[model_features]

        y_train = train["target"]

        ridge_model = fit_ridge(
            X_train,
            y_train,
        )

        rf_model = fit_random_forest(
            X_train,
            y_train,
        )

        forecast_rows = tmp[
            tmp["date"] == FORECAST_MONTH
        ]

        X_forecast = forecast_rows[model_features]

        ridge_pred = predict_ridge(
            ridge_model,
            X_forecast,
        )

        rf_pred = predict_random_forest(
            rf_model,
            X_forecast,
        )

        for i, row in forecast_rows.reset_index().iterrows():
            city = row["城市"]

            ridge_value = convert_t_mom_to_level(
                row["ln_lag1"],
                ridge_pred[i],
            )

            rf_value = convert_t_mom_to_level(
                row["ln_lag1"],
                rf_pred[i],
            )

            ridge_forecast[(city, h)] = ridge_value

            rf_forecast[(city, h)] = rf_value

    # 合併
    for city in CITIES:
        for h in range(1, 13):
            month = FORECAST_MONTH + (h - 1)

            ets_value = ets_forecast[city].iloc[h - 1]

            sarimax_value = sarimax_forecast[city].iloc[h - 1]

            ridge_value = ridge_forecast[(city, h)]

            rf_value = rf_forecast[(city, h)]

            reference = (
                ets_value
                + sarimax_value
            ) / 2

            for model_name, value in [
                ("Ridge", ridge_value),
                ("RandomForest", rf_value),
            ]:
                if not (
                    0.5 * reference
                    <= value
                    <= 1.5 * reference
                ):
                    print(
                        f"警告：{city} h={h} {model_name} 預測值 {value:.0f} "
                        f"超出 ETS 與 SARIMAX 平均值 {reference:.0f} 的 0.5～1.5 倍。"
                    )

            average = (
                ets_value
                + sarimax_value
                + ridge_value
                + rf_value
            ) / 4

            level = label_class(average)

            thresholds = [
                50000,
                100000,
                200000,
            ]

            nearest = min(
                thresholds,
                key=lambda threshold: abs(average - threshold),
            )

            is_boundary = (
                "是"
                if abs(average - nearest) / nearest <= 0.05
                else "否"
            )

            results.append(
                {
                    "城市": city,
                    "月份": month,
                    "h": h,
                    "ETS": ets_value,
                    "SARIMAX": sarimax_value,
                    "Ridge": ridge_value,
                    "RandomForest": rf_value,
                    "四模型平均": average,
                    "等級": level,
                    "是否邊界案例": is_boundary,
                    "最近門檻": nearest,
                }
            )

    forecast_12m = pd.DataFrame(results)

    assert len(forecast_12m) == 120

    assert forecast_12m.notna().all().all()

    assert forecast_12m[
        forecast_12m["h"] == 1
    ]["月份"].eq(FORECAST_MONTH).all()

    return forecast_12m

# ------------------------------------------------------------------
# 11. 係數與重要度
# ------------------------------------------------------------------

def ridge_coefficients(model, features):
    """
    Ridge 標準化係數表。
    """
    ridge = model.named_steps["ridge"]

    return pd.DataFrame(
        {
            "特徵": features,
            "標準化係數": ridge.coef_,
        }
    )


def random_forest_importance(model, features):
    """
    RandomForest 特徵重要度。
    """
    return pd.DataFrame(
        {
            "特徵": features,
            "重要度": model.feature_importances_,
        }
    )


# ------------------------------------------------------------------
# 主程式
# ------------------------------------------------------------------

if __name__ == "__main__":
    from features import build_features

    start_time = time.time()

    (
        long,
        wide_full,
        model_features,
        model_features_原始,
        task2_version_a_features,
        task2_version_a_features_原始,
        task2_version_b_features,
        task2_version_b_features_原始,
    ) = build_features()

    benchmark = build_benchmark_models(long, wide_full)

    ets_results = []
    sarimax_results = []
    ridge_rf_results = []
    multistep_results = []

    for city in CITIES:
        series = np.log1p(wide_full[city])
        series.name = city

        ets_results.extend(
            ets_fixed_model(
                series,
                TRAIN_END,
                VALID_START,
                LAST_OBS,
            )
        )

        ets_results.extend(
            ets_expanding_window(
                series,
                VALID_START,
                LAST_OBS,
            )
        )

        sarimax_results.extend(
            sarimax_fixed_model(
                series,
                TRAIN_END,
                VALID_START,
                LAST_OBS,
            )
        )

        sarimax_results.extend(
            sarimax_expanding_window(
                series,
                VALID_START,
                LAST_OBS,
            )
        )

        # h=1 已由固定模型產生，多步預測只跑 h=3、h=6
        for horizon in HORIZONS:
            ets_results.extend(
                ets_multistep(
                    series,
                    horizon,
                    VALID_START,
                    LAST_OBS,
                )
            )

            sarimax_results.extend(
                sarimax_multistep(
                    series,
                    horizon,
                    VALID_START,
                    LAST_OBS,
                )
            )

    for features, feature_version in [
        (model_features, "替代版"),
        (model_features_原始, "原始版"),
    ]:
        ridge_rf_results.extend(
            ridge_random_forest_fixed_model(
                long,
                features,
                feature_version,
                TRAIN_END,
                VALID_START,
                LAST_OBS,
            )
        )

        ridge_rf_results.extend(
            ridge_random_forest_expanding_window(
                long,
                features,
                feature_version,
                VALID_START,
                LAST_OBS,
            )
        )

        for horizon in HORIZONS:
            ridge_rf_results.extend(
                ridge_rf_multistep(
                    long,
                    features,
                    feature_version,
                    horizon,
                    VALID_START,
                    LAST_OBS,
                )
            )

    ets_df = pd.DataFrame(ets_results)
    sarimax_df = pd.DataFrame(sarimax_results)
    ridge_rf_df = pd.DataFrame(ridge_rf_results)

    base = pd.concat(
        [
            benchmark,
            ets_df,
            sarimax_df,
            ridge_rf_df,
        ]
    )

    ets_sarimax_average = average_models(
        base,
        ["ETS", "SARIMAX"],
        "ETS+SARIMAX平均",
    )

    four_model_average = average_models(
        base,
        ["ETS", "SARIMAX", "Ridge", "RandomForest"],
        "四模型平均",
    )

    forecast = forecast_next_month(
        long,
        wide_full,
        model_features,
        model_features_原始,
    )

    train = long[
        (
            (long["s1"].isin(["train", "test"]))
            & long[model_features].notna().all(axis=1)
            & long["t_mom"].notna()
        )
    ]

    ridge_model = fit_ridge(
        train[model_features],
        train["t_mom"],
    )

    rf_model = fit_random_forest(
        train[model_features],
        train["t_mom"],
    )

    ridge_coef = ridge_coefficients(ridge_model, model_features)
    rf_importance = random_forest_importance(rf_model, model_features)

    all_results = pd.concat(
        [
            base,
            ets_sarimax_average,
            four_model_average,
        ]
    )

    key = [
        "模型",
        "特徵版本",
        "驗證方式",
        "h",
        "城市",
        "月份",
    ]

    assert not all_results.duplicated(key).any(), "合併後仍有重複列"

    forecast_12m = forecast_next_12_months(long, wide_full, model_features)

    output = {
        "forecast_12m": forecast_12m,
        "all_results": all_results,
        "forecast": forecast,
        "ridge_coef": ridge_coef,
        "rf_importance": rf_importance,
    }

    with open(
        os.path.join(OUT_DIR, "models_output.pkl"),
        "wb",
    ) as file:
        pickle.dump(output, file)

    print(all_results.groupby(
        ["模型", "特徵版本", "驗證方式"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    ))

    print("總執行時間：", time.time() - start_time, "秒")