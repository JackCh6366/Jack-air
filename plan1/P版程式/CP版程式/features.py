# features.py
# -*- coding: utf-8 -*-
"""
features.py
------------------------------------------------------------------
用途：
1. 讀取旅客量與假日／選舉資料。
2. 產生所有特徵，完全沿用 prep2.py 的欄位與計算方式。
3. 額外產生疫情替代版本：lag12、滾動均12、去年同月比改用 2019 年同月替代。
4. 颱風特徵保留在特徵表，但不放入任何模型。
5. 輸出特徵表到 output_v3 資料夾。

注意：
- 原始版本欄位加 _原始 後綴保留。
- 疫情替代版本欄位維持原名。
- 疫情替代欄位標記哪些列的 lag12／滾動均12／去年同月比用到被替代的月份。
"""

import os
import warnings
import numpy as np
import pandas as pd

from common import (
    DATA_XLSX,
    CAL_XLSX,
    OUT_DIR,
    CITIES,
    BANGKOK_RAW,
    BANGKOK_USE,
    CITY_TO_LOCATION,
    P,
    ensure_output_dir,
    to_period,
    month_range,
    is_covid,
    label_class,
    build_covid_adjusted_series,
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. 讀取資料
# ------------------------------------------------------------------

def load_data():
    """
    讀取旅客量與假日／選舉資料。
    """
    x_ = pd.ExcelFile(CAL_XLSX)
    holidays = x_.parse("假期總表")
    elections = x_.parse("選舉日")

    holidays["日期"] = pd.to_datetime(holidays["日期"])
    elections["日期"] = pd.to_datetime(elections["日期"])

    data = pd.read_excel(DATA_XLSX)
    data = data.rename(columns={BANGKOK_RAW: BANGKOK_USE})

    data["date"] = [
        to_period(year, month)
        for year, month in zip(data["年度"], data["月份"])
    ]

    wide = data.sort_values("date").set_index("date")[CITIES].astype(float)

    return wide, holidays, elections


# ------------------------------------------------------------------
# 2. 日曆特徵
# ------------------------------------------------------------------

OFF_TYPES = ["放假", "補假", "調整放假", "放假（選舉）"]


def daily_calendar(location, holidays):
    """
    計算某地點的：
    - 休假日（含週末）
    - 平日假日
    - 補班日
    """
    days = pd.date_range("2010-11-01", "2027-02-28")
    weekend = pd.Series(days.dayofweek >= 5, index=days)

    location_holidays = holidays[holidays["地點"] == location]

    holiday_days = pd.Series(
        days.isin(
            set(
                location_holidays[
                    location_holidays["類型"].isin(OFF_TYPES)
                ]["日期"]
            )
        ),
        index=days,
    )

    makeup_days = pd.Series(
        days.isin(
            set(
                location_holidays[
                    location_holidays["類型"] == "補班"
                ]["日期"]
            )
        ),
        index=days,
    )

    is_off = (weekend | holiday_days) & ~makeup_days
    weekday_holiday = holiday_days & ~weekend

    return is_off, weekday_holiday, makeup_days


def month_calendar_features(location, prefix, holidays):
    """
    計算某地點的月度日曆特徵。
    """
    is_off, weekday_holiday, makeup_days = daily_calendar(location, holidays)

    days = pd.date_range("2010-11-01", "2027-02-28")
    month_series = pd.Series(days.to_period("M"), index=days)
    index = month_range("2011-01", "2026-12")

    features = pd.DataFrame(
        0,
        index=index,
        columns=[
            f"{prefix}_休假天數(含週末)",
            f"{prefix}_平日假日天數",
            f"{prefix}_補班天數",
            f"{prefix}_連假次數(≥3天含平日假)",
            f"{prefix}_最長連假天數",
        ],
    )

    features.iloc[:, 0] = (
        is_off.groupby(month_series).sum().reindex(index).values
    )
    features.iloc[:, 1] = (
        weekday_holiday.groupby(month_series).sum().reindex(index).values
    )
    features.iloc[:, 2] = (
        makeup_days.groupby(month_series).sum().reindex(index).values
    )

    is_off_values = is_off.values
    weekday_holiday_values = weekday_holiday.values
    runs = []
    i = 0
    n = len(is_off_values)

    while i < n:
        if is_off_values[i]:
            j = i
            while j + 1 < n and is_off_values[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1

    for start, end in runs:
        length = end - start + 1
        if length >= 3 and weekday_holiday_values[start:end + 1].any():
            month = days[start].to_period("M")
            if month in features.index:
                features.loc[
                    month,
                    f"{prefix}_連假次數(≥3天含平日假)",
                ] += 1
                features.loc[
                    month,
                    f"{prefix}_最長連假天數",
                ] = max(
                    features.loc[
                        month,
                        f"{prefix}_最長連假天數",
                    ],
                    length,
                )

    return features


def build_calendar_features(holidays, elections):
    """
    建立台灣與各機場所在地的日曆特徵。
    """
    taiwan = month_calendar_features("台灣", "TW", holidays)

    taiwan["TW_春節月"] = 0
    for date in holidays[
        (holidays["地點"] == "台灣")
        & holidays["假期名稱（中文）"].str.contains("除夕")
    ]["日期"]:
        taiwan.loc[date.to_period("M"), "TW_春節月"] = 1

    taiwan["TW_選舉月"] = 0
    for date in elections[elections["地點"] == "台灣"]["日期"]:
        taiwan.loc[date.to_period("M"), "TW_選舉月"] = 1

    days = pd.date_range("2010-11-01", "2027-02-28")
    month_series = pd.Series(days.to_period("M"), index=days)
    taiwan["週末天數"] = (
        pd.Series(days.dayofweek >= 5, index=days)
        .groupby(month_series)
        .sum()
        .reindex(taiwan.index)
        .values
    )

    destination = {
        city: month_calendar_features(
            location,
            "目的地",
            holidays,
        )
        for city, location in CITY_TO_LOCATION.items()
    }

    return taiwan, destination


# ------------------------------------------------------------------
# 3. 颱風特徵（保留但不進模型）
# ------------------------------------------------------------------

TYPHOON_RECORDS = [
    ("2012-08-02", "全"),
    ("2013-07-12", "半"),
    ("2013-07-13", "全"),
    ("2013-08-21", "半"),
    ("2014-07-23", "全"),
    ("2015-08-07", "半"),
    ("2015-08-08", "全"),
    ("2015-09-28", "全"),
    ("2015-09-29", "全"),
    ("2016-09-27", "全"),
    ("2016-09-28", "全"),
    ("2017-07-29", "半"),
    ("2017-07-30", "全"),
    ("2019-09-30", "全"),
    ("2019-10-01", "區"),
    ("2024-07-24", "全"),
    ("2024-07-25", "全"),
    ("2024-10-02", "全"),
    ("2024-10-03", "全"),
    ("2024-10-31", "全"),
    ("2025-07-07", "區"),
    ("2025-11-11", "全"),
    ("2026-07-10", "全"),
    ("2026-07-11", "全"),
    ("2026-07-12", "區"),
    ("2026-08-09", "區"),
    ("2026-10-22", "區"),
    ("2026-10-23", "全"),
    ("2026-10-24", "全"),
]


def build_typhoon_features():
    """
    建立颱風特徵，保留在特徵表但不放入任何模型。
    """
    typhoon = pd.DataFrame(
        TYPHOON_RECORDS,
        columns=["日期", "類型"],
    )
    typhoon["月份"] = pd.to_datetime(typhoon["日期"]).dt.to_period("M")

    index = month_range("2011-01", "2026-12")
    features = pd.DataFrame(index=index)

    features["颱風_全日停班課天數"] = (
        typhoon[typhoon["類型"] == "全"]
        .groupby("月份")
        .size()
    )
    features["颱風_半日停班課天數"] = (
        typhoon[typhoon["類型"] == "半"]
        .groupby("月份")
        .size()
    )
    features["颱風_分區停班課天數"] = (
        typhoon[typhoon["類型"] == "區"]
        .groupby("月份")
        .size()
    )

    features = features.fillna(0).astype(int)
    features["颱風_全市停班課天數合計"] = (
        features["颱風_全日停班課天數"]
        + features["颱風_半日停班課天數"]
    )
    features["颱風_停班課月"] = (
        features["颱風_全市停班課天數合計"] > 0
    ).astype(int)

    return features


# ------------------------------------------------------------------
# 4. 建立長表與特徵
# ------------------------------------------------------------------

def build_features():
    """
    建立所有特徵，完全沿用 prep2.py 的欄位與計算方式。
    """
    ensure_output_dir()

    wide, holidays, elections = load_data()
    taiwan, destination = build_calendar_features(holidays, elections)
    typhoon = build_typhoon_features()

    wide_full = wide.reindex(
        month_range("2011-01", "2026-11")
    )

    long = wide_full.stack(future_stack=True).reset_index()
    long.columns = ["date", "城市", "旅客量"]
    long = long.sort_values(["城市", "date"]).reset_index(drop=True)

    long["等級"] = long["旅客量"].map(label_class)

    grouped = long.groupby("城市")["旅客量"]

    for lag in [1, 2, 3, 12]:
        long[f"lag{lag}"] = grouped.shift(lag)

    long["滾動均3"] = grouped.transform(
        lambda series: series.shift(1).rolling(3).mean()
    )
    long["滾動均12"] = grouped.transform(
        lambda series: series.shift(1).rolling(12).mean()
    )

    long["去年同月比"] = grouped.shift(1) / grouped.shift(13)

    long["lag1等級"] = long["lag1"].map(label_class)
    long["lag12等級"] = long["lag12"].map(label_class)

    log_wide = np.log1p(wide_full)

    ratio = {
        city: (
            wide_full.drop(columns=city)
            / wide_full.drop(columns=city).shift(1)
        )
        .replace([np.inf], np.nan)
        .median(axis=1)
        for city in CITIES
    }

    peer_mean = {
        city: log_wide.drop(columns=city).mean(axis=1)
        for city in CITIES
    }

    long["同月其他機場log均值"] = [
        peer_mean[row.城市][row.date]
        for row in long.itertuples()
    ]

    long["同月其他機場月增率中位數"] = [
        ratio[row.城市][row.date]
        for row in long.itertuples()
    ]

    long["西元年"] = long["date"].dt.year
    long["月"] = long["date"].dt.month

    long["疫情期"] = long["date"].map(is_covid).astype(int)

    long = long.join(taiwan, on="date")

    destination_long = pd.concat(
        [
            destination[city].assign(城市=city)
            for city in CITIES
        ]
    ).rename_axis("date").reset_index()

    long = long.merge(
        destination_long,
        on=["date", "城市"],
        how="left",
    )

    long = long.join(typhoon, on="date")

    long = long.sort_values(["城市", "date"]).reset_index(drop=True)

    for column in [
        "lag1",
        "lag2",
        "lag3",
        "lag12",
        "滾動均3",
        "滾動均12",
    ]:
        long[f"ln_{column}"] = np.log1p(long[column])

    long["ln_yoy"] = np.log(
        long["去年同月比"]
        .replace([np.inf, -np.inf], np.nan)
        .clip(1e-3, 1e3)
    )

    long["ln_y"] = np.log1p(long["旅客量"])

    long["m_sin"] = np.sin(2 * np.pi * long["月"] / 12)
    long["m_cos"] = np.cos(2 * np.pi * long["月"] / 12)

    for city in CITIES:
        long[f"c_{city}"] = (long["城市"] == city).astype(int)

    # --------------------------------------------------------------
    # 疫情替代版本
    # --------------------------------------------------------------

    adjusted_features = []

    for city in CITIES:
        raw = wide_full[city]

        adjusted, is_replaced = build_covid_adjusted_series(raw)

        adjusted_long = pd.DataFrame(
            {
                "date": adjusted.index,
                "城市": city,
                "旅客量_替代": adjusted.values,
                "疫情替代": is_replaced.values,
            }
        )

        adjusted_features.append(adjusted_long)

    adjusted_long = pd.concat(adjusted_features)
    adjusted_long = adjusted_long.sort_values(
        ["城市", "date"]
    ).reset_index(drop=True)

    long = long.merge(
        adjusted_long,
        on=["date", "城市"],
        how="left",
    )

    adjusted_grouped = long.groupby("城市")["旅客量_替代"]

    long["lag12_替代"] = adjusted_grouped.shift(12)
    long["滾動均12_替代"] = adjusted_grouped.transform(
        lambda series: series.shift(1).rolling(12).mean()
    )
    long["去年同月比_替代"] = (
        adjusted_grouped.shift(1)
        / adjusted_grouped.shift(13)
    )

    long["ln_lag12_替代"] = np.log1p(long["lag12_替代"])
    long["ln_滾動均12_替代"] = np.log1p(long["滾動均12_替代"])
    long["ln_yoy_替代"] = np.log(
        long["去年同月比_替代"]
        .replace([np.inf, -np.inf], np.nan)
        .clip(1e-3, 1e3)
    )

    # --------------------------------------------------------------
    # 命名統一
    # --------------------------------------------------------------

    # 原始版本
    long["lag12_原始"] = long["lag12"]
    long["滾動均12_原始"] = long["滾動均12"]
    long["去年同月比_原始"] = long["去年同月比"]
    long["ln_lag12_原始"] = long["ln_lag12"]
    long["ln_滾動均12_原始"] = long["ln_滾動均12"]
    long["ln_yoy_原始"] = long["ln_yoy"]

    # 替代版本（覆蓋原名）
    long["lag12"] = long["lag12_替代"]
    long["滾動均12"] = long["滾動均12_替代"]
    long["去年同月比"] = long["去年同月比_替代"]
    long["ln_lag12"] = long["ln_lag12_替代"]
    long["ln_滾動均12"] = long["ln_滾動均12_替代"]
    long["ln_yoy"] = long["ln_yoy_替代"]

    # 刪除 _替代 後綴欄位
    for column in [
        "lag12_替代",
        "滾動均12_替代",
        "去年同月比_替代",
        "ln_lag12_替代",
        "ln_滾動均12_替代",
        "ln_yoy_替代",
    ]:
        long = long.drop(columns=[column])

    # --------------------------------------------------------------
    # 目標變數與切分
    # --------------------------------------------------------------

    long["t_mom"] = long["ln_y"] - long["ln_lag1"]

    def split1(month):
        if month <= P("2017-12"):
            return "train"
        if month <= P("2020-01"):
            return "test"
        if month <= P("2023-02"):
            return "skip"
        return "valid"

    long["s1"] = long["date"].map(split1)

    # --------------------------------------------------------------
    # trend_m
    # --------------------------------------------------------------

    long["trend_m"] = long["ln_lag1"] - long["ln_lag12"]
    long["trend_m_原始"] = long["ln_lag1"] - long["ln_lag12_原始"]

    # --------------------------------------------------------------
    # 等級欄位編碼
    # --------------------------------------------------------------

    class_to_num = {"D": 0, "C": 1, "B": 2, "A": 3}

    long["lag1等級_num"] = long["lag1等級"].map(class_to_num)
    long["lag12等級_num"] = long["lag12等級"].map(class_to_num)

    # --------------------------------------------------------------
    # 疫情替代標記修正
    # --------------------------------------------------------------

    def is_different(a, b):
        if pd.isna(a) and pd.isna(b):
            return False
        if pd.isna(a) or pd.isna(b):
            return True
        return a != b

    long["疫情替代"] = long.apply(
        lambda row: (
            is_different(row["lag12"], row["lag12_原始"])
            or is_different(row["滾動均12"], row["滾動均12_原始"])
            or is_different(row["去年同月比"], row["去年同月比_原始"])
        ),
        axis=1,
    )

    # --------------------------------------------------------------
    # 特徵清單
    # --------------------------------------------------------------

    base_features = [
        "ln_lag1",
        "ln_lag2",
        "ln_lag3",
        "ln_lag12",
        "ln_滾動均3",
        "ln_滾動均12",
        "ln_yoy",
        "m_sin",
        "m_cos",
        "週末天數",
    ]

    calendar_features = [
        "TW_春節月",
        "TW_平日假日天數",
        "TW_補班天數",
        "TW_連假次數(≥3天含平日假)",
        "TW_最長連假天數",
        "TW_選舉月",
        "目的地_平日假日天數",
        "目的地_最長連假天數",
    ]

    city_dummies = [f"c_{city}" for city in CITIES]

    model_features = base_features + calendar_features + city_dummies

    model_features_原始 = [
        (
            "ln_lag12_原始"
            if column == "ln_lag12"
            else (
                "ln_滾動均12_原始"
                if column == "ln_滾動均12"
                else (
                    "ln_yoy_原始"
                    if column == "ln_yoy"
                    else column
                )
            )
        )
        for column in model_features
    ]

    task2_version_a_features = (
        base_features
        + calendar_features
        + [
            "lag1等級_num",
            "lag12等級_num",
            "trend_m",
        ]
        + city_dummies
    )

    task2_version_a_features_原始 = [
        (
            "ln_lag12_原始"
            if column == "ln_lag12"
            else (
                "ln_滾動均12_原始"
                if column == "ln_滾動均12"
                else (
                    "ln_yoy_原始"
                    if column == "ln_yoy"
                    else (
                        "trend_m_原始"
                        if column == "trend_m"
                        else column
                    )
                )
            )
        )
        for column in task2_version_a_features
    ]

    # 版本 B：加入同月其他機場資訊。
    # 這兩欄是「即時估計」，用到同月其他機場的實際值；
    # 115/11 預測時這兩欄為空值，版本 B 不做 115/11 預測。
    task2_version_b_features = (
        task2_version_a_features
        + [
            "同月其他機場log均值",
            "同月其他機場月增率中位數",
        ]
    )

    task2_version_b_features_原始 = (
        task2_version_a_features_原始
        + [
            "同月其他機場log均值",
            "同月其他機場月增率中位數",
        ]
    )

    # --------------------------------------------------------------
    # 檢查所有特徵欄位是否存在
    # --------------------------------------------------------------

    all_features = (
        model_features
        + model_features_原始
        + task2_version_a_features
        + task2_version_a_features_原始
        + task2_version_b_features
        + task2_version_b_features_原始
    )

    missing_columns = [
        column
        for column in all_features
        if column not in long.columns
    ]

    if missing_columns:
        raise ValueError(
            f"特徵表缺少以下欄位：{missing_columns}"
        )

    # --------------------------------------------------------------
    # 輸出特徵表
    # --------------------------------------------------------------

    feature_path = os.path.join(OUT_DIR, "特徵表_v3.xlsx")
    long.to_excel(feature_path, index=False)

    return (
        long,
        wide_full,
        model_features,
        model_features_原始,
        task2_version_a_features,
        task2_version_a_features_原始,
        task2_version_b_features,
        task2_version_b_features_原始,
    )


# ------------------------------------------------------------------
# 5. 主程式
# ------------------------------------------------------------------

if __name__ == "__main__":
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

    print("特徵表已輸出：", os.path.join(OUT_DIR, "特徵表_v3.xlsx"))
    print("模型用特徵數（替代版）：", len(model_features))
    print("模型用特徵數（原始版）：", len(model_features_原始))
    print("任務二版本 A 特徵數：", len(task2_version_a_features))
    print("任務二版本 A 特徵數（原始版）：", len(task2_version_a_features_原始))
    print("任務二版本 B 特徵數：", len(task2_version_b_features))
    print("任務二版本 B 特徵數（原始版）：", len(task2_version_b_features_原始))