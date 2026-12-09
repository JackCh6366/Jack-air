# report.py
# -*- coding: utf-8 -*-
"""
report.py
------------------------------------------------------------------
用途：
1. 讀取 output_v3 的 models_output.pkl、classify_output.pkl、特徵表_v3.xlsx。
2. 彙整所有結果並輸出建模結果_v3.xlsx。
3. 不重新訓練任何模型，只讀取已完成的結果。

注意：
- 只讀取 output_v3 資料夾。
- 只寫出 output_v3/建模結果_v3.xlsx。
- 不連網、不刪檔。
"""

import os
import pickle
import numpy as np
import pandas as pd

from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from common import (
    OUT_DIR,
    RESULT_XLSX,
    CITIES,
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
    regression_metrics,
    r2_by_city,
    mape,
    mae,
    rmse,
)

# ------------------------------------------------------------------
# 1. 讀取結果
# ------------------------------------------------------------------

def load_outputs():
    """
    讀取 models_output.pkl、classify_output.pkl、特徵表_v3.xlsx。
    """
    with open(
        os.path.join(OUT_DIR, "models_output.pkl"),
        "rb",
    ) as file:
        models_output = pickle.load(file)

    with open(
        os.path.join(OUT_DIR, "classify_output.pkl"),
        "rb",
    ) as file:
        classify_output = pickle.load(file)

    features = pd.read_excel(
        os.path.join(OUT_DIR, "特徵表_v3.xlsx")
    )

    return models_output, classify_output, features


# ------------------------------------------------------------------
# 2. 迴歸成績表
# ------------------------------------------------------------------

def build_regression_summary(all_results):
    """
    建立迴歸成績總表。
    """
    results = []

    grouped = all_results.groupby(
        ["模型", "特徵版本", "驗證方式", "h"]
    )

    for (model, feature_version, validation, horizon), group in grouped:
        periods = {
            "測試期": (
                (group["月份"] >= TEST_START)
                & (group["月份"] <= TEST_END)
            ),
            "驗證期全期": (
                (group["月份"] >= VALID_START)
                & (group["月份"] <= LAST_OBS)
            ),
            "驗證期(2023/04起)": (
                (group["月份"] >= VALID_START_ALT)
                & (group["月份"] <= LAST_OBS)
            ),
            "驗證前段": (
                (group["月份"] >= VALID_A_START)
                & (group["月份"] <= VALID_A_END)
            ),
            "驗證後段": (
                (group["月份"] >= VALID_B_START)
                & (group["月份"] <= VALID_B_END)
            ),
        }

        for period_name, mask in periods.items():
            subset = group[mask]

            if len(subset) == 0:
                continue

            naive = all_results[
                (all_results["模型"] == "上月Naive")
                & (all_results["城市"].isin(subset["城市"]))
                & (all_results["月份"].isin(subset["月份"]))
            ]

            naive_mae = mae(
                naive["實際"],
                naive["預測"],
            )

            metrics = regression_metrics(
                subset["實際"],
                subset["預測"],
                subset["上月實際"],
                naive_mae,
            )

            metrics["R2(各機場平均)"] = r2_by_city(
                subset,
                "實際",
                "預測",
                "城市",
            )

            results.append(
                {
                    "模型": model,
                    "特徵版本": feature_version,
                    "驗證方式": validation,
                    "h": horizon,
                    "期間": period_name,
                    "筆數": len(subset),
                    **metrics,
                }
            )

    return pd.DataFrame(results)


# ------------------------------------------------------------------
# 3. 各機場 MAPE
# ------------------------------------------------------------------

def build_city_mape(all_results):
    """
    各機場 MAPE（驗證期、h=1、固定模型）。
    """
    subset = all_results[
        (all_results["驗證方式"] == "固定模型")
        & (all_results["h"] == 1)
        & (all_results["月份"] >= VALID_START)
        & (all_results["月份"] <= LAST_OBS)
    ].copy()

    def model_display_name(row):
        if row["模型"] in ["Ridge", "RandomForest"]:
            return f"{row['模型']}({row['特徵版本']})"
        return row["模型"]

    subset["模型名稱"] = subset.apply(
        model_display_name,
        axis=1,
    )

    benchmark = all_results[
        (all_results["驗證方式"] == "無")
        & (all_results["h"] == 1)
        & (all_results["月份"] >= VALID_START)
        & (all_results["月份"] <= LAST_OBS)
    ].copy()

    benchmark["模型名稱"] = benchmark["模型"]

    combined = pd.concat(
        [
            subset,
            benchmark,
        ]
    )

    grouped = combined.groupby(
        ["城市", "模型名稱"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    pivot = grouped.unstack()

    return pivot


# ------------------------------------------------------------------
# 4. 多步預測
# ------------------------------------------------------------------

def build_multistep_summary(all_results):
    """
    多步預測（h=1/3/6 × 模型）。
    """
    subset = all_results[
        (all_results["驗證方式"] == "固定模型")
        & (all_results["月份"] >= VALID_START)
        & (all_results["月份"] <= LAST_OBS)
    ]

    grouped = subset.groupby(
        ["模型", "特徵版本", "h"]
    )

    results = []

    for (model, feature_version, horizon), group in grouped:
        naive = all_results[
            (all_results["模型"] == "上月Naive")
            & (all_results["城市"].isin(group["城市"]))
            & (all_results["月份"].isin(group["月份"]))
        ]

        naive_mae = mae(
            naive["實際"],
            naive["預測"],
        )

        metrics = regression_metrics(
            group["實際"],
            group["預測"],
            group["上月實際"],
            naive_mae,
        )

        results.append(
            {
                "模型": model,
                "特徵版本": feature_version,
                "h": horizon,
                **metrics,
            }
        )

    return pd.DataFrame(results)


# ------------------------------------------------------------------
# 5. 疫情替代比較
# ------------------------------------------------------------------

def build_covid_comparison(all_results):
    """
    疫情替代比較（Ridge、RF 替代版 vs 原始版）。
    """
    subset = all_results[
        (
            (all_results["模型"].isin(["Ridge", "RandomForest"]))
            & (all_results["驗證方式"] == "固定模型")
            & (all_results["h"] == 1)
            & (all_results["月份"] >= VALID_START)
            & (all_results["月份"] <= LAST_OBS)
        )
    ]

    grouped = subset.groupby(
        ["模型", "特徵版本"]
    )

    results = []

    for (model, feature_version), group in grouped:
        naive = all_results[
            (all_results["模型"] == "上月Naive")
            & (all_results["城市"].isin(group["城市"]))
            & (all_results["月份"].isin(group["月份"]))
        ]

        naive_mae = mae(
            naive["實際"],
            naive["預測"],
        )

        metrics = regression_metrics(
            group["實際"],
            group["預測"],
            group["上月實際"],
            naive_mae,
        )

        results.append(
            {
                "模型": model,
                "特徵版本": feature_version,
                **metrics,
            }
        )

    return pd.DataFrame(results)


def build_forecast_12m_sheets(
    models_output,
    writer,
):
    """
    新增「未來12個月預測」與「未來12個月明細」工作表。
    """
    forecast_12m = models_output["forecast_12m"]

    # 未來12個月預測
    forecast_pivot = forecast_12m.pivot_table(
        index="城市",
        columns="月份",
        values="四模型平均",
    ).reindex(CITIES)

    forecast_pivot.columns = [
        period.strftime("%Y/%m")
        for period in forecast_pivot.columns
    ]

    forecast_pivot = forecast_pivot.round(0).astype(int)

    forecast_pivot.to_excel(
        writer,
        sheet_name="未來12個月預測",
    )

    # 等級表
    level_pivot = forecast_12m.pivot_table(
        index="城市",
        columns="月份",
        values="等級",
        aggfunc="first",
    ).reindex(CITIES)

    level_pivot.columns = [
        period.strftime("%Y/%m")
        for period in level_pivot.columns
    ]

    start_row = forecast_pivot.shape[0] + 3

    level_pivot.to_excel(
        writer,
        sheet_name="未來12個月預測",
        startrow=start_row,
    )

    # 未來12個月明細
    detail = forecast_12m.copy()

    detail["月份"] = detail["月份"].dt.strftime("%Y/%m")

    detail.to_excel(
        writer,
        sheet_name="未來12個月明細",
        index=False,
    )


def build_presenter_sheets(
    models_output,
    classify_output,
    features,
    writer,
):
    """
    新增 5 張給一般大眾看的工作表。
    """
    features = features.copy()

    features["date"] = pd.PeriodIndex(
        features["date"],
        freq="M",
    )

    df = models_output["all_results"]

    forecast = models_output["forecast"]

    forecast_12m = models_output["forecast_12m"]

    classification_results = classify_output["results"]

    confusion_matrices = classify_output["confusion_matrices"]

    # --------------------------------------------------------------
    # 0.一頁結論
    # --------------------------------------------------------------

    comprehensive = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START_ALT)
        & (df["月份"] <= LAST_OBS)
    ]

    multi = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["月份"] >= VALID_START_ALT)
        & (df["月份"] <= LAST_OBS)
    ]

    naive = df[
        (df["模型"] == "上月Naive")
        & (df["驗證方式"] == "無")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START_ALT)
        & (df["月份"] <= LAST_OBS)
    ]

    comprehensive_mape = mape(
        comprehensive["實際"],
        comprehensive["預測"],
    )

    naive_mape = mape(
        naive["實際"],
        naive["預測"],
    )

    within_10 = (
        (
            (comprehensive["預測"] - comprehensive["實際"]).abs()
            / comprehensive["實際"]
        )
        <= 0.10
    ).mean()

    h1 = mape(
        multi[
            multi["h"] == 1
        ]["實際"],
        multi[
            multi["h"] == 1
        ]["預測"],
    )

    h6 = mape(
        multi[
            multi["h"] == 6
        ]["實際"],
        multi[
            multi["h"] == 6
        ]["預測"],
    )

    h12 = mape(
        multi[
            multi["h"] == 12
        ]["實際"],
        multi[
            multi["h"] == 12
        ]["預測"],
    )

    key = (
        "任務一一致",
        "無",
        "迴歸再分級",
        "驗證期",
    )

    confusion = confusion_matrices[key]

    accuracy = (
        confusion.values.diagonal().sum()
        / confusion.values.sum()
    )

    adjacent_errors = (
        confusion.iloc[
            0,
            1,
        ]
        + confusion.iloc[
            1,
            0,
        ]
        + confusion.iloc[
            1,
            2,
        ]
        + confusion.iloc[
            2,
            1,
        ]
        + confusion.iloc[
            2,
            3,
        ]
        + confusion.iloc[
            3,
            2,
        ]
    )

    total_errors = (
        confusion.values.sum()
        - confusion.values.diagonal().sum()
    )

    if adjacent_errors == total_errors:
        error_text = "錯的都只差一級"

    else:
        error_text = f"錯的中有 {adjacent_errors} 筆只差一級"

    boundary_cases = forecast[
        forecast["是否邊界案例"] == "是"
    ]

    boundary_text = "；".join(
        [
            f"{row['城市']}（預測 {row['四模型平均'] / 1e4:.1f} 萬，最近門檻 {row['最近門檻'] / 1e4:.0f} 萬）"
            for _, row in boundary_cases.iterrows()
        ]
    )

    changing_cities = forecast_12m.groupby(
        "城市"
    )["等級"].nunique()

    changing_cities = changing_cities[
        changing_cities > 1
    ].index.tolist()

    changing_cities = [
        city
        for city in CITIES
        if city in changing_cities
    ]

    changing_text = "；".join(
        [
            f"{city}：" + "、".join(
                [
                    f"{level} {int(count)} 個月"
                    for level, count in forecast_12m[
                        forecast_12m["城市"] == city
                    ]["等級"].value_counts().reindex(
                        ["A", "B", "C", "D"]
                    ).dropna().items()
                ]
            )
            for city in changing_cities
        ]
    )

    conclusion = pd.DataFrame(
        {
            "問題": [
                "這份分析在做什麼？",
                "預測準不準？",
                "比簡單方法好多少？",
                "預測越遠越不準嗎？",
                "等級判斷準不準？",
                "下個月要注意誰？",
                "未來 12 個月要注意誰？",
                "主要限制？",
            ],
            "答案": [
                "用 2011～2026 年 10 個航點的月旅客量，預測下個月和未來 12 個月的旅客量，並分成 A/B/C/D 四個等級。",
                f"疫情後平均誤差率 {comprehensive_mape:.1f}%，約 {within_10 * 100:.0f}% 的月份誤差在 10% 以內。",
                f"比「照抄上個月」少 {naive_mape - comprehensive_mape:.1f} 個百分點的誤差。",
                f"提前 1 個月 {h1:.1f}%、提前 6 個月 {h6:.1f}%、提前 12 個月 {h12:.1f}%。",
                f"約 {accuracy * 100:.0f}% 正確，{error_text}。",
                f"接近等級門檻的航點：{boundary_text}。",
                f"等級會變動的航點：{changing_text}。",
                "疫情期間（2020～2023 年初）的資料太特殊，沒有拿來訓練；解封後第一個月最難預測；預測越遠誤差越大；2027 年的國定假日尚未納入。",
            ],
        }
    )

    conclusion.to_excel(
        writer,
        sheet_name="0.一頁結論",
        index=False,
    )

    # --------------------------------------------------------------
    # 1.各機場指標
    # --------------------------------------------------------------

    models = [
        ("本專案綜合模型", "四模型平均", "固定模型", "替代版"),
        ("ETS", "ETS", "固定模型", "無"),
        ("SARIMAX", "SARIMAX", "固定模型", "無"),
        ("Ridge（替代版）", "Ridge", "固定模型", "替代版"),
        ("RandomForest（替代版）", "RandomForest", "固定模型", "替代版"),
        ("照抄上個月", "上月Naive", "無", "無"),
        ("上個月×去年同期漲跌", "上月×去年同期季節步長", "無", "無"),
    ]

    periods = {
        "疫情前實測（2018/01–2020/01）": (
            (df["月份"] >= TEST_START)
            & (df["月份"] <= TEST_END)
        ),
        "疫情後實測（2023/04–2026/10）": (
            (df["月份"] >= VALID_START_ALT)
            & (df["月份"] <= LAST_OBS)
        ),
    }

    results = []

    for period_name, period_mask in periods.items():
        for display_name, model, validation, feature_version in models:
            subset = df[
                (df["模型"] == model)
                & (df["驗證方式"] == validation)
                & (df["特徵版本"] == feature_version)
                & (df["h"] == 1)
                & period_mask
            ]

            for city in CITIES:
                city_data = subset[
                    subset["城市"] == city
                ]

                if len(city_data) == 0:
                    continue

                error_rate = (
                    (city_data["預測"] - city_data["實際"])
                    / city_data["實際"]
                )

                results.append(
                    {
                        "期間": period_name,
                        "機場": city,
                        "模型": display_name,
                        "月數": len(city_data),
                        "實際月平均（萬人次）": city_data["實際"].mean() / 1e4,
                        "預測月平均（萬人次）": city_data["預測"].mean() / 1e4,
                        "平均誤差率%": error_rate.abs().mean() * 100,
                        "平均每月差幾人": (city_data["預測"] - city_data["實際"]).abs().mean(),
                        "誤差在±5%內月份比例%": (error_rate.abs() <= 0.05).mean() * 100,
                        "誤差在±10%內月份比例%": (error_rate.abs() <= 0.10).mean() * 100,
                        "偏高(+)／偏低(−)%": error_rate.mean() * 100,
                        "R²": 1 - (
                            (city_data["實際"] - city_data["預測"]) ** 2
                        ).sum()
                        / (
                            (city_data["實際"] - city_data["實際"].mean()) ** 2
                        ).sum(),
                    }
                )

    metrics = pd.DataFrame(results)

    metrics["機場"] = pd.Categorical(
        metrics["機場"],
        categories=CITIES,
        ordered=True,
    )

    metrics = metrics.sort_values(
        [
            "期間",
            "機場",
            "平均誤差率%",
        ]
    )

    for column in [
        "實際月平均（萬人次）",
        "預測月平均（萬人次）",
        "平均誤差率%",
        "誤差在±5%內月份比例%",
        "誤差在±10%內月份比例%",
        "偏高(+)／偏低(−)%",
    ]:
        metrics[column] = metrics[column].round(1)

    metrics["平均每月差幾人"] = metrics["平均每月差幾人"].round(0).astype(int)

    metrics["R²"] = metrics["R²"].round(2)

    metrics.to_excel(
        writer,
        sheet_name="1.各機場指標",
        index=False,
    )

    # --------------------------------------------------------------
    # 2.逐月預測明細
    # --------------------------------------------------------------

    subset = df[
        (df["h"] == 1)
        & (df["驗證方式"].isin(["固定模型", "無"]))
        & (
            (
                (df["月份"] >= TEST_START)
                & (df["月份"] <= TEST_END)
            )
            | (
                (df["月份"] >= VALID_START_ALT)
                & (df["月份"] <= LAST_OBS)
            )
        )
    ]

    subset = subset[
        (
            (~subset["模型"].isin(["Ridge", "RandomForest"]))
            | (subset["特徵版本"] == "替代版")
        )
    ]

    pivot = subset.pivot_table(
        index=["城市", "月份"],
        columns="模型",
        values="預測",
    )

    actual = subset[
        subset["模型"] == "四模型平均"
    ].set_index(
        ["城市", "月份"]
    )["實際"]

    pivot["實際"] = actual

    pivot = pivot.reset_index()

    pivot["期間"] = np.where(
        pivot["月份"] <= TEST_END,
        "疫情前實測（2018/01–2020/01）",
        "疫情後實測（2023/04–2026/10）",
    )

    pivot["年月"] = pivot["月份"].dt.strftime("%Y/%m")

    pivot["本專案誤差率%"] = (
        (pivot["四模型平均"] - pivot["實際"])
        / pivot["實際"]
        * 100
    )

    pivot["是否在±10%內（是／否）"] = np.where(
        pivot["本專案誤差率%"].abs() <= 10,
        "是",
        "否",
    )

    pivot["機場"] = pd.Categorical(
        pivot["城市"],
        categories=CITIES,
        ordered=True,
    )

    pivot = pivot.sort_values(
        [
            "機場",
            "月份",
        ]
    )

    pivot = pivot[
        [
            "期間",
            "機場",
            "年月",
            "實際",
            "四模型平均",
            "ETS",
            "SARIMAX",
            "Ridge",
            "RandomForest",
            "上月Naive",
            "上月×去年同期季節步長",
            "本專案誤差率%",
            "是否在±10%內（是／否）",
        ]
    ]

    pivot.columns = [
        "期間",
        "機場",
        "年月",
        "實際",
        "本專案綜合模型",
        "ETS",
        "SARIMAX",
        "Ridge",
        "RandomForest",
        "照抄上個月",
        "上個月×去年同期漲跌",
        "本專案誤差率%",
        "是否在±10%內（是／否）",
    ]

    for column in [
        "實際",
        "本專案綜合模型",
        "ETS",
        "SARIMAX",
        "Ridge",
        "RandomForest",
        "照抄上個月",
        "上個月×去年同期漲跌",
    ]:
        pivot[column] = pivot[column].round(0).astype(int)

    pivot["本專案誤差率%"] = pivot["本專案誤差率%"].round(1)

    pivot.to_excel(
        writer,
        sheet_name="2.逐月預測明細",
        index=False,
    )

    # --------------------------------------------------------------
    # 3.下個月預測
    # --------------------------------------------------------------

    last_actual = features[
        features["date"] == FORECAST_MONTH - 1
    ].set_index("城市")["旅客量"]

    forecast_display = forecast.copy()

    forecast_display["115/10 實際"] = forecast_display["城市"].map(
        last_actual
    )

    forecast_display["較上月變化%"] = (
        (forecast_display["四模型平均"] - forecast_display["115/10 實際"])
        / forecast_display["115/10 實際"]
        * 100
    )

    forecast_display["最近門檻"] = (
        forecast_display["最近門檻"] / 1e4
    ).astype(int).astype(str) + " 萬"

    forecast_display = forecast_display[
        [
            "城市",
            "115/10 實際",
            "四模型平均",
            "較上月變化%",
            "等級",
            "是否邊界案例",
            "最近門檻",
            "ETS",
            "SARIMAX",
            "Ridge",
            "RandomForest",
        ]
    ]

    forecast_display.columns = [
        "機場",
        "115/10 實際（萬人次）",
        "115/11 預測（萬人次）",
        "較上月變化%",
        "預測等級",
        "是否接近門檻",
        "最近門檻",
        "ETS 預測（萬人次）",
        "SARIMAX 預測（萬人次）",
        "Ridge 預測（萬人次）",
        "RandomForest 預測（萬人次）",
    ]

    for column in [
        "115/10 實際（萬人次）",
        "115/11 預測（萬人次）",
        "ETS 預測（萬人次）",
        "SARIMAX 預測（萬人次）",
        "Ridge 預測（萬人次）",
        "RandomForest 預測（萬人次）",
    ]:
        forecast_display[column] = forecast_display[column] / 1e4

        forecast_display[column] = forecast_display[column].round(1)

    forecast_display["較上月變化%"] = forecast_display["較上月變化%"].round(1)

    forecast_display.to_excel(
        writer,
        sheet_name="3.下個月預測",
        index=False,
    )

    # --------------------------------------------------------------
    # 4.名詞對照
    # --------------------------------------------------------------

    glossary = pd.DataFrame(
        {
            "術語": [
                "MAPE",
                "平均誤差率",
                "MAE",
                "RMSE",
                "R²",
                "±5%/±10% 內比例",
                "偏高偏低",
                "h（提前幾個月）",
                "疫情前實測期間",
                "疫情後實測期間",
                "訓練期",
                "本專案綜合模型（四模型平均）",
                "ETS",
                "SARIMAX",
                "Ridge",
                "RandomForest",
                "照抄上個月",
                "上個月×去年同期漲跌",
                "等級 A/B/C/D（門檻 20 萬／10 萬／5 萬）",
                "接近門檻（邊界案例，離門檻 5% 以內）",
                "疫情期處理",
                "季節指數",
                "旺季／淡季",
            ],
            "白話說法": [
                "平均誤差率",
                "預測和實際平均差多少 %",
                "平均每個月差多少人",
                "偶爾錯很大的月份會被放大的誤差指標",
                "預測能跟上實際起伏的程度（最高 1）",
                "誤差在 5% 或 10% 以內的月份比例",
                "預測平均比實際多或少幾 %",
                "提前幾個月預測",
                "2018/01–2020/01，模型沒看過的考卷",
                "2023/04–2026/10，解封後的第二份考卷",
                "2011/01–2017/12，模型學習的資料",
                "四個方法預測的平均",
                "看趨勢和旺淡季的預測方法",
                "專門處理季節循環的預測方法",
                "把多種因素加權計算的預測方法",
                "很多棵決策樹投票的預測方法",
                "直接用上個月的數字當預測",
                "上個月的數字，套用去年同期的漲跌幅",
                "A ≥ 20 萬、B ≥ 10 萬、C ≥ 5 萬、D < 5 萬",
                "預測值離最近門檻 5% 以內",
                "2020/02–2023/02 不拿來訓練和評分",
                "某月旅客量 ÷ 當年平均",
                "比全年平均多或少 5% 以上的月份",
            ],
            "講解時可以這樣說": [
                "平均來說，我們的預測和實際大概差 5～6%，也就是 100 人約差 5～6 人。",
                "這是最重要的數字：越小越準，5% 左右就算很準。",
                "換成人數來看，大機場一個月差一萬人左右，小機場只差幾千人。",
                "這個數字會特別放大「偶爾錯很大」的月份，用來檢查有沒有失手的情況。",
                "越接近 1 代表預測越能跟上實際的起伏，0.9 就表示大部分變化都抓到了。",
                "十個月裡有幾個月猜得很接近，比例越高代表越穩定。",
                "正數代表常常猜太多，負數代表常常猜太少，接近 0 表示沒有固定偏向。",
                "提前 1 個月最準，提前越多個月越難，就像天氣預報一樣。",
                "我們拿 2018～2019 年當考卷，模型事先沒看過這段資料，用來測試真實功力。",
                "解封後的 2023 年 4 月到 2026 年 10 月是第二份考卷，檢查疫情後是不是還一樣準。",
                "模型用 2011～2017 年的資料，學習每個航點旅客量的規律。",
                "我們請四種方法各猜一次再取平均，就像多問幾位專家，比只問一位更穩。",
                "它會看最近的走勢和每年固定的旺淡季，越近的資料看得越重。",
                "它專門處理每年重複出現的起伏，例如暑假和過年。",
                "它把假期天數、去年同月等因素加權計算，找出影響旅客量的規律。",
                "它讓很多棵「決策樹」各自判斷再投票，擅長處理複雜的條件組合。",
                "最簡單的猜法：下個月就跟這個月一樣，用來證明模型有沒有比較厲害。",
                "拿上個月的數字，再套用去年同一時期的漲跌，是比照抄更聰明一點的簡單方法。",
                "每月 20 萬人以上是 A 級大航點，10～20 萬是 B 級，5～10 萬是 C 級，5 萬以下是 D 級。",
                "預測值離分級線不到 5%，實際可能落在上一級或下一級，要特別留意。",
                "疫情三年幾乎沒有旅客，不能代表正常狀況，所以先排除，避免模型學錯。",
                "1.1 代表這個月比全年平均多 10%，0.9 代表少 10%。",
                "顏色越紅越旺、越藍越淡，一眼就看得出每個航點的熱門月份。",
            ],
            "出現在哪裡": [
                "0.一頁結論、1.各機場指標、2.逐月預測明細、預測準不準？頁",
                "0.一頁結論、1.各機場指標、預測準不準？頁",
                "1.各機場指標",
                "1.各機場指標",
                "1.各機場指標",
                "1.各機場指標、2.逐月預測明細、預測準不準？頁",
                "1.各機場指標",
                "0.一頁結論、預測越遠越不準嗎？頁",
                "1.各機場指標、2.逐月預測明細",
                "1.各機場指標、2.逐月預測明細",
                "0.一頁結論",
                "0.一頁結論、1.各機場指標、2.逐月預測明細、3.下個月預測、4.名詞對照、預測跟實際差多少？頁",
                "1.各機場指標、2.逐月預測明細、3.下個月預測",
                "1.各機場指標、2.逐月預測明細、3.下個月預測",
                "1.各機場指標、2.逐月預測明細、3.下個月預測",
                "1.各機場指標、2.逐月預測明細、3.下個月預測",
                "0.一頁結論、1.各機場指標、2.逐月預測明細、比簡單方法好多少？頁",
                "0.一頁結論、1.各機場指標、2.逐月預測明細、比簡單方法好多少？頁",
                "0.一頁結論、3.下個月預測、4.名詞對照、下個月（115/11）預測頁",
                "0.一頁結論、3.下個月預測、4.名詞對照、下個月（115/11）預測頁",
                "0.一頁結論、4.名詞對照",
                "一年中哪幾個月最熱門？頁",
                "一年中哪幾個月最熱門？頁",
            ],
            "適合對誰說": [
                "大眾",
                "大眾",
                "技術人員",
                "技術人員",
                "技術人員",
                "大眾",
                "大眾",
                "大眾",
                "講解者",
                "講解者",
                "講解者",
                "大眾",
                "技術人員",
                "技術人員",
                "技術人員",
                "技術人員",
                "大眾",
                "大眾",
                "大眾",
                "大眾",
                "講解者",
                "技術人員",
                "大眾",
            ],
        }
    )

    glossary.to_excel(
        writer,
        sheet_name="4.名詞對照",
        index=False,
    )


def format_excel(path):
    """
    格式化 Excel：
    - 第一列字體加粗
    - 凍結首列
    - 百分比欄取 2 位小數
    - 準確率、F1、Kappa、MCC、R² 取 3 位
    - 旅客量取整數
    - 欄寬依內容自動調整（上限 40）
    """
    from openpyxl import load_workbook

    workbook = load_workbook(path)

    percentage_columns = [
        "MAPE",
        "MedAPE",
        "MPE",
        "方向正確率",
    ]

    three_decimal_columns = [
        "準確率",
        "Macro F1",
        "加權 Kappa",
        "MCC",
        "R2(合併)",
        "R2(各機場平均)",
    ]

    integer_columns = [
        "實際",
        "預測",
        "上月實際",
        "ETS",
        "SARIMAX",
        "Ridge",
        "RandomForest",
        "四模型平均",
    ]

    for sheet_name in workbook.sheetnames:
        worksheet = workbook[sheet_name]

        for cell in worksheet[1]:
            cell.font = Font(bold=True)

        worksheet.freeze_panes = "A2"

        headers = [
            cell.value
            for cell in worksheet[1]
        ]

        for column_index, header in enumerate(headers, start=1):
            column_letter = get_column_letter(column_index)

            if header in percentage_columns:
                for row in range(2, worksheet.max_row + 1):
                    worksheet.cell(
                        row=row,
                        column=column_index,
                    ).number_format = "0.00"

            elif header in three_decimal_columns:
                for row in range(2, worksheet.max_row + 1):
                    worksheet.cell(
                        row=row,
                        column=column_index,
                    ).number_format = "0.000"

            elif header in integer_columns:
                for row in range(2, worksheet.max_row + 1):
                    worksheet.cell(
                        row=row,
                        column=column_index,
                    ).number_format = "0"

            max_length = 0

            for row in range(1, worksheet.max_row + 1):
                value = worksheet.cell(
                    row=row,
                    column=column_index,
                ).value

                if value is not None:
                    max_length = max(
                        max_length,
                        len(str(value)),
                    )

            worksheet.column_dimensions[column_letter].width = min(
                max_length + 2,
                40,
            )

    workbook.save(path)


# ------------------------------------------------------------------
# 7. 主程式
# ------------------------------------------------------------------

if __name__ == "__main__":
    models_output, classify_output, features = load_outputs()

    all_results = models_output["all_results"]
    forecast = models_output["forecast"]
    ridge_coef = models_output["ridge_coef"]
    rf_importance = models_output["rf_importance"]

    classification_results = classify_output["results"]
    confusion_matrices = classify_output["confusion_matrices"]
    classification_forecast = classify_output["forecast"]

    regression_summary = build_regression_summary(all_results)
    city_mape = build_city_mape(all_results)
    multistep_summary = build_multistep_summary(all_results)
    covid_comparison = build_covid_comparison(all_results)

    ridge_coef = ridge_coef.sort_values(
        "標準化係數",
        key=abs,
        ascending=False,
    )

    rf_importance = rf_importance.sort_values(
        "重要度",
        ascending=False,
    )

    output_path = os.path.join(OUT_DIR, RESULT_XLSX)

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl",
    ) as writer:
        # 說明
        explanation = pd.DataFrame(
            {
                "項目": [
                    "資料期間",
                    "切分",
                    "疫情處理",
                    "颱風",
                    "版本 B",
                    "P 版與 C 版疫情期差異",
                ],
                "說明": [
                    "2011/01–2026/10",
                    "訓練 ≤2017/12、測試 2018/01–2020/01、驗證 2023/03–2026/10",
                    "疫情期 2020/02–2023/02 不作為訓練或評估樣本",
                    "颱風特徵保留但不放入任何模型",
                    "版本 B 加入同月其他機場資訊，屬於即時估計",
                    "P 版疫情期為 2020/02–2023/02（驗證期 2023/03 起）；"
                    "另一版本（C 版）疫情期為 2020/02–2023/03（驗證期 2023/04 起）。"
                    "兩版比較時請看『驗證期(2023/04起)』。",
                ],
            }
        )

        explanation.to_excel(
            writer,
            sheet_name="說明",
            index=False,
        )

        # 迴歸成績總表
        regression_summary.to_excel(
            writer,
            sheet_name="迴歸成績總表",
            index=False,
        )

        # 各機場 MAPE
        city_mape.to_excel(
            writer,
            sheet_name="各機場MAPE",
        )

        # 多步預測
        multistep_summary.to_excel(
            writer,
            sheet_name="多步預測",
            index=False,
        )

        # 疫情替代比較
        covid_comparison.to_excel(
            writer,
            sheet_name="疫情替代比較",
            index=False,
        )

        # Ridge 標準化係數
        ridge_coef.to_excel(
            writer,
            sheet_name="Ridge標準化係數",
            index=False,
        )

        # RF 特徵重要度
        rf_importance.to_excel(
            writer,
            sheet_name="RF特徵重要度",
            index=False,
        )

        # 分類成績總表
        classification_results.to_excel(
            writer,
            sheet_name="分類成績總表",
            index=False,
        )

        # 混淆矩陣
        start_row = 0

        for key, confusion in confusion_matrices.items():
            title = pd.DataFrame(
                {
                    "混淆矩陣": [str(key)],
                }
            )

            title.to_excel(
                writer,
                sheet_name="混淆矩陣",
                startrow=start_row,
                index=False,
            )

            confusion.to_excel(
                writer,
                sheet_name="混淆矩陣",
                startrow=start_row + 1,
            )

            start_row += confusion.shape[0] + 3

        # 115/11 預測
        forecast.to_excel(
            writer,
            sheet_name="115年11月預測",
            index=False,
        )

        classification_forecast.to_excel(
            writer,
            sheet_name="115年11月分類預測",
            index=False,
        )

        # 逐月預測明細
        monthly = all_results[
            (all_results["驗證方式"] == "固定模型")
            & (all_results["h"] == 1)
            & (all_results["月份"] >= VALID_START)
            & (all_results["月份"] <= LAST_OBS)
        ]

        monthly.to_excel(
            writer,
            sheet_name="逐月預測明細",
            index=False,
        )

        build_forecast_12m_sheets(models_output, writer)
        build_presenter_sheets(models_output, classify_output, features, writer)

    format_excel(output_path)

    print("已輸出：", output_path)