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


# ------------------------------------------------------------------
# 6. Excel 格式
# ------------------------------------------------------------------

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

    format_excel(output_path)

    print("已輸出：", output_path)