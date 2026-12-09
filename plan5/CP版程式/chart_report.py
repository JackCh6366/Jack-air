# chart_report.py
# -*- coding: utf-8 -*-
"""
chart_report.py
------------------------------------------------------------------
用途：
1. 讀取 output_v3/charts/ 的 23 張 PNG。
2. 用 PdfPages 輸出 output_v3/圖表與解釋說明_v3.pdf。
3. 每頁一張圖，上方標題、中間圖、下方 3～5 句中文說明。

注意：
- 只讀取 output_v3/charts/ 的 PNG。
- 只寫入 output_v3/圖表與解釋說明_v3.pdf。
- 不連網、不刪檔、不用 eval／exec／subprocess。
- 說明中的數字全部由程式從 models_output.pkl、classify_output.pkl 計算。
"""

import os
import pickle
import datetime
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from charts import setup_charts, load_data

from common import (
    OUT_DIR,
    CITIES,
    TEST_START,
    TEST_END,
    COVID_START,
    COVID_END,
    VALID_START,
    VALID_START_ALT,
    VALID_A_START,
    VALID_A_END,
    VALID_B_START,
    VALID_B_END,
    LAST_OBS,
    FORECAST_MONTH,
    mape,
    label_class,
)

# ------------------------------------------------------------------
# 1. 讀取結果
# ------------------------------------------------------------------

def load_outputs():
    """
    讀取 models_output.pkl、classify_output.pkl。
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

    return models_output, classify_output


# ------------------------------------------------------------------
# 2. 共用函式
# ------------------------------------------------------------------

def wrap_text(text, width=38):
    """
    自動換行。
    """
    return "\n".join(
        textwrap.wrap(
            text,
            width=width,
        )
    )


def add_page(
    pdf,
    title,
    image_path,
    explanation,
):
    """
    新增一頁。
    """
    fig = plt.figure(
        figsize=(8.27, 11.69),
    )

    fig.text(
        0.5,
        0.95,
        title,
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
    )

    if os.path.exists(image_path):
        image = plt.imread(image_path)

        ax = fig.add_axes(
            [
                0.05,
                0.25,
                0.9,
                0.65,
            ]
        )

        ax.imshow(image)
        ax.axis("off")

    else:
        fig.text(
            0.5,
            0.55,
            f"圖檔不存在：{os.path.basename(image_path)}",
            ha="center",
            va="center",
            fontsize=14,
        )

    fig.text(
        0.08,
        0.18,
        wrap_text(explanation),
        ha="left",
        va="top",
        fontsize=10,
    )

    pdf.savefig(fig)
    plt.close(fig)


# ------------------------------------------------------------------
# 3. 計算說明文字
# ------------------------------------------------------------------

def build_explanations(
    models_output,
    classify_output,
    features,
):
    """
    計算每張圖的說明文字。
    """
    df = models_output["all_results"]

    forecast = models_output["forecast"]

    classification_results = classify_output["results"]

    classification_forecast = classify_output["forecast"]

    explanations = {}

    # A1
    before_2019 = features[
        features["date"].dt.year == 2019
    ].groupby("城市")["旅客量"].mean()

    year_2025 = features[
        features["date"].dt.year == 2025
    ].groupby("城市")["旅客量"].mean()

    recovery = year_2025 / before_2019

    recovery_best = recovery.idxmax()

    recovery_worst = recovery.idxmin()

    explanations["A1_各機場月旅客量折線圖.png"] = (
        f"疫情前（2019 年）與 2025 年平均月旅客量最高的機場分別為 {before_2019.idxmax()} 與 {year_2025.idxmax()}。"
        f"恢復比例最高的機場為 {recovery_best}，比例為 {recovery[recovery_best]:.2f}。"
        f"恢復比例最低的機場為 {recovery_worst}，比例為 {recovery[recovery_worst]:.2f}。"
        "可觀察各機場的長期趨勢、季節波動與疫情期的中斷。"
    )

    # A2
    explanations["A2_直方圖與常態曲線.png"] = (
        "此圖比較原始值與 log 值的分布，並排除疫情期。"
        "若 log 值較接近常態曲線，代表對數轉換有助於讓分布更穩定。"
        "可依兩張直方圖的形狀判斷是否需要對數轉換。"
    )

    # A3
    explanations["A3_QQ圖.png"] = (
        "此圖為 log 值的 QQ 圖，並排除疫情期。"
        "若資料點較接近紅色直線，代表 log 值較接近常態分布。"
        "可觀察尾端是否有明顯偏離。"
    )

    # A4
    before_median = features[
        features["date"] < COVID_START
    ]["旅客量"].median()

    after_median = features[
        features["date"] > COVID_END
    ]["旅客量"].median()

    explanations["A4_盒鬚圖.png"] = (
        f"疫情前的旅客量中位數為 {before_median:.0f} 人次。"
        f"疫情後的旅客量中位數為 {after_median:.0f} 人次。"
        "可觀察各機場的分布差異與疫情前後的變化。"
    )

    # A5
    explanations["A5_季節指數盒鬚圖.png"] = (
        "此圖為各月份的季節指數盒鬚圖，並排除疫情期。"
        "季節指數為每月旅客量除以當年平均。"
        "可觀察哪些月份的旅客量較高或較低。"
    )

    # A6
    subset_a6 = features[
        ~features["date"].map(
            lambda period: COVID_START <= period <= COVID_END
        )
    ].copy()

    subset_a6["年平均"] = subset_a6.groupby(
        ["城市", subset_a6["date"].dt.year]
    )["旅客量"].transform("mean")

    subset_a6["季節指數"] = (
        subset_a6["旅客量"] / subset_a6["年平均"]
    )

    monthly_average = subset_a6.groupby(
        "月"
    )["季節指數"].mean()

    highest_month = monthly_average.idxmax()

    lowest_month = monthly_average.idxmin()

    explanations["A6_季節指數熱圖.png"] = (
        f"10 個機場平均的季節指數最高月份為 {highest_month} 月，"
        f"數值為 {monthly_average[highest_month]:.2f}。"
        f"最低月份為 {lowest_month} 月，"
        f"數值為 {monthly_average[lowest_month]:.2f}。"
        "可觀察各機場的季節型態是否相似。"
    )

    # A7
    pivot_a7 = features.pivot_table(
        index="date",
        columns="城市",
        values="旅客量",
    ).reindex(columns=CITIES)

    log_growth_a7 = np.log(
        pivot_a7 / pivot_a7.shift(1)
    )

    mask_a7 = (
        log_growth_a7.index.map(
            lambda period: COVID_START <= period <= COVID_END
        )
        | log_growth_a7.index.map(
            lambda period: COVID_START <= (period - 1) <= COVID_END
        )
    )

    log_growth_a7 = log_growth_a7[~mask_a7]

    correlation = log_growth_a7.corr()

    correlation_matrix = correlation.values.copy()

    np.fill_diagonal(
        correlation_matrix,
        np.nan,
    )

    max_index = np.nanargmax(
        correlation_matrix
    )

    max_row = max_index // len(CITIES)

    max_column = max_index % len(CITIES)

    max_city_1 = CITIES[max_row]

    max_city_2 = CITIES[max_column]

    max_value = correlation_matrix[
        max_row,
        max_column,
    ]

    explanations["A7_機場間相關係數熱圖.png"] = (
        f"相關係數最高的一組機場為 {max_city_1} 與 {max_city_2}，"
        f"相關係數為 {max_value:.2f}。"
        "可觀察哪些機場的月增率較為相似。"
    )

    # A8
    subset_a8 = features[
        (
            (features["date"] >= TEST_START)
            & (features["date"] <= TEST_END)
        )
        | (
            (features["date"] >= VALID_START)
            & (features["date"] <= LAST_OBS)
        )
    ].copy()

    subset_a8["期間"] = np.where(
        subset_a8["date"] <= TEST_END,
        "測試期",
        "驗證期",
    )

    validation_counts = subset_a8[
        subset_a8["期間"] == "驗證期"
    ]["等級"].value_counts()

    explanations["A8_等級分布.png"] = (
        f"驗證期 A 等級有 {validation_counts.get('A', 0)} 筆。"
        f"B 等級有 {validation_counts.get('B', 0)} 筆。"
        f"C 等級有 {validation_counts.get('C', 0)} 筆。"
        f"D 等級有 {validation_counts.get('D', 0)} 筆。"
        "可觀察各機場的等級組成是否相似。"
    )

    # B1
    subset_b1 = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    first_month = subset_b1[
        subset_b1["月份"] == VALID_START
    ]

    other_months = subset_b1[
        subset_b1["月份"] > VALID_START
    ]

    first_month_mape = mape(
        first_month["實際"],
        first_month["預測"],
    )

    other_months_mape = mape(
        other_months["實際"],
        other_months["預測"],
    )

    explanations["B1_驗證期實際vs預測.png"] = (
        f"四模型平均在驗證期第一個月（2023/03）的 MAPE 為 {first_month_mape:.2f}%。"
        f"其餘月份的 MAPE 為 {other_months_mape:.2f}%。"
        "可觀察預測值是否跟得上實際值的走勢。"
    )

    # B2
    subset_b2 = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    error_rate_b2 = (
        (subset_b2["預測"] - subset_b2["實際"])
        / subset_b2["實際"]
        * 100
    )

    mean_error = error_rate_b2.mean()

    std_error = error_rate_b2.std()

    explanations["B2_誤差率與散佈圖.png"] = (
        f"四模型平均誤差率的平均值（偏誤）為 {mean_error:.2f}%。"
        f"標準差為 {std_error:.2f}%。"
        "可觀察誤差率是否接近常態分布，以及預測值是否偏離實際值。"
    )

    # B3
    subset_b3 = df[
        (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    subset_b3 = subset_b3[
        (
            (~subset_b3["模型"].isin(["Ridge", "RandomForest"]))
            | (subset_b3["特徵版本"] == "替代版")
        )
    ]

    grouped_b3 = subset_b3.groupby(
        ["城市", "模型", "特徵版本"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    grouped_b3 = grouped_b3.reset_index()

    best_models = []

    for city in grouped_b3["城市"].unique():
        city_data = grouped_b3[
            grouped_b3["城市"] == city
        ]

        best = city_data.sort_values(
            0
        ).iloc[0]

        best_models.append(
            f"{city}：{best['模型']}（{best['特徵版本']}），MAPE {best[0]:.2f}%"
        )

    explanations["B3_各機場各模型MAPE.png"] = (
        "此圖為各機場 × 各模型的 MAPE。"
        "驗證期、固定模型、h=1。"
        "各機場 MAPE 最低的模型為："
        + "；".join(best_models)
        + "。"
        "可觀察不同機場是否有不同的最佳模型。"
    )

    # B4
    subset_b4 = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
    ]

    periods = {
        "測試期": (
            (subset_b4["月份"] >= TEST_START)
            & (subset_b4["月份"] <= TEST_END)
        ),
        "驗證期全期": (
            (subset_b4["月份"] >= VALID_START)
            & (subset_b4["月份"] <= LAST_OBS)
        ),
        "驗證期(2023/04起)": (
            (subset_b4["月份"] >= VALID_START_ALT)
            & (subset_b4["月份"] <= LAST_OBS)
        ),
        "驗證前段": (
            (subset_b4["月份"] >= VALID_A_START)
            & (subset_b4["月份"] <= VALID_A_END)
        ),
        "驗證後段": (
            (subset_b4["月份"] >= VALID_B_START)
            & (subset_b4["月份"] <= VALID_B_END)
        ),
    }

    average_mapes = []

    for period_name, mask in periods.items():
        period_data = subset_b4[mask]

        value = mape(
            period_data["實際"],
            period_data["預測"],
        )

        average_mapes.append(
            f"{period_name}：{value:.2f}%"
        )

    explanations["B4_各模型MAPE五期間比較.png"] = (
        "此圖為各模型 MAPE 在五個期間的比較。"
        "四模型平均在各期間的 MAPE 為："
        + "；".join(average_mapes)
        + "。"
        "可觀察四模型平均在不同期間的表現是否穩定。"
    )

    # B5
    subset_b5 = df[
        (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
        & (df["驗證方式"].isin(
            [
                "固定模型",
                "擴張視窗每月重訓",
            ]
        ))
    ]

    grouped_b5 = subset_b5.groupby(
        ["模型", "特徵版本", "驗證方式"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    grouped_b5 = grouped_b5.reset_index()

    pivot_b5 = grouped_b5.pivot_table(
        index=["模型", "特徵版本"],
        columns="驗證方式",
        values=0,
    )

    pivot_b5["差異"] = (
        pivot_b5["擴張視窗每月重訓"]
        - pivot_b5["固定模型"]
    )

    if (pivot_b5["差異"] < 0).all():
        least_improvement = pivot_b5.sort_values(
            "差異",
            ascending=False,
        ).iloc[0]

        explanations["B5_固定vs擴張視窗MAPE.png"] = (
            f"所有模型都改善，改善最少的是 {least_improvement.name[0]}（{least_improvement.name[1]}），"
            f"MAPE 從 {least_improvement['固定模型']:.2f}% 變為 {least_improvement['擴張視窗每月重訓']:.2f}%。"
            "可觀察擴張視窗是否真的能改善預測。"
        )

    else:
        best_improvement = pivot_b5.sort_values(
            "差異"
        ).iloc[0]

        worst_improvement = pivot_b5.sort_values(
            "差異",
            ascending=False,
        ).iloc[0]

        explanations["B5_固定vs擴張視窗MAPE.png"] = (
            f"擴張視窗相對固定模型改善最多的模型為 {best_improvement.name[0]}（{best_improvement.name[1]}），"
            f"MAPE 從 {best_improvement['固定模型']:.2f}% 變為 {best_improvement['擴張視窗每月重訓']:.2f}%。"
            f"變差最多的模型為 {worst_improvement.name[0]}（{worst_improvement.name[1]}），"
            f"MAPE 從 {worst_improvement['固定模型']:.2f}% 變為 {worst_improvement['擴張視窗每月重訓']:.2f}%。"
            "可觀察擴張視窗是否真的能改善預測。"
        )

    # B6
    subset_b6 = df[
        (df["模型"].isin(["Ridge", "RandomForest"]))
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    grouped_b6 = subset_b6.groupby(
        ["模型", "特徵版本"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    grouped_b6 = grouped_b6.reset_index()

    pivot_b6 = grouped_b6.pivot_table(
        index="模型",
        columns="特徵版本",
        values=0,
    )

    ridge_difference = (
        pivot_b6.loc["Ridge", "替代版"]
        - pivot_b6.loc["Ridge", "原始版"]
    )

    rf_difference = (
        pivot_b6.loc["RandomForest", "替代版"]
        - pivot_b6.loc["RandomForest", "原始版"]
    )

    explanations["B6_疫情替代版vs原始版.png"] = (
        f"Ridge 的驗證期 MAPE 從 {pivot_b6.loc['Ridge', '原始版']:.2f}% 變為 {pivot_b6.loc['Ridge', '替代版']:.2f}%，"
        f"差異為 {ridge_difference:.2f} 個百分點。"
        f"RandomForest 的驗證期 MAPE 從 {pivot_b6.loc['RandomForest', '原始版']:.2f}% 變為 {pivot_b6.loc['RandomForest', '替代版']:.2f}%，"
        f"差異為 {rf_difference:.2f} 個百分點。"
        "可觀察疫情替代版是否真的能改善預測。"
    )

    # B7
    subset_b7 = df[
        (df["驗證方式"] == "固定模型")
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    subset_b7 = subset_b7[
        (
            (~subset_b7["模型"].isin(["Ridge", "RandomForest"]))
            | (subset_b7["特徵版本"] == "替代版")
        )
    ]

    grouped_b7 = subset_b7.groupby(
        ["模型", "特徵版本", "h"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    grouped_b7 = grouped_b7.reset_index()

    average_b7 = grouped_b7[
        grouped_b7["模型"] == "四模型平均"
    ]

    h1 = average_b7[
        average_b7["h"] == 1
    ][0].values[0]

    h3 = average_b7[
        average_b7["h"] == 3
    ][0].values[0]

    h6 = average_b7[
        average_b7["h"] == 6
    ][0].values[0]

    h12 = average_b7[
        average_b7["h"] == 12
    ][0].values[0]

    max_h = average_b7.loc[
        average_b7[0].idxmax(),
        "h",
    ]

    max_value = average_b7[0].max()

    text = (
        f"四模型平均在 h=1、3、6、12 的 MAPE 分別為 {h1:.2f}%、{h3:.2f}%、{h6:.2f}%、{h12:.2f}%。"
        f"MAPE 最高的 h 為 {max_h}，數值為 {max_value:.2f}%。"
    )

    if h12 < max_value:
        text += "h=12 時最新資料剛好是去年同月，季節對齊，因此誤差反而下降。"

    explanations["B7_多步預測MAPE.png"] = text

    # B8
    subset_b8 = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    subset_b8 = subset_b8.copy()

    subset_b8["誤差率"] = (
        (subset_b8["預測"] - subset_b8["實際"])
        / subset_b8["實際"]
        * 100
    )

    max_error = subset_b8.loc[
        subset_b8["誤差率"].abs().idxmax()
    ]

    explanations["B8_誤差率熱圖.png"] = (
        f"誤差絕對值最大的機場為 {max_error['城市']}，"
        f"月份為 {max_error['月份']}，"
        f"誤差率為 {max_error['誤差率']:.2f}%。"
        "可觀察哪些機場或月份的誤差較大。"
    )

    # B9
    ridge_coef = models_output["ridge_coef"]

    ridge_coef = ridge_coef.sort_values(
        "標準化係數",
        key=abs,
        ascending=False,
    )

    top_3_ridge = ridge_coef.head(3)

    top_3_ridge_text = "；".join(
        [
            f"{row['特徵']}：{row['標準化係數']:.3f}"
            for _, row in top_3_ridge.iterrows()
        ]
    )

    explanations["B9_Ridge標準化係數.png"] = (
        f"Ridge 標準化係數前 3 名為：{top_3_ridge_text}。"
        "可觀察哪些特徵最重要。"
    )

    # B10
    rf_importance = models_output["rf_importance"]

    rf_importance = rf_importance.sort_values(
        "重要度",
        ascending=False,
    )

    top_3_rf = rf_importance.head(3)

    top_3_rf_text = "；".join(
        [
            f"{row['特徵']}：{row['重要度']:.3f}"
            for _, row in top_3_rf.iterrows()
        ]
    )

    explanations["B10_RF特徵重要度.png"] = (
        f"RF 特徵重要度前 3 名為：{top_3_rf_text}。"
        "可觀察哪些特徵最重要。"
    )

    # C1
    confusion_matrices = classify_output["confusion_matrices"]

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

    explanations["C1_迴歸再分級混淆矩陣.png"] = (
        f"迴歸再分級在驗證期的準確率為 {accuracy:.3f}。"
        f"相鄰等級錯誤數為 {adjacent_errors}。"
        "可觀察錯誤是否集中在相鄰等級。"
    )

    # C2
    subset_c2 = classification_results[
        (classification_results["切分"] == "任務一一致")
        & (classification_results["集合"] == "驗證期")
    ]

    best_accuracy = subset_c2.sort_values(
        "準確率",
        ascending=False,
    ).iloc[0]

    worst_accuracy = subset_c2.sort_values(
        "準確率"
    ).iloc[0]

    explanations["C2_各方法分類指標比較.png"] = (
        f"準確率最高的方法為 {best_accuracy['模型']}（{best_accuracy['特徵版本']}），"
        f"準確率為 {best_accuracy['準確率']:.3f}。"
        f"準確率最低的方法為 {worst_accuracy['模型']}（{worst_accuracy['特徵版本']}），"
        f"準確率為 {worst_accuracy['準確率']:.3f}。"
        "可觀察哪個方法在四個指標上表現較好。"
    )

    # C3
    subset_c3 = classification_results[
        (classification_results["切分"] == "任務一一致")
        & (classification_results["集合"] == "驗證期")
    ]

    regression_up = subset_c3[
        subset_c3["模型"] == "迴歸再分級"
    ]["往高一級錯誤比例"].values[0]

    rf_subset = subset_c3[
        subset_c3["模型"] == "RandomForest"
    ]

    rf_min = rf_subset[
        rf_subset["往高一級錯誤比例"]
        == rf_subset["往高一級錯誤比例"].min()
    ].iloc[0]

    rf_max = rf_subset[
        rf_subset["往高一級錯誤比例"]
        == rf_subset["往高一級錯誤比例"].max()
    ].iloc[0]

    explanations["C3_往高一級錯誤比例比較.png"] = (
        f"迴歸再分級的往高一級錯誤比例為 {regression_up:.0f}%。"
        f"RandomForest 分類的往高一級錯誤比例介於 {rf_min['往高一級錯誤比例']:.0f}%（{rf_min['特徵版本']}）～{rf_max['往高一級錯誤比例']:.0f}%（{rf_max['特徵版本']}）。"
        "可觀察哪個方法較偏向往高一級判斷。"
    )

    # D1
    boundary_cases = forecast[
        forecast["是否邊界案例"] == "是"
    ]

    boundary_text = "；".join(
        [
            f"{row['城市']}：四模型平均 {row['四模型平均']:.0f}，最近門檻 {row['最近門檻']}"
            for _, row in boundary_cases.iterrows()
        ]
    )

    explanations["D1_115年11月預測.png"] = (
        f"115/11 的邊界案例為：{boundary_text}。"
        "可觀察哪些機場的預測值接近門檻。"
        "可依此判斷分類結果是否可靠。"
    )

    # D2
    subset_d2 = classification_forecast[
        classification_forecast["特徵版本"] == "版本A 替代版"
    ]

    inconsistent = subset_d2[
        subset_d2["RF預測等級"]
        != subset_d2["迴歸再分級等級"]
    ]

    inconsistent_text = "；".join(
        [
            f"{row['城市']}：RF {row['RF預測等級']}，迴歸 {row['迴歸再分級等級']}"
            for _, row in inconsistent.iterrows()
        ]
    )

    explanations["D2_RF分類機率堆疊長條圖.png"] = (
        f"RF 分類等級與迴歸再分級等級不一致的機場為：{inconsistent_text}。"
        "可觀察各機場的機率分布，以及迴歸再分級的等級。"
    )

    # D3
    forecast_12m = models_output["forecast_12m"]

    level_counts = forecast_12m.groupby(
        "城市"
    )["等級"].nunique()

    changing_cities = level_counts[
        level_counts > 1
    ]

    changing_text = "；".join(
        [
            f"{city}：" + "、".join(
                [
                    f"{level} {count} 個月"
                    for level, count in forecast_12m[
                        forecast_12m["城市"] == city
                    ]["等級"].value_counts().reindex(
                        ["A", "B", "C", "D"]
                    ).dropna().items()
                ]
            )
            for city in changing_cities.index
        ]
    )

    boundary_cases = forecast_12m[
        forecast_12m["是否邊界案例"] == "是"
    ]

    boundary_count = len(boundary_cases)

    boundary_cities = boundary_cases["城市"].unique()

    total_average = forecast_12m.groupby(
        "月份"
    )["四模型平均"].sum()

    highest_month = total_average.idxmax()

    lowest_month = total_average.idxmin()

    explanations["D3_未來12個月預測.png"] = (
        f"各機場 12 個月中等級出現過幾種：{changing_text}。"
        f"邊界案例總數為 {boundary_count}，涉及機場為 {', '.join(boundary_cities)}。"
        f"四模型平均最高的月份為 {highest_month}，最低的月份為 {lowest_month}。"
        "可觀察各機場的預測趨勢與邊界案例。"
    )

    return explanations


# ------------------------------------------------------------------
# 4. 主程式
# ------------------------------------------------------------------

if __name__ == "__main__":
    setup_charts()

    models_output, classify_output = load_outputs()

    features = pd.read_excel(
        os.path.join(OUT_DIR, "特徵表_v3.xlsx")
    )

    features["date"] = pd.PeriodIndex(
        features["date"],
        freq="M",
    )

    features = features[
        features["旅客量"].notna()
    ]

    explanations = build_explanations(
        models_output,
        classify_output,
        features,
    )

    chart_dir = os.path.join(
        OUT_DIR,
        "charts",
    )

    output_path = os.path.join(
        OUT_DIR,
        "圖表與解釋說明_v3.pdf",
    )

    with PdfPages(
        output_path
    ) as pdf:
        # 第 1 頁封面
        fig = plt.figure(
            figsize=(8.27, 11.69),
        )

        fig.text(
            0.5,
            0.8,
            "旅客量預測：圖表與解釋說明（v3）",
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold",
        )

        fig.text(
            0.5,
            0.6,
            "資料期間：2011/01–2026/10",
            ha="center",
            va="center",
            fontsize=12,
        )

        fig.text(
            0.5,
            0.55,
            "切分方式：訓練 ≤2017/12、測試 2018/01–2020/01、驗證 2023/03–2026/10",
            ha="center",
            va="center",
            fontsize=12,
        )

        fig.text(
            0.5,
            0.5,
            "疫情處理方式：疫情期 2020/02–2023/02 不作為訓練或評估樣本",
            ha="center",
            va="center",
            fontsize=12,
        )

        fig.text(
            0.5,
            0.45,
            f"產生日期：{datetime.date.today()}",
            ha="center",
            va="center",
            fontsize=12,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # 第 2 頁重點摘要
        df = models_output["all_results"]

        forecast = models_output["forecast"]

        classification_results = classify_output["results"]

        subset = df[
            df["驗證方式"].isin(["固定模型", "無"])
            & (df["h"] == 1)
            & (df["月份"] >= VALID_START_ALT)
            & (df["月份"] <= LAST_OBS)
        ]

        # Ridge／RF 只保留替代版，其他模型（含基準）全部保留
        subset = subset[
            ~subset["模型"].isin(["Ridge", "RandomForest"])
            | (subset["特徵版本"] == "替代版")
        ]

        grouped = subset.groupby(["模型", "特徵版本"]).apply(
            lambda g: mape(g["實際"], g["預測"]))

        baselines = ["上月Naive", "去年同月", "上月×去年同期季節步長"]

        candidates = grouped[~grouped.index.get_level_values("模型").isin(baselines)]

        best_name = candidates.idxmin()

        best = candidates.min()

        average = grouped.loc[("四模型平均", "替代版")]

        seasonal = grouped.loc[("上月×去年同期季節步長", "無")]

        difference = average - seasonal

        best_classification = classification_results[
            (classification_results["切分"] == "任務一一致")
            & (classification_results["集合"] == "驗證期")
        ].sort_values(
            "準確率",
            ascending=False,
        ).iloc[0]

        boundary_cases = forecast[
            forecast["是否邊界案例"] == "是"
        ]

        boundary_text = "；".join(
            [
                f"{row['城市']}：四模型平均 {row['四模型平均']:.0f}，最近門檻 {row['最近門檻']}"
                for _, row in boundary_cases.iterrows()
            ]
        )

        subset_b1 = df[
            (df["模型"] == "四模型平均")
            & (df["驗證方式"] == "固定模型")
            & (df["h"] == 1)
            & (df["月份"] >= VALID_START)
            & (df["月份"] <= LAST_OBS)
        ]

        first_month = subset_b1[
            subset_b1["月份"] == VALID_START
        ]

        other_months = subset_b1[
            subset_b1["月份"] > VALID_START
        ]

        first_month_mape = mape(
            first_month["實際"],
            first_month["預測"],
        )

        other_months_mape = mape(
            other_months["實際"],
            other_months["預測"],
        )

        if first_month_mape > other_months_mape * 2:
            concentration_text = "驗證期的誤差主要集中在疫情解封後的第一個月。"

        else:
            concentration_text = "驗證期的誤差未明顯集中在疫情解封後的第一個月。"

        fig = plt.figure(
            figsize=(8.27, 11.69),
        )

        fig.text(
            0.5,
            0.95,
            "重點摘要",
            ha="center",
            va="top",
            fontsize=16,
            fontweight="bold",
        )

        fig.text(
            0.08,
            0.85,
            wrap_text(
                f"驗證期(2023/04起)、固定模型、h=1 MAPE 最低的模型為 {best_name[0]}（{best_name[1]}），"
                f"MAPE 為 {best:.2f}%。"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        fig.text(
            0.08,
            0.75,
            wrap_text(
                f"四模型平均的 MAPE 為 {average:.2f}%，"
                f"比『上月×去年同期季節步長』{('低' if difference < 0 else '高')} {abs(difference):.2f} 個百分點。"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        fig.text(
            0.08,
            0.65,
            wrap_text(
                f"任務一一致、驗證期準確率最高的分類方法為 {best_classification['模型']}（{best_classification['特徵版本']}），"
                f"準確率為 {best_classification['準確率']:.3f}。"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        fig.text(
            0.08,
            0.55,
            wrap_text(
                f"115/11 邊界案例為：{boundary_text}。"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        fig.text(
            0.08,
            0.45,
            wrap_text(
                f"四模型平均在 2023/03 單月的 MAPE 為 {first_month_mape:.2f}%，"
                f"其餘月份為 {other_months_mape:.2f}%，"
                f"{concentration_text}"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        forecast_12m = models_output["forecast_12m"]

        boundary_cases = forecast_12m[
            forecast_12m["是否邊界案例"] == "是"
        ]

        boundary_count = len(boundary_cases)

        changing_cities = forecast_12m.groupby(
            "城市"
        )["等級"].nunique()

        changing_cities = changing_cities[
            changing_cities > 1
        ].index.tolist()

        fig.text(
            0.08,
            0.35,
            wrap_text(
                f"未來 12 個月（2026/11～2027/10）共有 {boundary_count} 個邊界案例，"
                f"等級會變動的機場為 {', '.join(changing_cities)}。"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # 第 3～25 頁
        for image_name, explanation in explanations.items():
            image_path = os.path.join(
                chart_dir,
                image_name,
            )

            title = image_name.replace(
                ".png",
                "",
            ).replace(
                "_",
                " ",
            )

            add_page(
                pdf,
                title,
                image_path,
                explanation,
            )

        # 最後一頁限制說明
        fig = plt.figure(
            figsize=(8.27, 11.69),
        )

        fig.text(
            0.5,
            0.95,
            "限制說明",
            ha="center",
            va="top",
            fontsize=16,
            fontweight="bold",
        )

        fig.text(
            0.08,
            0.85,
            wrap_text(
                "ETS 疫情期用 2019 年同月值填補。"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        fig.text(
            0.08,
            0.75,
            wrap_text(
                "SARIMAX 疫情期設為缺值。"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        fig.text(
            0.08,
            0.65,
            wrap_text(
                "版本 B 為即時估計。"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        fig.text(
            0.08,
            0.55,
            wrap_text(
                "本版驗證期 2023/03 起，比較時請看『驗證期(2023/04起)』。"
            ),
            ha="left",
            va="top",
            fontsize=10,
        )

        pdf.savefig(fig)
        plt.close(fig)

    print("已輸出：", output_path)