# charts_public.py
# -*- coding: utf-8 -*-
"""
charts_public.py
------------------------------------------------------------------
用途：
1. 讀取 output_v3 的 models_output.pkl、classify_output.pkl、特徵表_v3.xlsx。
2. 產生「給一般大眾看」的圖檔（PNG，200 dpi）。
3. 圖檔輸出到 output_v3/charts_public/。
4. 關鍵數字存成 output_v3/charts_public/public_numbers.json。

注意：
- 不連網、不刪檔。
- 只用 matplotlib、pandas、numpy。
- 說明文字中的數字由程式即時計算，不寫死。
"""

import os
import json
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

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

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. 共同設計規則
# ------------------------------------------------------------------

BACKGROUND = "#F4F3EE"

GRID_COLOR = "#DDDDDD"

MAIN_COLOR = "#1F4E79"

WARNING_COLOR = "#E07B39"

COMPARISON_COLOR = "#9E9E9E"

ACTUAL_COLOR = "#222222"

LEVEL_COLORS = {
    "A": "#1F4E79",
    "B": "#4F81BD",
    "C": "#A9C4E2",
    "D": "#DDDDDD",
}

CITY_NAMES = {
    "香港": "香港",
    "東京成田": "東京",
    "大阪關西": "大阪",
    "首爾仁川": "首爾",
    "曼谷": "曼谷",
    "新加坡": "新加坡",
    "上海浦東": "上海",
    "胡志明市": "胡志明市",
    "馬尼拉": "馬尼拉",
    "吉隆坡": "吉隆坡",
}

assert set(CITY_NAMES) == set(CITIES)

FIGSIZE = (11.69, 5.6)

FIGSIZE_GRID = (11.69, 8.27)

DPI = 200


def apply_style(ax, grid=True, grid_axis="y"):
    """
    套用共同設計規則。
    """
    ax.set_facecolor(BACKGROUND)

    ax.set_axisbelow(True)

    if grid:
        ax.grid(
            color=GRID_COLOR,
            linewidth=0.8,
            axis=grid_axis,
        )

    else:
        ax.grid(False)

    ax.tick_params(
        labelsize=12,
    )

    ax.xaxis.label.set_size(13)

    ax.yaxis.label.set_size(13)


def save_figure(
    fig,
    chart_dir,
    filename,
):
    """
    儲存圖檔。
    """
    fig.savefig(
        os.path.join(chart_dir, filename),
        dpi=DPI,
    )

    plt.close(fig)


# ------------------------------------------------------------------
# 2. 讀取資料
# ------------------------------------------------------------------

def load_public_data():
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

    features["date"] = pd.PeriodIndex(
        features["date"],
        freq="M",
    )

    features = features[
        features["旅客量"].notna()
    ]

    return models_output, classify_output, features


# ------------------------------------------------------------------
# 3. 資料探索圖
# ------------------------------------------------------------------

def plot_p03(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P03 旅客量走勢。
    """
    fig, axes = plt.subplots(
        5,
        2,
        figsize=FIGSIZE_GRID,
        sharex=True,
    )

    for i, (ax, city) in enumerate(
        zip(axes.ravel(), CITIES)
    ):
        subset = features[
            features["城市"] == city
        ].sort_values("date")

        ax.plot(
            subset["date"].dt.to_timestamp(),
            subset["旅客量"] / 1e4,
            color=MAIN_COLOR,
            linewidth=1.5,
        )

        ax.axvspan(
            COVID_START.to_timestamp(),
            COVID_END.to_timestamp(),
            color="grey",
            alpha=0.25,
        )

        if i == 0:
            ax.text(
                (
                    COVID_START.to_timestamp()
                    + (
                        COVID_END.to_timestamp()
                        - COVID_START.to_timestamp()
                    )
                    / 2
                ),
                ax.get_ylim()[1] * 0.9,
                "疫情",
                ha="center",
                va="top",
                fontsize=12,
            )

        average_2025 = subset[
            subset["date"].dt.year == 2025
        ]["旅客量"].mean() / 1e4

        ax.set_title(
            f"{CITY_NAMES[city]}｜2025 年月平均 {average_2025:.1f} 萬",
            fontsize=12,
        )

        ax.set_ylabel("萬人次")

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%Y")
        )

        apply_style(ax)

    fig.tight_layout()
    save_figure(
        fig,
        chart_dir,
        "P03_旅客量走勢.png",
    )


def plot_p04(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P04 疫情後恢復。
    """
    before = features[
        features["date"].dt.year == 2019
    ].groupby("城市")["旅客量"].mean()

    after = features[
        features["date"].dt.year == 2025
    ].groupby("城市")["旅客量"].mean()

    recovery = after / before

    recovery = recovery.sort_values()

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
    )

    y = np.arange(
        len(CITIES)
    )

    ax.barh(
        y - 0.2,
        before.reindex(recovery.index) / 1e4,
        height=0.4,
        color=COMPARISON_COLOR,
        label="2019 年月平均",
    )

    ax.barh(
        y + 0.2,
        after.reindex(recovery.index) / 1e4,
        height=0.4,
        color=MAIN_COLOR,
        label="2025 年月平均",
    )

    for i, city in enumerate(recovery.index):
        ax.text(
            after[city] / 1e4,
            i + 0.2,
            f"恢復 {recovery[city] * 100:.0f}%",
            va="center",
            fontsize=12,
        )

    ax.set_yticks(
        y,
    )

    ax.set_yticklabels(
        [
            CITY_NAMES[city]
            for city in recovery.index
        ],
    )

    ax.set_xlabel("萬人次")

    ax.legend(
        fontsize=12,
    )

    apply_style(
        ax,
        grid_axis="x",
    )

    fig.tight_layout()
    save_figure(
        fig,
        chart_dir,
        "P04_疫情後恢復.png",
    )


def plot_p05(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P05 旺季淡季。
    """
    subset = features[
        ~features["date"].map(
            lambda period: COVID_START <= period <= COVID_END
        )
    ].copy()

    subset["年平均"] = subset.groupby(
        ["城市", subset["date"].dt.year]
    )["旅客量"].transform("mean")

    subset["季節指數"] = (
        subset["旅客量"] / subset["年平均"]
    )

    pivot = subset.pivot_table(
        index="城市",
        columns="月",
        values="季節指數",
        aggfunc="mean",
    ).reindex(CITIES)

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
    )

    image = ax.imshow(
        pivot.values,
        cmap="RdYlBu_r",
        vmin=0.8,
        vmax=1.2,
        aspect="auto",
    )

    ax.set_xticks(
        range(12),
    )

    ax.set_xticklabels(
        [
            f"{month}月"
            for month in range(1, 13)
        ],
    )

    ax.set_yticks(
        range(len(CITIES)),
    )

    ax.set_yticklabels(
        [
            CITY_NAMES[city]
            for city in CITIES
        ],
    )

    for i in range(len(CITIES)):
        for j in range(12):
            value = pivot.iloc[
                i,
                j,
            ]

            if value >= 1.05:
                text = "旺"

            elif value <= 0.95:
                text = "淡"

            else:
                text = ""

            color = (
                "white"
                if abs(value - 1) > 0.15
                else "black"
            )

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=12,
                color=color,
            )

    colorbar = fig.colorbar(
        image,
        ax=ax,
    )

    colorbar.set_ticks(
        [
            0.8,
            1.0,
            1.2,
        ]
    )

    colorbar.set_ticklabels(
        [
            "-20%",
            "0%",
            "+20%",
        ]
    )

    colorbar.set_label(
        "比該年平均多／少"
    )

    apply_style(
        ax,
        grid=False,
    )

    fig.tight_layout()
    save_figure(
        fig,
        chart_dir,
        "P05_旺季淡季.png",
    )


def plot_p06(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P06 預測與實際。
    """
    df = models_output["all_results"]

    subset = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START_ALT)
        & (df["月份"] <= LAST_OBS)
    ]

    fig, axes = plt.subplots(
        5,
        2,
        figsize=FIGSIZE_GRID,
        sharex=True,
    )

    for ax, city in zip(axes.ravel(), CITIES):
        city_data = subset[
            subset["城市"] == city
        ].sort_values("月份")

        ax.plot(
            city_data["月份"].dt.to_timestamp(),
            city_data["實際"] / 1e4,
            color=ACTUAL_COLOR,
            linewidth=2,
        )

        ax.plot(
            city_data["月份"].dt.to_timestamp(),
            city_data["預測"] / 1e4,
            color=MAIN_COLOR,
            linestyle="--",
        )

        error_rate = mape(
            city_data["實際"],
            city_data["預測"],
        )

        ax.set_title(
            f"{CITY_NAMES[city]}｜平均誤差率 {error_rate:.1f}%",
            fontsize=12,
        )

        ax.set_ylabel("萬人次")

        ax.xaxis.set_major_locator(
            mdates.YearLocator()
        )

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%Y")
        )

        apply_style(ax)

    fig.legend(
        [
            "實際",
            "本專案綜合模型",
        ],
        loc="upper center",
        ncol=2,
        fontsize=12,
    )

    fig.tight_layout(
        rect=[
            0,
            0,
            1,
            0.95,
        ]
    )

    save_figure(
        fig,
        chart_dir,
        "P06_預測與實際.png",
    )


def plot_p07(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P07 預測準不準。
    """
    df = models_output["all_results"]

    subset = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START_ALT)
        & (df["月份"] <= LAST_OBS)
    ]

    error_rate = (
        (subset["預測"] - subset["實際"]).abs()
        / subset["實際"]
    )

    subset["誤差率"] = error_rate

    bins = [
        "誤差 5% 以內（很準）",
        "5～10%（還可以）",
        "超過 10%（偏差較大）",
    ]

    pivot = subset.pivot_table(
        index="城市",
        columns=pd.cut(
            subset["誤差率"],
            bins=[
                0,
                0.05,
                0.10,
                np.inf,
            ],
            labels=bins,
        ),
        values="誤差率",
        aggfunc="count",
    ).fillna(0)

    pivot = pivot.div(
        pivot.sum(axis=1),
        axis=0,
    ) * 100

    pivot = pivot.reindex(CITIES)

    total = pivot.mean()

    pivot.loc["全部航點"] = total

    pivot.index = [
        CITY_NAMES.get(city, city)
        for city in pivot.index
    ]

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
    )

    left = np.zeros(
        len(pivot)
    )

    colors = [
        MAIN_COLOR,
        "#A9C4E2",
        WARNING_COLOR,
    ]

    for i, column in enumerate(pivot.columns):
        ax.barh(
            pivot.index,
            pivot[column],
            left=left,
            color=colors[i],
            label=column,
        )

        for j, value in enumerate(pivot[column]):
            if value < 5:
                continue

            color = (
                "white"
                if i == 0
                else "black"
            )

            ax.text(
                left[j] + value / 2,
                j,
                f"{value:.0f}%",
                ha="center",
                va="center",
                fontsize=12,
                color=color,
            )

        left += pivot[column].values

    ax.invert_yaxis()

    ax.get_yticklabels()[-1].set_fontweight(
        "bold"
    )

    ax.set_xlabel("月份比例（%）")

    ax.legend(
        fontsize=12,
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
    )

    apply_style(
        ax,
        grid_axis="x",
    )

    fig.tight_layout()
    save_figure(
        fig,
        chart_dir,
        "P07_預測準不準.png",
    )


def plot_p08(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P08 各航點準確度。
    """
    df = models_output["all_results"]

    comprehensive = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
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

    comprehensive_mape = comprehensive.groupby(
        "城市"
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    naive_mape = naive.groupby(
        "城市"
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    comprehensive_mape = comprehensive_mape.sort_values()

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
    )

    y = np.arange(
        len(CITIES)
    )

    ax.barh(
        y - 0.2,
        comprehensive_mape.reindex(comprehensive_mape.index),
        height=0.4,
        color=MAIN_COLOR,
        label="本專案綜合模型",
    )

    ax.barh(
        y + 0.2,
        naive_mape.reindex(comprehensive_mape.index),
        height=0.4,
        color=COMPARISON_COLOR,
        label="照抄上個月",
    )

    for i, city in enumerate(comprehensive_mape.index):
        ax.text(
            comprehensive_mape[city],
            i - 0.2,
            f"{comprehensive_mape[city]:.1f}%",
            va="center",
            fontsize=12,
        )

        ax.text(
            naive_mape[city],
            i + 0.2,
            f"{naive_mape[city]:.1f}%",
            va="center",
            fontsize=12,
        )

    ax.set_yticks(
        y,
    )

    ax.set_yticklabels(
        [
            CITY_NAMES[city]
            for city in comprehensive_mape.index
        ],
    )

    ax.invert_yaxis()

    ax.set_xlabel("平均誤差率（%）")

    ax.legend(
        fontsize=12,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
    )

    apply_style(
        ax,
        grid_axis="x",
    )

    fig.tight_layout()
    save_figure(
        fig,
        chart_dir,
        "P08_各航點準確度.png",
    )


def plot_p09(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P09 比簡單方法好多少。
    """
    df = models_output["all_results"]

    comprehensive = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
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

    seasonal = df[
        (df["模型"] == "上月×去年同期季節步長")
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

    seasonal_mape = mape(
        seasonal["實際"],
        seasonal["預測"],
    )

    difference = naive_mape - comprehensive_mape

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
    )

    values = [
        naive_mape,
        seasonal_mape,
        comprehensive_mape,
    ]

    labels = [
        "照抄上個月",
        "上個月 × 去年同期漲跌",
        "本專案綜合模型",
    ]

    colors = [
        COMPARISON_COLOR,
        COMPARISON_COLOR,
        MAIN_COLOR,
    ]

    ax.bar(
        labels,
        values,
        color=colors,
    )

    for i, value in enumerate(values):
        ax.text(
            i,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=12,
        )

    ax.text(
        0.5,
        max(values) * 1.1,
        f"比照抄上個月少 {difference:.1f} 個百分點",
        ha="center",
        va="bottom",
        fontsize=12,
    )

    ax.set_ylabel("平均誤差率（%）")

    apply_style(ax)

    fig.tight_layout()
    save_figure(
        fig,
        chart_dir,
        "P09_比簡單方法好多少.png",
    )


def plot_p10(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P10 預測越遠。
    """
    df = models_output["all_results"]

    comprehensive = df[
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

    comprehensive_mape = comprehensive.groupby(
        "h"
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    naive_mape = mape(
        naive["實際"],
        naive["預測"],
    )

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
    )

    ax.plot(
        comprehensive_mape.index,
        comprehensive_mape.values,
        color=MAIN_COLOR,
        marker="o",
        label="本專案綜合模型",
    )

    ax.scatter(
        [
            1,
        ],
        [
            naive_mape,
        ],
        color=COMPARISON_COLOR,
        zorder=3,
        label="照抄上個月（只能提前 1 個月）",
    )

    ax.text(
        1.15,
        naive_mape,
        f"{naive_mape:.1f}%",
        va="center",
        fontsize=12,
    )

    for h in [
        1,
        3,
        6,
        12,
    ]:
        value = comprehensive_mape[h]

        ax.text(
            h,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=12,
        )

    ax.set_xticks(
        range(1, 13),
    )

    ax.set_xticklabels(
        [
            f"提前 {h} 個月"
            for h in range(1, 13)
        ],
        rotation=30,
    )

    ax.set_ylim(
        0,
        None,
    )

    ax.set_ylabel("平均誤差率（%）")

    ax.legend(
        fontsize=12,
    )

    apply_style(ax)

    fig.tight_layout()
    save_figure(
        fig,
        chart_dir,
        "P10_預測越遠.png",
    )


def plot_p11(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P11 等級判斷。
    """
    confusion_matrices = classify_output["confusion_matrices"]

    key = (
        "任務一一致",
        "無",
        "迴歸再分級",
        "驗證期",
    )

    confusion = confusion_matrices[key]

    total = confusion.values.sum()

    correct = confusion.values.diagonal().sum()

    adjacent = (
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

    far = total - correct - adjacent

    correct_per_100 = correct / total * 100

    adjacent_per_100 = adjacent / total * 100

    far_per_100 = far / total * 100

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
    )

    for i in range(10):
        for j in range(10):
            index = i * 10 + j

            if index < correct_per_100:
                color = MAIN_COLOR

            elif index < correct_per_100 + adjacent_per_100:
                color = WARNING_COLOR

            else:
                color = "red"

            ax.add_patch(
                plt.Rectangle(
                    (
                        0.1 + j * 0.08,
                        0.1 + i * 0.08,
                    ),
                    0.07,
                    0.07,
                    color=color,
                )
            )

    ax.set_xlim(
        0,
        1.05,
    )

    ax.set_ylim(
        0,
        1.05,
    )

    ax.set_aspect(
        "equal"
    )

    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        f"正確 {correct_per_100:.0f}／100、差一級 {adjacent_per_100:.0f}／100、差兩級以上 {far_per_100:.0f}／100",
        ha="center",
        va="top",
        fontsize=12,
    )

    ax.add_patch(
        plt.Rectangle(
            (
                0.1,
                0.02,
            ),
            0.07,
            0.07,
            color=MAIN_COLOR,
        )
    )

    ax.text(
        0.18,
        0.055,
        "判斷正確",
        va="center",
        fontsize=12,
    )

    ax.add_patch(
        plt.Rectangle(
            (
                0.35,
                0.02,
            ),
            0.07,
            0.07,
            color=WARNING_COLOR,
        )
    )

    ax.text(
        0.43,
        0.055,
        "只差一級",
        va="center",
        fontsize=12,
    )

    ax.add_patch(
        plt.Rectangle(
            (
                0.6,
                0.02,
            ),
            0.07,
            0.07,
            color="red",
        )
    )

    ax.text(
        0.68,
        0.055,
        "差兩級以上",
        va="center",
        fontsize=12,
    )

    apply_style(
        ax,
        grid=False,
    )

    fig.tight_layout()
    save_figure(
        fig,
        chart_dir,
        "P11_等級判斷.png",
    )


def plot_p12(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P12 下個月預測。
    """
    forecast = models_output["forecast"]

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
    )

    x = np.arange(
        len(CITIES)
    )

    actual = features[
        features["date"] == FORECAST_MONTH - 1
    ].set_index("城市")["旅客量"]

    ax.bar(
        x - 0.2,
        actual.reindex(CITIES) / 1e4,
        width=0.4,
        color=COMPARISON_COLOR,
        label="115/10 實際",
    )

    ax.bar(
        x + 0.2,
        forecast.set_index("城市").reindex(CITIES)["四模型平均"] / 1e4,
        width=0.4,
        color=MAIN_COLOR,
        label="115/11 預測",
    )

    for i, city in enumerate(CITIES):
        level = forecast[
            forecast["城市"] == city
        ]["等級"].values[0]

        if forecast[
            forecast["城市"] == city
        ]["是否邊界案例"].values[0] == "是":
            ax.text(
                i + 0.2,
                forecast[
                    forecast["城市"] == city
                ]["四模型平均"].values[0] / 1e4 + 1.0,
                "⚠ 接近門檻",
                ha="center",
                va="bottom",
                fontsize=12,
                color=WARNING_COLOR,
            )

        ax.text(
            i + 0.2,
            forecast[
                forecast["城市"] == city
            ]["四模型平均"].values[0] / 1e4,
            level,
            ha="center",
            va="bottom",
            fontsize=12,
        )

    for threshold in [
        5,
        10,
        20,
    ]:
        ax.axhline(
            threshold,
            color="grey",
            linestyle="--",
        )

        ax.text(
            len(CITIES) - 0.5,
            threshold,
            f"{threshold} 萬",
            ha="right",
            va="bottom",
            fontsize=12,
        )

    ax.set_xticks(
        x,
    )

    ax.set_xticklabels(
        [
            CITY_NAMES[city]
            for city in CITIES
        ],
        rotation=30,
    )

    ax.set_ylabel("萬人次")

    ax.legend(
        fontsize=12,
        loc="upper center",
    )

    apply_style(
        ax,
        grid_axis="y",
    )

    fig.tight_layout()
    save_figure(
        fig,
        chart_dir,
        "P12_下個月預測.png",
    )


def plot_p13(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P13 未來12個月預測。
    """
    forecast_12m = models_output["forecast_12m"]

    pivot = forecast_12m.pivot_table(
        index="城市",
        columns="月份",
        values="四模型平均",
    ).reindex(CITIES)

    level_pivot = forecast_12m.pivot_table(
        index="城市",
        columns="月份",
        values="等級",
        aggfunc="first",
    ).reindex(CITIES)

    boundary_pivot = forecast_12m.pivot_table(
        index="城市",
        columns="月份",
        values="是否邊界案例",
        aggfunc="first",
    ).reindex(CITIES)

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
    )

    for i in range(len(CITIES)):
        for j in range(len(pivot.columns)):
            value = pivot.iloc[
                i,
                j,
            ] / 1e4

            level = level_pivot.iloc[
                i,
                j,
            ]

            color = LEVEL_COLORS[level]

            ax.add_patch(
                plt.Rectangle(
                    (
                        j,
                        i,
                    ),
                    1,
                    1,
                    color=color,
                )
            )

            text_color = (
                "white"
                if level in [
                    "A",
                    "B",
                ]
                else "black"
            )

            ax.text(
                j + 0.5,
                i + 0.5,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=12,
                color=text_color,
            )

            if boundary_pivot.iloc[
                i,
                j,
            ] == "是":
                ax.add_patch(
                    plt.Rectangle(
                        (
                            j,
                            i,
                        ),
                        1,
                        1,
                        fill=False,
                        edgecolor=WARNING_COLOR,
                        linewidth=2,
                    )
                )

    ax.set_xlim(
        0,
        len(pivot.columns),
    )

    ax.set_ylim(
        0,
        len(CITIES),
    )

    ax.invert_yaxis()

    ax.set_xticks(
        np.arange(
            len(pivot.columns)
        ) + 0.5,
    )

    ax.set_xticklabels(
        [
            period.strftime("%Y/%m")
            for period in pivot.columns
        ],
        rotation=30,
    )

    ax.set_yticks(
        np.arange(
            len(CITIES)
        ) + 0.5,
    )

    ax.set_yticklabels(
        [
            CITY_NAMES[city]
            for city in CITIES
        ],
    )

    handles = [
        Patch(
            color=LEVEL_COLORS[level],
            label=label,
        )
        for level, label in [
            ("A", "A ≥ 20 萬"),
            ("B", "B ≥ 10 萬"),
            ("C", "C ≥ 5 萬"),
            ("D", "D < 5 萬"),
        ]
    ]

    handles.append(
        Patch(
            facecolor="none",
            edgecolor=WARNING_COLOR,
            linewidth=2,
            label="橘框＝接近門檻",
        )
    )

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        fontsize=12,
        frameon=False,
    )

    apply_style(
        ax,
        grid=False,
    )

    fig.tight_layout(
        rect=[
            0,
            0.08,
            1,
            1,
        ]
    )

    save_figure(
        fig,
        chart_dir,
        "P13_未來12個月預測.png",
    )


def plot_p14(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    P14 注意航點。
    """
    forecast = models_output["forecast"]

    forecast_12m = models_output["forecast_12m"]

    boundary_cities = forecast[
        forecast["是否邊界案例"] == "是"
    ]["城市"].tolist()

    changing_cities = forecast_12m.groupby(
        "城市"
    )["等級"].nunique()

    changing_cities = changing_cities[
        changing_cities > 1
    ].index.tolist()

    watch_cities = list(
        dict.fromkeys(
            boundary_cities + changing_cities
        )
    )

    watch_cities = [
        city
        for city in CITIES
        if city in watch_cities
    ]

    fig, axes = plt.subplots(
        len(watch_cities),
        1,
        figsize=FIGSIZE_GRID,
        sharex=True,
    )

    for ax, city in zip(
        np.atleast_1d(axes),
        watch_cities,
    ):
        actual = features[
            (features["城市"] == city)
            & (features["date"] >= pd.Period("2024-01", freq="M"))
            & (features["date"] <= LAST_OBS)
        ].sort_values("date")

        forecast_city = forecast_12m[
            forecast_12m["城市"] == city
        ].sort_values("月份")

        ax.plot(
            actual["date"].dt.to_timestamp(),
            actual["旅客量"] / 1e4,
            color=ACTUAL_COLOR,
            linewidth=2,
        )

        forecast_x = [
            LAST_OBS.to_timestamp(),
        ] + forecast_city["月份"].dt.to_timestamp().tolist()

        forecast_y = [
            actual[
                actual["date"] == LAST_OBS
            ]["旅客量"].values[0] / 1e4,
        ] + (forecast_city["四模型平均"] / 1e4).tolist()

        ax.plot(
            forecast_x,
            forecast_y,
            color=MAIN_COLOR,
            linestyle="--",
        )

        lower = [
            actual[
                actual["date"] == LAST_OBS
            ]["旅客量"].values[0] / 1e4,
        ] + (
            forecast_city[
                [
                    "ETS",
                    "SARIMAX",
                    "Ridge",
                    "RandomForest",
                ]
            ].min(axis=1) / 1e4
        ).tolist()

        upper = [
            actual[
                actual["date"] == LAST_OBS
            ]["旅客量"].values[0] / 1e4,
        ] + (
            forecast_city[
                [
                    "ETS",
                    "SARIMAX",
                    "Ridge",
                    "RandomForest",
                ]
            ].max(axis=1) / 1e4
        ).tolist()

        ax.fill_between(
            forecast_x,
            lower,
            upper,
            color=MAIN_COLOR,
            alpha=0.15,
        )

        threshold = forecast_city[
            "最近門檻"
        ].max() / 1e4

        ax.axhline(
            threshold,
            color=WARNING_COLOR,
            linestyle="--",
        )

        ax.text(
            1.01,
            threshold,
            f"{threshold:.0f} 萬",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=12,
            color=WARNING_COLOR,
        )

        ax.set_title(
            f"{CITY_NAMES[city]}｜門檻 {threshold:.0f} 萬",
            fontsize=12,
        )

        ax.set_ylabel("萬人次")

        ax.xaxis.set_major_locator(
            mdates.YearLocator()
        )

        ax.xaxis.set_minor_locator(
            mdates.MonthLocator(
                bymonth=[
                    1,
                    4,
                    7,
                    10,
                ]
            )
        )

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%Y")
        )

        apply_style(ax)

    fig.legend(
        [
            "實際",
            "本專案預測",
            "四種方法的預測範圍",
            "分級門檻",
        ],
        loc="upper center",
        ncol=4,
        fontsize=12,
    )

    fig.tight_layout(
        rect=[
            0,
            0,
            1,
            0.95,
        ]
    )

    save_figure(
        fig,
        chart_dir,
        "P14_注意航點.png",
    )


def save_public_numbers(
    models_output,
    classify_output,
    features,
    chart_dir,
):
    """
    儲存關鍵數字。
    """
    df = models_output["all_results"]

    forecast = models_output["forecast"]

    forecast_12m = models_output["forecast_12m"]

    comprehensive = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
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

    seasonal = df[
        (df["模型"] == "上月×去年同期季節步長")
        & (df["驗證方式"] == "無")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START_ALT)
        & (df["月份"] <= LAST_OBS)
    ]

    comprehensive_mape = round(
        mape(
            comprehensive["實際"],
            comprehensive["預測"],
        ),
        1,
    )

    naive_mape = round(
        mape(
            naive["實際"],
            naive["預測"],
        ),
        1,
    )

    seasonal_mape = round(
        mape(
            seasonal["實際"],
            seasonal["預測"],
        ),
        1,
    )

    improvement_pp = round(
        naive_mape - comprehensive_mape,
        1,
    )

    improvement_ratio = round(
        improvement_pp / naive_mape * 100,
        1,
    )

    within_5_pct = round(
        (
            (
                (comprehensive["預測"] - comprehensive["實際"]).abs()
                / comprehensive["實際"]
            )
            <= 0.05
        ).mean() * 100,
        1,
    )

    within_10_pct = round(
        (
            (
                (comprehensive["預測"] - comprehensive["實際"]).abs()
                / comprehensive["實際"]
            )
            <= 0.10
        ).mean() * 100,
        1,
    )

    multi = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["月份"] >= VALID_START_ALT)
        & (df["月份"] <= LAST_OBS)
    ]

    h_mape = {}

    for h in range(1, 13):
        h_mape[str(h)] = round(
            mape(
                multi[
                    multi["h"] == h
                ]["實際"],
                multi[
                    multi["h"] == h
                ]["預測"],
            ),
            1,
        )

    before = features[
        features["date"].dt.year == 2019
    ].groupby("城市")["旅客量"].mean()

    after = features[
        features["date"].dt.year == 2025
    ].groupby("城市")["旅客量"].mean()

    recovery = after / before

    recovery_max_city = CITY_NAMES[
        recovery.idxmax()
    ]

    recovery_max_pct = round(
        recovery.max() * 100,
        1,
    )

    recovery_min_city = CITY_NAMES[
        recovery.idxmin()
    ]

    recovery_min_pct = round(
        recovery.min() * 100,
        1,
    )

    recovered_count = int(
        (recovery >= 1).sum()
    )

    subset = features[
        ~features["date"].map(
            lambda period: COVID_START <= period <= COVID_END
        )
    ].copy()

    subset["年平均"] = subset.groupby(
        ["城市", subset["date"].dt.year]
    )["旅客量"].transform("mean")

    subset["季節指數"] = (
        subset["旅客量"] / subset["年平均"]
    )

    pivot = subset.pivot_table(
        index="城市",
        columns="月",
        values="季節指數",
        aggfunc="mean",
    )

    peak_months = [
        f"{month}月"
        for month in pivot.columns
        if (pivot[month] >= 1.05).sum() >= 5
    ]

    low_months = [
        f"{month}月"
        for month in pivot.columns
        if (pivot[month] <= 0.95).sum() >= 5
    ]

    city_mape = comprehensive.groupby(
        "城市"
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    naive_city = naive.groupby(
        "城市"
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    city_mape_min = round(
        city_mape.min(),
        1,
    )

    city_mape_max = round(
        city_mape.max(),
        1,
    )

    best_city = CITY_NAMES[
        city_mape.idxmin()
    ]

    best_mape = round(
        city_mape.min(),
        1,
    )

    worst_city = CITY_NAMES[
        city_mape.idxmax()
    ]

    worst_mape = round(
        city_mape.max(),
        1,
    )

    beat_naive_count = int(
        (
            city_mape
            < naive_city.reindex(city_mape.index)
        ).sum()
    )

    confusion_matrices = classify_output["confusion_matrices"]

    key = (
        "任務一一致",
        "無",
        "迴歸再分級",
        "驗證期",
    )

    confusion = confusion_matrices[key]

    total = confusion.values.sum()

    correct = confusion.values.diagonal().sum()

    adjacent = (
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

    far = total - correct - adjacent

    class_accuracy_pct = round(
        correct / total * 100,
        1,
    )

    class_adjacent_pct = round(
        adjacent / total * 100,
        1,
    )

    class_far_pct = round(
        far / total * 100,
        1,
    )

    class_errors_all_adjacent = bool(
        far == 0
    )

    boundary_next_month = []

    for _, row in forecast[
        forecast["是否邊界案例"] == "是"
    ].iterrows():
        boundary_next_month.append(
            {
                "city": CITY_NAMES[row["城市"]],
                "forecast_wan": round(
                    row["四模型平均"] / 1e4,
                    1,
                ),
                "threshold_wan": round(
                    row["最近門檻"] / 1e4,
                    1,
                ),
                "level": row["等級"],
            }
        )

    changing_12m = []

    for city in CITIES:
        levels = forecast_12m[
            forecast_12m["城市"] == city
        ]["等級"].value_counts()

        if len(levels) > 1:
            changing_12m.append(
                {
                    "city": CITY_NAMES[city],
                    "levels": {
                        level: int(count)
                        for level, count in levels.reindex(
                            ["A", "B", "C", "D"]
                        ).dropna().items()
                    },
                }
            )

    watch_cities = list(
        dict.fromkeys(
            [
                item["city"]
                for item in boundary_next_month
            ]
            + [
                item["city"]
                for item in changing_12m
            ]
        )
    )

    watch_cities = [
        CITY_NAMES[city]
        for city in CITIES
        if CITY_NAMES[city] in watch_cities
    ]

    numbers = {
        "comprehensive_mape": comprehensive_mape,
        "naive_mape": naive_mape,
        "seasonal_mape": seasonal_mape,
        "improvement_pp": improvement_pp,
        "improvement_ratio": improvement_ratio,
        "within_5_pct": within_5_pct,
        "within_10_pct": within_10_pct,
        "h_mape": h_mape,
        "recovery_max_city": recovery_max_city,
        "recovery_max_pct": recovery_max_pct,
        "recovery_min_city": recovery_min_city,
        "recovery_min_pct": recovery_min_pct,
        "recovered_count": recovered_count,
        "peak_months": peak_months,
        "low_months": low_months,
        "city_mape_min": city_mape_min,
        "city_mape_max": city_mape_max,
        "best_city": best_city,
        "best_mape": best_mape,
        "worst_city": worst_city,
        "worst_mape": worst_mape,
        "beat_naive_count": beat_naive_count,
        "class_accuracy_pct": class_accuracy_pct,
        "class_adjacent_pct": class_adjacent_pct,
        "class_far_pct": class_far_pct,
        "class_errors_all_adjacent": class_errors_all_adjacent,
        "boundary_next_month": boundary_next_month,
        "changing_12m": changing_12m,
        "watch_cities": watch_cities,
        "forecast_month": "2026-11",
    }

    text = json.dumps(
        numbers,
        ensure_ascii=False,
        indent=2,
    )

    with open(
        os.path.join(chart_dir, "public_numbers.json"),
        "w",
        encoding="utf-8",
    ) as file:
        file.write(text)


def main():
    """
    依序產生所有圖。
    """
    chart_dir = os.path.join(
        OUT_DIR,
        "charts_public",
    )

    if not os.path.exists(chart_dir):
        os.makedirs(chart_dir)

    setup_charts()

    models_output, classify_output, features = load_public_data()

    plot_functions = [
        plot_p03,
        plot_p04,
        plot_p05,
        plot_p06,
        plot_p07,
        plot_p08,
        plot_p09,
        plot_p10,
        plot_p11,
        plot_p12,
        plot_p13,
        plot_p14,
    ]

    success_count = 0
    failure_count = 0

    for plot_function in plot_functions:
        try:
            plot_function(
                models_output,
                classify_output,
                features,
                chart_dir,
            )

            success_count += 1

        except Exception as error:
            failure_count += 1

            print(
                f"圖 {plot_function.__name__} 失敗：{error}"
            )

    try:
        save_public_numbers(
            models_output,
            classify_output,
            features,
            chart_dir,
        )

        success_count += 1

    except Exception as error:
        failure_count += 1

        print(
            f"儲存 public_numbers.json 失敗：{error}"
        )

    print(f"成功：{success_count} 張")
    print(f"失敗：{failure_count} 張")

    if failure_count > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()