# charts.py
# -*- coding: utf-8 -*-
"""
charts.py
------------------------------------------------------------------
用途：
1. 讀取 output_v3 的 models_output.pkl、classify_output.pkl、特徵表_v3.xlsx。
2. 產生資料探索、迴歸結果、分類結果、115/11 預測的圖檔（PNG，150 dpi）。
3. 圖檔輸出到 output_v3/charts/。

注意：
- 不連網、不刪檔。
- 只用 matplotlib、pandas、numpy、scipy。
- 說明文字中的數字由程式即時計算，不寫死。
"""

import os
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats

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
# 1. 字型與輸出資料夾
# ------------------------------------------------------------------

def setup_charts():
    """
    設定中文字型與輸出資料夾。
    """
    available_fonts = [
        font.name
        for font in font_manager.fontManager.ttflist
    ]

    selected_font = None

    for font in [
        "Microsoft JhengHei",
        "Noto Sans CJK TC",
        "PingFang TC",
    ]:
        if font in available_fonts:
            selected_font = font
            break

    if selected_font is None:
        print("警告：找不到中文字型，圖表中文可能無法正常顯示。")
    else:
        matplotlib.rcParams["font.sans-serif"] = [selected_font]

    matplotlib.rcParams["axes.unicode_minus"] = False

    chart_dir = os.path.join(OUT_DIR, "charts")

    if not os.path.exists(chart_dir):
        os.makedirs(chart_dir)

    return chart_dir


# ------------------------------------------------------------------
# 2. 共用函式
# ------------------------------------------------------------------

def _boxplot(ax, data, names):
    """
    相容新舊版本 matplotlib 的 boxplot。
    """
    try:
        return ax.boxplot(
            data,
            tick_labels=names,
        )
    except TypeError:
        return ax.boxplot(
            data,
            labels=names,
        )


# ------------------------------------------------------------------
# 3. 讀取資料
# ------------------------------------------------------------------

def load_data():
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
# 4. 資料探索圖
# ------------------------------------------------------------------

def plot_a1(models_output, classify_output, features, chart_dir):
    """
    A1 各機場月旅客量折線圖（10 小圖）。
    """
    fig, axes = plt.subplots(
        5,
        2,
        figsize=(14, 15),
        sharex=True,
    )

    for ax, city in zip(axes.ravel(), CITIES):
        subset = features[
            features["城市"] == city
        ].sort_values("date")

        ax.plot(
            subset["date"].dt.to_timestamp(),
            subset["旅客量"] / 1e4,
            linewidth=1.2,
        )

        ax.axvspan(
            COVID_START.to_timestamp(),
            COVID_END.to_timestamp(),
            color="grey",
            alpha=0.25,
        )

        ax.set_title(city)
        ax.set_ylabel("萬人次")
        ax.grid(alpha=0.3)

    fig.suptitle("各機場月旅客量折線圖")

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "A1_各機場月旅客量折線圖.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_a2(models_output, classify_output, features, chart_dir):
    """
    A2 直方圖＋常態曲線（原始值與 log 值，疫情期排除）。
    """
    subset = features[
        ~features["date"].map(
            lambda period: COVID_START <= period <= COVID_END
        )
    ]

    raw = subset["旅客量"].values
    log_values = np.log1p(raw)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    for ax, values, title in [
        (axes[0], raw, "原始值"),
        (axes[1], log_values, "log 值"),
    ]:
        ax.hist(
            values,
            bins=40,
            density=True,
            alpha=0.6,
        )

        mean = np.mean(values)
        std = np.std(values)

        x = np.linspace(
            values.min(),
            values.max(),
            200,
        )

        ax.plot(
            x,
            stats.norm.pdf(
                x,
                mean,
                std,
            ),
            linewidth=2,
        )

        ax.set_title(title)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "A2_直方圖與常態曲線.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_a3(models_output, classify_output, features, chart_dir):
    """
    A3 QQ 圖（log 值，疫情期排除）。
    """
    subset = features[
        ~features["date"].map(
            lambda period: COVID_START <= period <= COVID_END
        )
    ]

    log_values = np.log1p(subset["旅客量"].values)

    fig, ax = plt.subplots(
        figsize=(6, 6),
    )

    stats.probplot(
        log_values,
        dist="norm",
        plot=ax,
    )

    ax.set_title("QQ 圖（log 值，疫情期排除）")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "A3_QQ圖.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_a4(models_output, classify_output, features, chart_dir):
    """
    A4 盒鬚圖（左：各機場；右：疫情前 vs 疫情後）。
    """
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    non_covid = features[
        ~features["date"].map(
            lambda period: COVID_START <= period <= COVID_END
        )
    ]

    data = [
        non_covid[
            non_covid["城市"] == city
        ]["旅客量"].values
        for city in CITIES
    ]

    _boxplot(
        axes[0],
        data,
        CITIES,
    )

    axes[0].set_title("各機場")
    axes[0].tick_params(
        axis="x",
        rotation=45,
    )

    before = features[
        features["date"] < COVID_START
    ]["旅客量"].values

    after = features[
        features["date"] > COVID_END
    ]["旅客量"].values

    _boxplot(
        axes[1],
        [before, after],
        ["疫情前", "疫情後"],
    )

    axes[1].set_title("疫情前 vs 疫情後")

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "A4_盒鬚圖.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_a5(models_output, classify_output, features, chart_dir):
    """
    A5 各月份季節指數盒鬚圖（每月旅客量 ÷ 當年平均，疫情期排除）。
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

    data = [
        subset[
            subset["月"] == month
        ]["季節指數"].values
        for month in range(1, 13)
    ]

    fig, ax = plt.subplots(
        figsize=(12, 6),
    )

    _boxplot(
        ax,
        data,
        [
            f"{month}月"
            for month in range(1, 13)
        ],
    )

    ax.set_title("各月份季節指數盒鬚圖")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "A5_季節指數盒鬚圖.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_a6(models_output, classify_output, features, chart_dir):
    """
    A6 季節指數熱圖（機場 × 月份）。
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
        figsize=(12, 6),
    )

    image = ax.imshow(
        pivot.values,
        aspect="auto",
        cmap="coolwarm",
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

    ax.set_yticklabels(CITIES)

    fig.colorbar(image)

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "A6_季節指數熱圖.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_a7(models_output, classify_output, features, chart_dir):
    """
    A7 機場間相關係數熱圖（對數月增率，疫情期排除）。
    """
    pivot = features.pivot_table(
        index="date",
        columns="城市",
        values="旅客量",
    ).reindex(columns=CITIES)

    log_growth = np.log(
        pivot / pivot.shift(1)
    )

    mask = (
        log_growth.index.map(
            lambda period: COVID_START <= period <= COVID_END
        )
        | log_growth.index.map(
            lambda period: COVID_START <= (period - 1) <= COVID_END
        )
    )

    log_growth = log_growth[~mask]

    correlation = log_growth.corr()

    fig, ax = plt.subplots(
        figsize=(10, 8),
    )

    image = ax.imshow(
        correlation.values,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    ax.set_title("機場間相關係數（對數月增率，疫情期排除）")

    ax.set_xticks(
        range(len(CITIES)),
    )

    ax.set_xticklabels(
        CITIES,
        rotation=45,
    )

    ax.set_yticks(
        range(len(CITIES)),
    )

    ax.set_yticklabels(CITIES)

    for i in range(len(CITIES)):
        for j in range(len(CITIES)):
            value = correlation.iloc[
                i,
                j,
            ]

            color = "white" if abs(value) > 0.6 else "black"

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )

    fig.colorbar(image)

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "A7_機場間相關係數熱圖.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_a8(models_output, classify_output, features, chart_dir):
    """
    A8 等級分布（測試期、驗證期 × 機場的 A/B/C/D 筆數）。
    """
    subset = features[
        (
            (features["date"] >= TEST_START)
            & (features["date"] <= TEST_END)
        )
        | (
            (features["date"] >= VALID_START)
            & (features["date"] <= LAST_OBS)
        )
    ].copy()

    subset["期間"] = np.where(
        subset["date"] <= TEST_END,
        "測試期",
        "驗證期",
    )

    pivot = subset.pivot_table(
        index=["城市", "期間"],
        columns="等級",
        values="旅客量",
        aggfunc="count",
    ).fillna(0)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(14, 10),
        sharex=True,
    )

    for ax, period in zip(
        axes,
        ["測試期", "驗證期"],
    ):
        period_data = pivot.xs(
            period,
            level="期間",
        ).reindex(CITIES)

        period_data.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            legend=True,
        )

        ax.set_title(period)
        ax.set_ylabel("筆數")

        ax.legend(
            bbox_to_anchor=(1.01, 1),
            loc="upper left",
        )

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "A8_等級分布.png"),
        dpi=150,
    )
    plt.close(fig)


# ------------------------------------------------------------------
# 5. 迴歸結果圖
# ------------------------------------------------------------------

def plot_b1(models_output, classify_output, features, chart_dir):
    """
    B1 驗證期實際 vs 預測（10 小圖：實際、四模型平均、ETS+SARIMAX平均；固定模型、h=1）。
    """
    df = models_output["all_results"]

    subset = df[
        (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    fig, axes = plt.subplots(
        5,
        2,
        figsize=(14, 15),
        sharex=True,
    )

    for ax, city in zip(axes.ravel(), CITIES):
        city_data = subset[
            subset["城市"] == city
        ].sort_values("月份")

        w = city_data.pivot_table(
            index="月份",
            columns="模型",
            values="預測",
        )

        actual = city_data[
            city_data["模型"] == "四模型平均"
        ].set_index("月份")["實際"]

        x = w.index.to_timestamp()

        ax.plot(
            x,
            actual.reindex(w.index) / 1e4,
            label="實際",
            linewidth=2,
        )

        ax.plot(
            x,
            w["四模型平均"] / 1e4,
            label="四模型平均",
        )

        ax.plot(
            x,
            w["ETS+SARIMAX平均"] / 1e4,
            label="ETS+SARIMAX平均",
        )

        ax.set_title(city)
        ax.set_ylabel("萬人次")
        ax.grid(alpha=0.3)
        ax.legend(
            fontsize=8,
            loc="upper left",
        )

    fig.suptitle("驗證期實際 vs 預測（固定模型、h=1）")

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B1_驗證期實際vs預測.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_b2(models_output, classify_output, features, chart_dir):
    """
    B2 誤差率直方圖、QQ 圖、實際 vs 預測散佈圖（三合一；四模型平均、驗證期、固定模型、h=1）。
    """
    df = models_output["all_results"]

    subset = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    error_rate = (
        (subset["預測"] - subset["實際"])
        / subset["實際"]
        * 100
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    axes[0].hist(
        error_rate,
        bins=30,
        alpha=0.6,
    )

    axes[0].set_title("誤差率直方圖")

    stats.probplot(
        error_rate,
        dist="norm",
        plot=axes[1],
    )

    axes[1].set_title("誤差率 QQ 圖")

    axes[2].scatter(
        subset["實際"],
        subset["預測"],
        alpha=0.6,
    )

    axes[2].set_xlabel("實際")
    axes[2].set_ylabel("預測")
    axes[2].set_title("實際 vs 預測散佈圖")

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B2_誤差率與散佈圖.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_b3(models_output, classify_output, features, chart_dir):
    """
    B3 各機場 × 各模型 MAPE 長條圖（驗證期、固定模型、h=1；Ridge／RF 只用替代版）。
    """
    df = models_output["all_results"]

    subset = df[
        (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    subset = subset[
        (
            (~subset["模型"].isin(["Ridge", "RandomForest"]))
            | (subset["特徵版本"] == "替代版")
        )
    ]

    grouped = subset.groupby(
        ["城市", "模型", "特徵版本"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    grouped = grouped.reset_index()

    grouped["模型名稱"] = np.where(
        grouped["特徵版本"] == "無",
        grouped["模型"],
        grouped["模型"] + "（" + grouped["特徵版本"] + "）",
    )

    pivot = grouped.pivot_table(
        index="城市",
        columns="模型名稱",
        values=0,
    ).reindex(CITIES)

    fig, ax = plt.subplots(
        figsize=(14, 6),
    )

    pivot.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title("各機場 × 各模型 MAPE（驗證期、固定模型、h=1）")
    ax.set_ylabel("MAPE（%）")

    ax.legend(
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
    )

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B3_各機場各模型MAPE.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_b4(models_output, classify_output, features, chart_dir):
    """
    B4 各模型 MAPE 在五個期間的比較（固定模型、h=1；基準模型也一起畫）。
    """
    df = models_output["all_results"]

    fixed = df[
        (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
    ]

    benchmark = df[
        (df["驗證方式"] == "無")
        & (df["h"] == 1)
    ]

    subset = pd.concat(
        [
            fixed,
            benchmark,
        ]
    )

    subset = subset[
        (
            (~subset["模型"].isin(["Ridge", "RandomForest"]))
            | (subset["特徵版本"] == "替代版")
        )
    ]

    periods = {
        "測試期": (
            (subset["月份"] >= TEST_START)
            & (subset["月份"] <= TEST_END)
        ),
        "驗證期全期": (
            (subset["月份"] >= VALID_START)
            & (subset["月份"] <= LAST_OBS)
        ),
        "驗證期(2023/04起)": (
            (subset["月份"] >= VALID_START_ALT)
            & (subset["月份"] <= LAST_OBS)
        ),
        "驗證前段": (
            (subset["月份"] >= VALID_A_START)
            & (subset["月份"] <= VALID_A_END)
        ),
        "驗證後段": (
            (subset["月份"] >= VALID_B_START)
            & (subset["月份"] <= VALID_B_END)
        ),
    }

    results = []

    for period_name, mask in periods.items():
        period_data = subset[mask]

        grouped = period_data.groupby(
            ["模型", "特徵版本"]
        ).apply(
            lambda group: mape(
                group["實際"],
                group["預測"],
            )
        )

        grouped = grouped.reset_index()

        grouped["期間"] = period_name

        grouped["模型名稱"] = np.where(
            grouped["特徵版本"] == "無",
            grouped["模型"],
            grouped["模型"] + "（" + grouped["特徵版本"] + "）",
        )

        results.append(
            grouped.rename(
                columns={0: "MAPE"}
            )
        )

    results = pd.concat(results)

    pivot = results.pivot_table(
        index="期間",
        columns="模型名稱",
        values="MAPE",
    )

    pivot = pivot.reindex(
        [
            "測試期",
            "驗證期全期",
            "驗證期(2023/04起)",
            "驗證前段",
            "驗證後段",
        ]
    )

    y_limit = pivot.drop(
        columns=["去年同月"]
    ).max().max() * 1.3

    fig, ax = plt.subplots(
        figsize=(16, 6),
    )

    pivot.plot(
        kind="bar",
        ax=ax,
    )

    for patch in ax.patches:
        value = patch.get_height()

        if value > y_limit:
            x = patch.get_x() + patch.get_width() / 2
            y = y_limit * 0.97

            ax.text(
                x,
                y,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylim(
        0,
        y_limit,
    )

    ax.set_title("各模型 MAPE 在五個期間的比較")
    ax.set_ylabel("MAPE（%）")

    ax.legend(
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
    )

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B4_各模型MAPE五期間比較.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_b5(models_output, classify_output, features, chart_dir):
    """
    B5 固定模型 vs 擴張視窗每月重訓的驗證期 MAPE 比較（h=1）。
    """
    df = models_output["all_results"]

    subset = df[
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

    grouped = subset.groupby(
        ["模型", "特徵版本", "驗證方式"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    grouped = grouped.reset_index()

    grouped["模型名稱"] = np.where(
        grouped["特徵版本"] == "無",
        grouped["模型"],
        grouped["模型"] + "（" + grouped["特徵版本"] + "）",
    )

    pivot = grouped.pivot_table(
        index="模型名稱",
        columns="驗證方式",
        values=0,
    )

    fig, ax = plt.subplots(
        figsize=(14, 6),
    )

    pivot.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title("固定模型 vs 擴張視窗每月重訓的驗證期 MAPE 比較")
    ax.set_ylabel("MAPE（%）")

    ax.legend(
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
    )

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B5_固定vs擴張視窗MAPE.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_b6(models_output, classify_output, features, chart_dir):
    """
    B6 疫情替代版 vs 原始版（Ridge、RandomForest；驗證期、固定模型、h=1）。
    """
    df = models_output["all_results"]

    subset = df[
        (df["模型"].isin(["Ridge", "RandomForest"]))
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    grouped = subset.groupby(
        ["模型", "特徵版本"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    grouped = grouped.reset_index()

    grouped["模型名稱"] = (
        grouped["模型"]
        + "（"
        + grouped["特徵版本"]
        + "）"
    )

    pivot = grouped.pivot_table(
        index="模型名稱",
        values=0,
    )

    fig, ax = plt.subplots(
        figsize=(10, 6),
    )

    pivot.plot(
        kind="bar",
        ax=ax,
        legend=False,
    )

    ax.set_title("疫情替代版 vs 原始版（Ridge、RandomForest）")
    ax.set_ylabel("MAPE（%）")

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B6_疫情替代版vs原始版.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_b7(models_output, classify_output, features, chart_dir):
    """
    B7 多步預測：h=1、3、6 的驗證期 MAPE 折線圖（固定模型；Ridge／RF 用替代版）。
    """
    df = models_output["all_results"]

    subset = df[
        (df["驗證方式"] == "固定模型")
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    subset = subset[
        (
            (~subset["模型"].isin(["Ridge", "RandomForest"]))
            | (subset["特徵版本"] == "替代版")
        )
    ]

    grouped = subset.groupby(
        ["模型", "特徵版本", "h"]
    ).apply(
        lambda group: mape(
            group["實際"],
            group["預測"],
        )
    )

    grouped = grouped.reset_index()

    grouped["模型名稱"] = np.where(
        grouped["特徵版本"] == "無",
        grouped["模型"],
        grouped["模型"] + "（" + grouped["特徵版本"] + "）",
    )

    pivot = grouped.pivot_table(
        index="模型名稱",
        columns="h",
        values=0,
    ).T

    fig, ax = plt.subplots(
        figsize=(12, 6),
    )

    pivot.plot(
        kind="line",
        marker="o",
        ax=ax,
    )

    ax.set_title("多步預測：h=1～12 的驗證期 MAPE")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("h")
    ax.set_ylabel("MAPE（%）")

    ax.legend(
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
    )

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B7_多步預測MAPE.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_b8(models_output, classify_output, features, chart_dir):
    """
    B8 誤差率熱圖（機場 × 月份；四模型平均、驗證期、固定模型、h=1；
    誤差率 =（預測−實際）÷實際×100，紅＝高估、藍＝低估，色階以 0 為中心對稱）。
    """
    df = models_output["all_results"]

    subset = df[
        (df["模型"] == "四模型平均")
        & (df["驗證方式"] == "固定模型")
        & (df["h"] == 1)
        & (df["月份"] >= VALID_START)
        & (df["月份"] <= LAST_OBS)
    ]

    subset = subset.copy()

    subset["誤差率"] = (
        (subset["預測"] - subset["實際"])
        / subset["實際"]
        * 100
    )

    pivot = subset.pivot_table(
        index="城市",
        columns="月份",
        values="誤差率",
    ).reindex(CITIES)

    max_abs = np.nanmax(
        np.abs(pivot.values)
    )

    fig, ax = plt.subplots(
        figsize=(16, 6),
    )

    image = ax.imshow(
        pivot.values,
        cmap="RdBu_r",
        vmin=-max_abs,
        vmax=max_abs,
    )

    ax.set_title("誤差率熱圖（四模型平均、驗證期、固定模型、h=1）")

    ax.set_yticks(
        range(len(CITIES)),
    )

    ax.set_yticklabels(CITIES)

    ax.set_xticks(
        range(len(pivot.columns)),
    )

    ax.set_xticklabels(
        [
            str(period)
            for period in pivot.columns
        ],
        rotation=45,
    )

    fig.colorbar(image)

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B8_誤差率熱圖.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_b9(models_output, classify_output, features, chart_dir):
    """
    B9 Ridge 標準化係數（依絕對值排序的水平長條圖）。
    """
    ridge_coef = models_output["ridge_coef"]

    ridge_coef = ridge_coef.sort_values(
        "標準化係數",
        key=abs,
        ascending=False,
    )

    fig, ax = plt.subplots(
        figsize=(10, 12),
    )

    ax.barh(
        ridge_coef["特徵"],
        ridge_coef["標準化係數"],
    )

    ax.set_title("Ridge 標準化係數")
    ax.set_xlabel("標準化係數")

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B9_Ridge標準化係數.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_b10(models_output, classify_output, features, chart_dir):
    """
    B10 RF 特徵重要度（前 15 名）。
    """
    rf_importance = models_output["rf_importance"]

    rf_importance = rf_importance.sort_values(
        "重要度",
        ascending=False,
    ).head(15)

    fig, ax = plt.subplots(
        figsize=(10, 8),
    )

    ax.barh(
        rf_importance["特徵"],
        rf_importance["重要度"],
    )

    ax.set_title("RF 特徵重要度（前 15 名）")
    ax.set_xlabel("重要度")

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "B10_RF特徵重要度.png"),
        dpi=150,
    )
    plt.close(fig)


# ------------------------------------------------------------------
# 6. 分類結果圖
# ------------------------------------------------------------------

def plot_c1(models_output, classify_output, features, chart_dir):
    """
    C1 迴歸再分級的混淆矩陣。
    """
    confusion_matrices = classify_output["confusion_matrices"]

    key = (
        "任務一一致",
        "無",
        "迴歸再分級",
        "驗證期",
    )

    confusion = confusion_matrices[key]

    fig, ax = plt.subplots(
        figsize=(6, 6),
    )

    image = ax.imshow(
        confusion.values,
        cmap="Blues",
    )

    ax.set_title("迴歸再分級的混淆矩陣（驗證期）")

    ax.set_xticks(
        range(4),
    )

    ax.set_xticklabels(
        confusion.columns,
    )

    ax.set_yticks(
        range(4),
    )

    ax.set_yticklabels(
        confusion.index,
    )

    for i in range(4):
        for j in range(4):
            value = confusion.iloc[
                i,
                j,
            ]

            color = "white" if value > confusion.values.max() / 2 else "black"

            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color=color,
            )

    fig.colorbar(image)

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "C1_迴歸再分級混淆矩陣.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_c2(models_output, classify_output, features, chart_dir):
    """
    C2 各方法的準確率、Macro F1、加權 Kappa、MCC 比較。
    """
    results = classify_output["results"]

    subset = results[
        (results["切分"] == "任務一一致")
        & (results["集合"] == "驗證期")
    ]

    metrics = [
        "準確率",
        "Macro F1",
        "加權 Kappa",
        "MCC",
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
    )

    for ax, metric in zip(
        axes.ravel(),
        metrics,
    ):
        pivot = subset.pivot_table(
            index="模型",
            columns="特徵版本",
            values=metric,
        )

        pivot.plot(
            kind="bar",
            ax=ax,
        )

        ax.set_title(metric)
        ax.set_ylabel(metric)

        ax.legend(
            bbox_to_anchor=(1.01, 1),
            loc="upper left",
        )

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "C2_各方法分類指標比較.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_c3(models_output, classify_output, features, chart_dir):
    """
    C3 往高一級錯誤比例比較（畫 50% 參考線，代表沒有偏向）。
    """
    results = classify_output["results"]

    subset = results[
        (results["切分"] == "任務一一致")
        & (results["集合"] == "驗證期")
    ]

    pivot = subset.pivot_table(
        index="模型",
        columns="特徵版本",
        values="往高一級錯誤比例",
    )

    fig, ax = plt.subplots(
        figsize=(14, 6),
    )

    pivot.plot(
        kind="bar",
        ax=ax,
    )

    ax.axhline(
        50,
        color="red",
        linestyle="--",
        label="50% 參考線",
    )

    ax.set_title("往高一級錯誤比例比較（驗證期）")
    ax.set_ylabel("往高一級錯誤比例（%）")

    ax.legend(
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
    )

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "C3_往高一級錯誤比例比較.png"),
        dpi=150,
    )
    plt.close(fig)


# ------------------------------------------------------------------
# 7. 115/11 預測圖
# ------------------------------------------------------------------

def plot_d1(models_output, classify_output, features, chart_dir):
    """
    D1 各機場 115/11 預測：四模型平均（點）＋ETS／SARIMAX／Ridge／RF 的最小～最大範圍
    （誤差棒），畫出 5 萬、10 萬、20 萬門檻虛線，邊界案例用不同顏色標示。
    """
    forecast = models_output["forecast"]

    fig, ax = plt.subplots(
        figsize=(14, 6),
    )

    for i, row in forecast.iterrows():
        models = [
            row["ETS"],
            row["SARIMAX"],
            row["Ridge"],
            row["RandomForest"],
        ]

        low = min(models)
        high = max(models)

        average = row["四模型平均"]

        color = (
            "red"
            if row["是否邊界案例"] == "是"
            else "blue"
        )

        ax.errorbar(
            i,
            average / 1e4,
            yerr=[
                [
                    (average - low) / 1e4
                ],
                [
                    (high - average) / 1e4
                ],
            ],
            fmt="o",
            color=color,
            capsize=5,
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

    ax.set_xticks(
        range(len(forecast)),
    )

    ax.set_xticklabels(
        forecast["城市"],
        rotation=45,
    )

    ax.set_title("各機場 115/11 預測（四模型平均＋模型範圍）")
    ax.set_ylabel("萬人次")

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "D1_115年11月預測.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_d2(models_output, classify_output, features, chart_dir):
    """
    D2 RF 分類機率堆疊長條圖（A/B/C/D，特徵版本 = 版本A 替代版），
    並在每根長條旁標註迴歸再分級的等級。
    """
    forecast = classify_output["forecast"]

    subset = forecast[
        forecast["特徵版本"] == "版本A 替代版"
    ].copy()

    subset["城市"] = pd.Categorical(
        subset["城市"],
        categories=CITIES,
        ordered=True,
    )

    subset = subset.sort_values("城市")

    probabilities = [
        "機率A",
        "機率B",
        "機率C",
        "機率D",
    ]

    fig, ax = plt.subplots(
        figsize=(14, 6),
    )

    bottom = np.zeros(
        len(subset)
    )

    for probability in probabilities:
        values = subset[probability].values

        ax.bar(
            range(len(subset)),
            values,
            bottom=bottom,
            label=probability,
        )

        bottom += values

    for i, row in enumerate(subset.itertuples()):
        ax.text(
            i,
            1.01,
            f"迴歸：{row.迴歸再分級等級}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(
        range(len(subset)),
    )

    ax.set_xticklabels(
        subset["城市"],
        rotation=45,
    )

    ax.set_ylim(
        0,
        1.12,
    )

    ax.set_ylabel("機率")

    fig.suptitle("RF 分類機率堆疊長條圖（版本A 替代版）")

    ax.legend(
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
    )

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "D2_RF分類機率堆疊長條圖.png"),
        dpi=150,
    )
    plt.close(fig)


def plot_d3(models_output, classify_output, features, chart_dir):
    """
    D3 未來 12 個月預測。
    """
    forecast_12m = models_output["forecast_12m"]

    fig, axes = plt.subplots(
        5,
        2,
        figsize=(14, 15),
        sharex=True,
    )

    for ax, city in zip(axes.ravel(), CITIES):
        actual = features[
            (features["城市"] == city)
            & (features["date"] >= pd.Period("2024-01", freq="M"))
            & (features["date"] <= LAST_OBS)
        ].sort_values("date")

        forecast = forecast_12m[
            forecast_12m["城市"] == city
        ].sort_values("月份")

        ax.plot(
            actual["date"].dt.to_timestamp(),
            actual["旅客量"] / 1e4,
            label="實際",
            linewidth=2,
        )

        ax.plot(
            forecast["月份"].dt.to_timestamp(),
            forecast["四模型平均"] / 1e4,
            label="四模型平均",
            linestyle="--",
        )

        lower = forecast[
            [
                "ETS",
                "SARIMAX",
                "Ridge",
                "RandomForest",
            ]
        ].min(axis=1)

        upper = forecast[
            [
                "ETS",
                "SARIMAX",
                "Ridge",
                "RandomForest",
            ]
        ].max(axis=1)

        ax.fill_between(
            forecast["月份"].dt.to_timestamp(),
            lower / 1e4,
            upper / 1e4,
            alpha=0.2,
        )

        for threshold in [
            5,
            10,
            20,
        ]:
            if (
                threshold >= ax.get_ylim()[0]
                and threshold <= ax.get_ylim()[1]
            ):
                ax.axhline(
                    threshold,
                    color="grey",
                    linestyle="--",
                )

        boundary = forecast[
            forecast["是否邊界案例"] == "是"
        ]

        ax.scatter(
            boundary["月份"].dt.to_timestamp(),
            boundary["四模型平均"] / 1e4,
            color="red",
            zorder=5,
        )

        ax.set_title(city)
        ax.set_ylabel("萬人次")
        ax.grid(alpha=0.3)

    fig.suptitle("未來 12 個月預測")

    fig.tight_layout()
    fig.savefig(
        os.path.join(chart_dir, "D3_未來12個月預測.png"),
        dpi=150,
    )
    plt.close(fig)


# ------------------------------------------------------------------
# 8. main()
# ------------------------------------------------------------------

def main():
    """
    依序產生所有圖。
    """
    chart_dir = setup_charts()

    models_output, classify_output, features = load_data()

    plot_functions = [
        plot_a1,
        plot_a2,
        plot_a3,
        plot_a4,
        plot_a5,
        plot_a6,
        plot_a7,
        plot_a8,
        plot_b1,
        plot_b2,
        plot_b3,
        plot_b4,
        plot_b5,
        plot_b6,
        plot_b7,
        plot_b8,
        plot_b9,
        plot_b10,
        plot_c1,
        plot_c2,
        plot_c3,
        plot_d1,
        plot_d2,
        plot_d3,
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

    print(f"成功：{success_count} 張")
    print(f"失敗：{failure_count} 張")


if __name__ == "__main__":
    main()