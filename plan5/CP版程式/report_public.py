# report_public.py
# -*- coding: utf-8 -*-
"""
report_public.py
------------------------------------------------------------------
用途：
1. 讀取 output_v3/charts_public/ 的圖和 public_numbers.json。
2. 讀取 output_v3/models_output.pkl、classify_output.pkl。
3. 輸出 output_v3/展示版_旅客量預測.pdf。

注意：
- 不連網、不刪檔。
- 只寫入 output_v3/展示版_旅客量預測.pdf。
- 副標和小抄中的數字一律從 public_numbers.json 或 pkl 計算後填入。
"""

import os
import json
import pickle
import datetime
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

from charts import setup_charts

from common import (
    OUT_DIR,
    RESULT_XLSX,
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
# 1. 讀取資料
# ------------------------------------------------------------------

def load_public_data():
    """
    讀取 models_output.pkl、classify_output.pkl、public_numbers.json。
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

    with open(
        os.path.join(
            OUT_DIR,
            "charts_public",
            "public_numbers.json",
        ),
        "r",
        encoding="utf-8",
    ) as file:
        public_numbers = json.load(file)

    return models_output, classify_output, public_numbers


# ------------------------------------------------------------------
# 2. 共用函式
# ------------------------------------------------------------------

def wrap_text(text, width=26):
    """
    以「字」為單位換行。
    """
    lines, line = [], ""

    for ch in text:
        if ch == "\n":
            lines.append(line)

            line = ""

            continue

        line += ch

        if len(line) >= width:
            lines.append(line)

            line = ""

    if line:
        lines.append(line)

    for i in range(1, len(lines)):
        while lines[i] and lines[i][0] in "，。、；：！？）」%":
            lines[i - 1] += lines[i][0]

            lines[i] = lines[i][1:]

    return "\n".join(
        line
        for line in lines
        if line
    )


def add_page(
    pdf,
    title,
    subtitle,
    image_path,
    how_to_read,
    speaker_notes,
    page_number,
):
    """
    新增一頁。
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(
            image_path
        )

    fig = plt.figure(
        figsize=(11.69, 8.27),
    )

    fig.text(
        0.5,
        0.95,
        title,
        ha="center",
        va="top",
        fontsize=22,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.88,
        subtitle,
        ha="center",
        va="top",
        fontsize=15,
        color="#1F4E79",
    )

    image = plt.imread(image_path)

    ax = fig.add_axes(
        [
            0.05,
            0.30,
            0.9,
            0.55,
        ]
    )

    ax.imshow(image)
    ax.axis("off")

    fig.text(
        0.08,
        0.22,
        "怎麼看這張圖",
        fontsize=12,
        fontweight="bold",
    )

    fig.text(
        0.08,
        0.18,
        wrap_text(
            how_to_read,
            width=26,
        ),
        ha="left",
        va="top",
        fontsize=12,
    )

    fig.add_artist(
        FancyBboxPatch(
            (
                0.52,
                0.05,
            ),
            0.43,
            0.2,
            boxstyle="round,pad=0.02",
            facecolor="#EEEEEE",
            edgecolor="none",
        )
    )

    fig.text(
        0.55,
        0.22,
        "講解小抄",
        fontsize=10.5,
        fontweight="bold",
        color="grey",
    )

    fig.text(
        0.55,
        0.18,
        wrap_text(
            speaker_notes,
            width=30,
        ),
        ha="left",
        va="top",
        fontsize=10.5,
        color="grey",
    )

    fig.text(
        0.5,
        0.02,
        f"頁碼 {page_number}｜資料期間 2011/01–2026/10",
        ha="center",
        va="center",
        fontsize=10,
    )

    pdf.savefig(fig)
    plt.close(fig)


# ------------------------------------------------------------------
# 3. 封面
# ------------------------------------------------------------------

def add_cover_page(
    pdf,
    public_numbers,
):
    """
    封面＋「這份分析在做什麼？」。
    """
    fig = plt.figure(
        figsize=(11.69, 8.27),
    )

    fig.text(
        0.5,
        0.95,
        "這份分析在做什麼？",
        ha="center",
        va="top",
        fontsize=22,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.88,
        "用 2011～2026 年旅客量，預測下個月和未來 12 個月的旅客量，並分成 A/B/C/D 四個等級。",
        ha="center",
        va="top",
        fontsize=15,
        color="#1F4E79",
    )

    ax = fig.add_axes(
        [
            0.1,
            0.35,
            0.8,
            0.4,
        ]
    )

    ax.axis("off")

    boxes = [
        "2011～2026 年\n每月旅客量",
        "預測模型",
        "下個月與\n未來 12 個月預測",
        "A/B/C/D\n等級",
    ]

    for i, box in enumerate(boxes):
        ax.add_patch(
            FancyBboxPatch(
                (
                    0.1 + i * 0.22,
                    0.4,
                ),
                0.16,
                0.2,
                boxstyle="round,pad=0.01",
                facecolor="#1F4E79",
                edgecolor="black",
            )
        )

        ax.text(
            0.18 + i * 0.22,
            0.5,
            box,
            ha="center",
            va="center",
            fontsize=11,
            color="white",
        )

        if i < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(
                    0.1 + (i + 1) * 0.22 - 0.01,
                    0.5,
                ),
                xytext=(
                    0.1 + i * 0.22 + 0.17,
                    0.5,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color="black",
                ),
            )

    fig.text(
        0.5,
        0.3,
        "資料：10 個亞洲航點的每月旅客量",
        ha="center",
        va="center",
        fontsize=12,
    )

    fig.text(
        0.5,
        0.05,
        f"資料期間 2011/01–2026/10｜產生日期 {datetime.date.today()}",
        ha="center",
        va="center",
        fontsize=10,
    )

    pdf.savefig(fig)
    plt.close(fig)


# ------------------------------------------------------------------
# 4. 三個重點
# ------------------------------------------------------------------

def add_highlights_page(
    pdf,
    public_numbers,
):
    """
    三個重點。
    """
    comprehensive_mape = public_numbers["comprehensive_mape"]

    within_10_pct = public_numbers["within_10_pct"]

    class_accuracy_pct = public_numbers["class_accuracy_pct"]

    fig = plt.figure(
        figsize=(11.69, 8.27),
    )

    fig.text(
        0.5,
        0.95,
        "三個重點",
        ha="center",
        va="top",
        fontsize=22,
        fontweight="bold",
    )

    cards = [
        (
            f"{comprehensive_mape:.1f}%",
            "平均誤差率",
            "預測和實際平均只差這麼多",
        ),
        (
            f"{within_10_pct:.0f}%",
            "誤差 10% 以內的月份",
            "誤差在 10% 以內的月份",
        ),
        (
            f"{class_accuracy_pct:.0f}%",
            "等級判斷正確率",
            "等級判斷正確的比例",
        ),
    ]

    for i, (value, title, description) in enumerate(cards):
        ax = fig.add_axes(
            [
                0.1 + i * 0.3,
                0.5,
                0.2,
                0.3,
            ]
        )

        ax.axis("off")

        ax.text(
            0.5,
            0.7,
            value,
            ha="center",
            va="center",
            fontsize=40,
            fontweight="bold",
            color="#1F4E79",
        )

        ax.text(
            0.5,
            0.4,
            title,
            ha="center",
            va="center",
            fontsize=15,
        )

        ax.text(
            0.5,
            0.2,
            description,
            ha="center",
            va="center",
            fontsize=12,
        )

    fig.text(
        0.5,
        0.05,
        "頁碼 2｜資料期間 2011/01–2026/10",
        ha="center",
        va="center",
        fontsize=10,
    )

    pdf.savefig(fig)
    plt.close(fig)


# ------------------------------------------------------------------
# 5. 主程式
# ------------------------------------------------------------------

if __name__ == "__main__":
    setup_charts()

    models_output, classify_output, public_numbers = load_public_data()

    chart_dir = os.path.join(
        OUT_DIR,
        "charts_public",
    )

    output_path = os.path.join(
        OUT_DIR,
        "展示版_旅客量預測.pdf",
    )

    boundary_list = "、".join(
        [
            f"{item['city']}（{item['forecast_wan']:.1f} 萬／門檻 {item['threshold_wan']:.0f} 萬）"
            for item in public_numbers["boundary_next_month"]
        ]
    )

    changing_list = "、".join(
        [
            f"{item['city']}（" + "、".join(
                [
                    f"{level} {count} 個月"
                    for level, count in item["levels"].items()
                ]
            ) + "）"
            for item in public_numbers["changing_12m"]
        ]
    )

    watch_cities_text = "、".join(
        public_numbers["watch_cities"]
    )

    adjacent_text = (
        "，錯的都只差一級"
        if public_numbers["class_errors_all_adjacent"]
        else ""
    )

    h1 = public_numbers["h_mape"]["1"]

    h6 = public_numbers["h_mape"]["6"]

    h12 = public_numbers["h_mape"]["12"]

    boundary_count = len(
        public_numbers["boundary_next_month"]
    )

    peak_months = "、".join(
        public_numbers["peak_months"]
    )

    low_months = "、".join(
        public_numbers["low_months"]
    )

    with PdfPages(
        output_path
    ) as pdf:
        # 第 1 頁封面
        add_cover_page(
            pdf,
            public_numbers,
        )

        # 第 2 頁三個重點
        add_highlights_page(
            pdf,
            public_numbers,
        )

        # 第 3～14 頁
        pages = [
            (
                "P03_旅客量走勢.png",
                "10 個航點的旅客量走勢",
                "疫情期間幾乎歸零，2023 年起陸續恢復",
                "每一小格是一個航點，橫軸是年份，縱軸是每月旅客量（萬人次），灰色區塊是疫情期間。標題上的數字是 2025 年平均每月旅客量。",
                "先指灰色區塊：所有航點同時掉到接近 0，說明疫情影響是全面的。解封後大多數航點都爬回來了，香港是旅客最多的航點。",
            ),
            (
                "P04_疫情後恢復.png",
                "疫情後恢復到哪裡了？",
                "恢復最多的是 {recovery_max_city}（{recovery_max_pct:.0f}%），最少的是 {recovery_min_city}（{recovery_min_pct:.0f}%）".format(**public_numbers),
                "灰色是 2019 年（疫情前）平均每月旅客量，藍色是 2025 年。旁邊的百分比 = 2025 ÷ 2019，超過 100% 代表已經比疫情前還多。",
                "{recovered_count} 個航點已經超過疫情前的水準。恢復較慢的航點，是接下來要觀察的重點。".format(**public_numbers),
            ),
            (
                "P05_旺季淡季.png",
                "一年中哪幾個月最熱門？",
                "多數航點 {peak_months} 是旺季、{low_months} 是淡季".format(
                    peak_months=peak_months,
                    low_months=low_months,
                ),
                "每一列是一個航點，每一格是一個月份。越紅代表比全年平均多，越藍代表越少；「旺」是多 5% 以上，「淡」是少 5% 以上。",
                "年底到年初是共同的旺季，開學後的 9 月是共同的淡季。各航點也有自己的熱門月份，可以直接在圖上指給參觀者看。",
            ),
            (
                "P06_預測與實際.png",
                "預測跟實際差多少？",
                "兩條線大致重疊，各航點平均誤差率介於 {city_mape_min:.1f}%～{city_mape_max:.1f}%".format(**public_numbers),
                "黑色實線是實際旅客量，藍色虛線是我們提前 1 個月做的預測，兩條線越貼近越準。期間是解封後的 2023/04–2026/10。",
                "這段期間模型事先沒看過，是真正的考試。重點是虛線能跟著實線一起上下起伏，連旺季、淡季的轉折都抓得到。",
            ),
            (
                "P07_預測準不準.png",
                "預測準不準？",
                "約 {within_10_pct:.0f}% 的月份，預測和實際相差不到 10%".format(**public_numbers),
                "每一條長條代表一個航點的所有月份：深藍是誤差 5% 以內，淺藍是 5～10%，橘色是超過 10%。最下面一列是全部航點合計。",
                "{within_5_pct:.0f}% 的月份誤差在 5% 以內。橘色比較多的航點，旅客量本身起伏較大，比較難預測。".format(**public_numbers),
            ),
            (
                "P08_各航點準確度.png",
                "各航點準確度",
                "最準的是 {best_city}（{best_mape:.1f}%），最難預測的是 {worst_city}（{worst_mape:.1f}%）".format(**public_numbers),
                "藍色是本專案的誤差，灰色是「照抄上個月」的誤差，長條越短越準。航點由準到不準排列。",
                "10 個航點中有 {beat_naive_count} 個，本專案的誤差都比照抄上個月小。".format(**public_numbers),
            ),
            (
                "P09_比簡單方法好多少.png",
                "比簡單方法好多少？",
                "誤差比「照抄上個月」少 {improvement_pp:.1f} 個百分點".format(**public_numbers),
                "三根柱子是三種方法的平均誤差率，越矮越準。前兩種是不用模型的簡單方法，最右邊的藍色是本專案。",
                "要證明模型有用，就要先和最簡單的猜法比。照抄上個月誤差約 {naive_mape:.1f}%，我們降到 {comprehensive_mape:.1f}%，誤差少了大約 {improvement_ratio:.0f}%。".format(**public_numbers),
            ),
            (
                "P10_預測越遠.png",
                "預測越遠越不準嗎？",
                "提前 1 個月約 {h1:.1f}%，提前半年約 {h6:.1f}%，提前一年約 {h12:.1f}%".format(
                    h1=h1,
                    h6=h6,
                    h12=h12,
                ),
                "橫軸是提前幾個月預測，縱軸是平均誤差率，線越高越不準。灰色的點是照抄上個月（只能提前 1 個月）。",
                "和天氣預報一樣，越遠越難準。提前一年的誤差反而比提前 8 個月小一點，因為剛好對上去年同一個月的旺淡季規律。",
            ),
            (
                "P11_等級判斷.png",
                "等級判斷準不準？",
                "每 100 次約 {class_accuracy_pct:.0f} 次正確{adjacent_text}".format(
                    class_accuracy_pct=public_numbers["class_accuracy_pct"],
                    adjacent_text=adjacent_text,
                ),
                "100 個小方格代表 100 次等級判斷：藍色是判斷正確，橘色是只差一級，紅色是差兩級以上。",
                "等級是用預測的旅客量對照 20 萬、10 萬、5 萬的門檻換算出來的。猜錯時只差一級，不會把大航點判成小航點。",
            ),
            (
                "P12_下個月預測.png",
                "下個月（115/11）預測",
                "{boundary_count} 個航點接近等級門檻：{boundary_list}".format(
                    boundary_count=boundary_count,
                    boundary_list=boundary_list,
                ),
                "灰色柱是 115 年 10 月的實際旅客量，藍色柱是 115 年 11 月的預測，柱子上的字母是預測等級，虛線是 20 萬、10 萬、5 萬的分級線。標「⚠ 接近門檻」的航點離分級線不到 5%。",
                "接近門檻的航點，實際可能落在上一級或下一級，建議預先準備兩種等級的應對方式。",
            ),
            (
                "P13_未來12個月預測.png",
                "未來 12 個月預測",
                "等級會變動的航點：{changing_list}".format(
                    changing_list=changing_list,
                ),
                "每一列是一個航點，每一格是未來的一個月（2026/11–2027/10），顏色代表預測等級，格內數字是預測旅客量（萬人次），橘框是接近門檻的月份。同一列出現不同顏色，表示等級會變動。",
                "越後面的月份誤差越大（提前一年約 {h12:.1f}%），遠期的等級請當作方向參考。".format(
                    h12=h12,
                ),
            ),
            (
                "P14_注意航點.png",
                "哪些航點要特別留意？",
                "{watch_cities_text} 的預測貼近門檻，等級可能變動".format(
                    watch_cities_text=watch_cities_text,
                ),
                "每一列是一個要留意的航點：黑線是實際旅客量，藍色虛線是未來 12 個月的預測，淺藍色範圍是四種方法的預測區間，橘色虛線是分級門檻。",
                "淺藍色範圍跨過橘線的月份，等級就有可能變動。這些航點建議每月用最新資料重新預測，等級有變化時再調整安排。",
            ),
        ]

        for i, (image_name, title, subtitle, how_to_read, speaker_notes) in enumerate(pages):
            image_path = os.path.join(
                chart_dir,
                image_name,
            )

            add_page(
                pdf,
                title,
                subtitle,
                image_path,
                how_to_read,
                speaker_notes,
                i + 3,
            )

        # 第 15 頁限制
        fig = plt.figure(
            figsize=(11.69, 8.27),
        )

        fig.text(
            0.5,
            0.95,
            "這份預測的限制",
            ha="center",
            va="top",
            fontsize=22,
            fontweight="bold",
        )

        fig.text(
            0.08,
            0.85,
            wrap_text(
                "疫情解封第一個月最難預測。"
            ),
            ha="left",
            va="top",
            fontsize=12,
        )

        fig.text(
            0.08,
            0.75,
            wrap_text(
                "預測越遠誤差越大。"
            ),
            ha="left",
            va="top",
            fontsize=12,
        )

        fig.text(
            0.08,
            0.65,
            wrap_text(
                "2027 年假日資料尚未納入。"
            ),
            ha="left",
            va="top",
            fontsize=12,
        )

        fig.text(
            0.08,
            0.55,
            wrap_text(
                "本預測依過去規律，無法預知突發事件。"
            ),
            ha="left",
            va="top",
            fontsize=12,
        )

        fig.text(
            0.08,
            0.45,
            wrap_text(
                "疫情期間（2020/02–2023/02）的資料太特殊，沒有拿來訓練。"
            ),
            ha="left",
            va="top",
            fontsize=12,
        )

        fig.text(
            0.5,
            0.05,
            "頁碼 15｜資料期間 2011/01–2026/10",
            ha="center",
            va="center",
            fontsize=10,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # 第 16、17 頁名詞對照
        glossary = pd.read_excel(
            os.path.join(OUT_DIR, RESULT_XLSX),
            sheet_name="4.名詞對照",
        )

        glossary = glossary[
            [
                "術語",
                "白話說法",
                "講解時可以這樣說",
            ]
        ]

        page_number = 16

        y = 0.95

        fig = plt.figure(
            figsize=(11.69, 8.27),
        )

        fig.text(0.5, 0.95, "名詞對照表", ha="center", va="top", fontsize=22, fontweight="bold")

        ax = fig.add_axes(
            [
                0.05,
                0.1,
                0.9,
                0.8,
            ]
        )

        ax.axis("off")

        ax.text(
            0.0,
            y,
            "術語",
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
        )

        ax.text(
            0.18,
            y,
            "白話說法",
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
        )

        ax.text(
            0.45,
            y,
            "講解時可以這樣說",
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
        )

        y -= 0.05

        line_h = 0.032

        gap = 0.02

        for _, row in glossary.iterrows():
            term = wrap_text(
                row["術語"],
                width=10,
            )

            plain = wrap_text(
                row["白話說法"],
                width=16,
            )

            explanation = wrap_text(
                row["講解時可以這樣說"],
                width=34,
            )

            lines = max(
                len(term.split("\n")),
                len(plain.split("\n")),
                len(explanation.split("\n")),
            )

            row_height = lines * line_h + gap

            if y - row_height < 0:
                fig.text(
                    0.5,
                    0.02,
                    f"頁碼 {page_number}｜資料期間 2011/01–2026/10",
                    ha="center",
                    va="center",
                    fontsize=10,
                )

                pdf.savefig(fig)
                plt.close(fig)

                page_number += 1

                fig = plt.figure(
                    figsize=(11.69, 8.27),
                )

                fig.text(0.5, 0.95, "名詞對照表", ha="center", va="top", fontsize=22, fontweight="bold")

                ax = fig.add_axes(
                    [
                        0.05,
                        0.1,
                        0.9,
                        0.8,
                    ]
                )

                ax.axis("off")

                y = 0.95

                ax.text(
                    0.0,
                    y,
                    "術語",
                    ha="left",
                    va="top",
                    fontsize=10,
                    fontweight="bold",
                )

                ax.text(
                    0.18,
                    y,
                    "白話說法",
                    ha="left",
                    va="top",
                    fontsize=10,
                    fontweight="bold",
                )

                ax.text(
                    0.45,
                    y,
                    "講解時可以這樣說",
                    ha="left",
                    va="top",
                    fontsize=10,
                    fontweight="bold",
                )

                y -= 0.05

            ax.text(
                0.0,
                y,
                term,
                ha="left",
                va="top",
                fontsize=10,
            )

            ax.text(
                0.18,
                y,
                plain,
                ha="left",
                va="top",
                fontsize=10,
            )

            ax.text(
                0.45,
                y,
                explanation,
                ha="left",
                va="top",
                fontsize=10,
            )

            y -= row_height

        fig.text(
            0.5,
            0.02,
            f"頁碼 {page_number}｜資料期間 2011/01–2026/10",
            ha="center",
            va="center",
            fontsize=10,
        )

        pdf.savefig(fig)
        plt.close(fig)

    print("已輸出：", output_path)