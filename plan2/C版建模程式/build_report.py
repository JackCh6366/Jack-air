"""產出「第二輪_評分與圖表分析.xlsx」：完整評分＋圖表＋說明"""
import pickle
import numpy as np, pandas as pd
from PIL import Image as PILImage
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule
from chart_notes import NOTES

OUT = "第二輪_評分與圖表分析.xlsx"
FONT = "Microsoft JhengHei"
F = lambda **k: Font(name=FONT, **k)
HDR = PatternFill("solid", fgColor="1F3864"); SUB = PatternFill("solid", fgColor="D9E1F2"); NOTE = PatternFill("solid", fgColor="F2F2F2")
thin = Side(style="thin", color="BFBFBF"); BD = Border(left=thin, right=thin, top=thin, bottom=thin)
MT = pickle.load(open("out_metrics.pkl", "rb"))
wb = Workbook(); wb.remove(wb.active)

def title(ws, t, s=None):
    ws["A1"] = t; ws["A1"].font = F(bold=True, size=14, color="1F3864")
    if s: ws["A2"] = s; ws["A2"].font = F(size=10, color="595959")

def table(ws, df, r0, c0=1, fmt=None):
    for j, col in enumerate(df.columns):
        c = ws.cell(r0, c0 + j, str(col)); c.font = F(bold=True, color="FFFFFF"); c.fill = HDR; c.border = BD
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False)):
        for j, v in enumerate(row):
            if isinstance(v, (float, np.floating)) and np.isnan(v): v = None
            if isinstance(v, np.generic): v = v.item()
            c = ws.cell(r0 + 1 + i, c0 + j, v); c.font = F(size=10); c.border = BD
            col = df.columns[j]
            if fmt and col in fmt: c.number_format = fmt[col]
            elif isinstance(v, float): c.number_format = "0.000"
    ws.row_dimensions[r0].height = 36
    return r0 + 1, r0 + len(df)

def widths(ws, w):
    for i, x in enumerate(w, 1): ws.column_dimensions[get_column_letter(i)].width = x

def scale(ws, rng, rev=False):
    lo, hi = ("63BE7B", "F8696B") if not rev else ("F8696B", "63BE7B")
    ws.conditional_formatting.add(rng, ColorScaleRule(start_type="min", start_color=lo, mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color=hi))

NUMF = {"MSE": "#,##0", "RMSE": "#,##0", "MAE": "#,##0", "MAPE(%)": "0.00", "MedAPE(%)": "0.00", "偏誤MPE(%)": "0.00",
        "方向正確率": "0.0%", "誤差>10%比例": "0.0%", "樣本數": "0"}

# ---------- 0 指標說明 ----------
ws = wb.create_sheet("0.評分指標說明")
title(ws, "評分指標說明與閱讀重點", "第二輪建模（1204 已補齊資料，曼谷＝蘇凡納布）｜任務一、二迴歸預測；任務三 ABCD 分類｜所有數值由 Python 程式計算")
defs = [
    ("迴歸", "R²(人數)", "10 個機場混在一起計算的決定係數。1＝完美，0＝等於猜平均。", "因機場規模差很大（香港 20 萬 vs 吉隆坡 4 萬），只要猜對規模就有高分，會高估模型能力。"),
    ("迴歸", "R²(各機場平均)", "每個機場分別計算 R² 後取平均。", "較能代表模型對單一機場月度起伏的解釋力，建議報告以此為主。"),
    ("迴歸", "R²(月變化率)", "以 log(本月/上月) 計算，是模型真正預測的目標。", "最嚴格的 R²；負值代表比「預測變化為 0（沿用上月）」還差。"),
    ("迴歸", "MSE／RMSE", "誤差平方的平均／其平方根（單位：人次）。", "對大誤差很敏感；量大的機場（香港）影響最大。"),
    ("迴歸", "MAE", "絕對誤差平均（人次）。", "直觀的「平均差多少人」。"),
    ("迴歸", "MAPE／MedAPE", "絕對百分比誤差的平均／中位數（%）。", "不受機場規模影響，本專題主要指標；MedAPE 不受極端月份影響。"),
    ("迴歸", "偏誤 MPE", "(預測−實際)/實際 的平均（%）。", "正＝平均高估、負＝平均低估；接近 0 代表沒有系統性偏差。"),
    ("迴歸", "方向正確率", "預測的漲跌方向（相對上月）與實際相同的比例。", "對營運規劃（加班機或減班）很實用。"),
    ("迴歸", "MASE", "模型 MAE ÷ 「沿用上月」的 MAE。", "小於 1 代表比最簡單的方法好；0.6 代表誤差只有它的 6 成。"),
    ("常態", "偏態／超額峰態", "偏態 0＝對稱；超額峰態 0＝和常態一樣，>0 代表厚尾（極端值較多）。", ""),
    ("常態", "Shapiro-Wilk／Jarque-Bera", "常態性檢定；p ≥ 0.05 表示不能拒絕常態。", "樣本越多越容易被判「非常態」，需搭配 Q-Q 圖判斷。"),
    ("分類", "準確率", "判對的比例。", "等級不平衡時可能誤導。"),
    ("分類", "平衡準確率", "各等級 Recall 的平均。", "不受各等級筆數多寡影響。"),
    ("分類", "Precision／Recall／F1", "判成該級中正確的比例／該級被找出的比例／兩者調和平均。", ""),
    ("分類", "Macro F1／Weighted F1", "各等級 F1 簡單平均／依筆數加權平均。", "Macro F1 對少數的 A 級較敏感。"),
    ("分類", "Cohen Kappa／加權 Kappa", "扣除隨機猜中後的一致性；加權版考慮等級順序（錯兩級扣更多）。", "0.8 以上一般視為「高度一致」。"),
    ("分類", "MCC", "綜合考量所有格子的相關係數（−1～1）。", "被認為是不平衡分類最穩健的單一指標。"),
    ("分類", "AUC／Log loss", "機率排序能力（0.5 亂猜～1 完美）／機率預測的誤差（越小越好）。", "只適用會輸出機率的分類模型。"),
    ("", "", "", ""),
    ("重點結論", "迴歸", "驗證集 R²(人數) 0.95–0.97、各機場平均 R² 約 0.61–0.65、月變化率 R² 約 0.52–0.56；MAPE 6.44–6.59%（XGBoost 最低）；MASE 約 0.62（誤差約為「沿用上月」的 6 成）；方向正確率約 79–82%。", ""),
    ("重點結論", "常態", "10 機場合併的殘差因厚尾不符合常態，但 V1 與 XGBoost 分機場檢定 10 個機場殘差全部接近常態（p ≥ 0.05）；Q-Q 圖 r 達 0.976–0.996。", ""),
    ("重點結論", "分類", "迴歸再分級（V1）：準確率 0.900、Macro F1 0.856、加權 Kappa 0.912、MCC 0.843，除平衡準確率外全部指標最佳；錯誤皆為相鄰等級。", ""),
]
a, b = table(ws, pd.DataFrame(defs, columns=["類別", "指標", "定義", "閱讀重點"]), 4)
for r in range(a, b + 1):
    for j in (3, 4): ws.cell(r, j).alignment = Alignment(wrap_text=True, vertical="top")
widths(ws, [10, 24, 60, 60])

# ---------- 1 迴歸評分總表 ----------
ws = wb.create_sheet("1.迴歸評分總表")
title(ws, "任務一、二：迴歸模型完整評分", "Prophet 驗證集為每月重訓結果；版本1 與版本2 的 RandomForest 設定相同，所以分數相同")
R = MT["REG"].copy()
tk = {"—": 0, "任務一 基本": 1, "任務一 假日篩選": 2, "任務二 假日＋季節篩選": 3}
R = R.assign(_s=R.集合.map({"測試集": 0, "驗證集": 1}), _t=R.任務.map(tk), _v=R.版本.map({"共用": 0, "版本1": 1, "版本2": 2})).sort_values(["_s", "_v", "模型", "_t"]).drop(columns=["_s", "_t", "_v"])
a, b = table(ws, R, 4, fmt=NUMF)
cols = list(R.columns)
for c in ["MAPE(%)", "RMSE"]:
    L = get_column_letter(cols.index(c) + 1); scale(ws, f"{L}{a}:{L}{b}")
for c in ["R²(各機場平均)", "R²(月變化率)"]:
    L = get_column_letter(cols.index(c) + 1); scale(ws, f"{L}{a}:{L}{b}", rev=True)
widths(ws, [8, 20, 22, 8] + [11] * 14); ws.freeze_panes = "E5"

# ---------- 2 各機場迴歸評分 ----------
ws = wb.create_sheet("2.各機場迴歸評分")
title(ws, "各機場迴歸評分（任務二最終模型）", "每個機場每個集合：測試集 25 個月、驗證集 43 個月")
C = MT["CITY"].sort_values(["集合", "機場", "模型"], ascending=[False, True, True])
a, b = table(ws, C, 4, fmt=NUMF)
cols = list(C.columns); L = get_column_letter(cols.index("MAPE(%)") + 1); scale(ws, f"{L}{a}:{L}{b}")
r = b + 3
ws.cell(r, 1, "驗證集 MAPE（%）樞紐表").font = F(bold=True, size=11)
pv = MT["CITY"][MT["CITY"].集合 == "驗證集"].pivot(index="機場", columns="模型", values="MAPE(%)").reset_index()
a2, b2 = table(ws, pv, r + 1, fmt={c: "0.00" for c in pv.columns})
scale(ws, f"B{a2}:{get_column_letter(pv.shape[1])}{b2}")
r = b2 + 3
ws.cell(r, 1, "驗證集 R²(月變化率) 樞紐表").font = F(bold=True, size=11)
pv = MT["CITY"][MT["CITY"].集合 == "驗證集"].pivot(index="機場", columns="模型", values="R²(月變化率)").reset_index()
a2, b2 = table(ws, pv, r + 1)
scale(ws, f"B{a2}:{get_column_letter(pv.shape[1])}{b2}", rev=True)
widths(ws, [18, 8, 12] + [11] * 14); ws.freeze_panes = "D5"

# ---------- 3 殘差常態 ----------
ws = wb.create_sheet("3.殘差常態檢定")
title(ws, "殘差常態性檢定（殘差＝log 實際 − log 預測）", "上半：各模型 10 機場合併；下半：驗證集各機場分別檢定")
N = MT["NORM"]
a, b = table(ws, N[N.機場 == "全部"], 4)
a2, b2 = table(ws, N[N.機場 != "全部"].sort_values(["模型", "機場"]), b + 3)
for r in range(a2, b2 + 1):
    if ws.cell(r, 10).value == "接近常態": ws.cell(r, 10).fill = PatternFill("solid", fgColor="E2EFDA")
widths(ws, [18, 8, 10, 10, 10, 10, 10, 14, 14, 12])

# ---------- 4 描述統計 ----------
ws = wb.create_sheet("4.資料描述統計")
title(ws, "各機場旅客量描述統計（排除疫情期，100/01–115/10 共 152 個月）", "Shapiro p 值 ≥ 0.05 表示接近常態分配")
D = MT["DESC"]
a, b = table(ws, D, 4, fmt={**{c: "#,##0" for c in ["平均", "中位數", "標準差", "最小", "Q1", "Q3", "最大", "疫情前平均(100–108)", "疫情後平均(112/04–115/10)"]},
                          "變異係數": "0.00", "疫情後/疫情前": "0%", "月數": "0"})
widths(ws, [12] + [12] * 17)

# ---------- 5–7 分類 ----------
ws = wb.create_sheet("5.分類評分總表")
title(ws, "任務三：分類完整評分", "AUC／Log loss 僅適用輸出機率的模型；迴歸再分級與基準不輸出機率")
CR = MT["CR"].assign(_s=lambda d: d.集合.map({"測試集": 0, "驗證集": 1})).sort_values(["_s", "Macro F1"], ascending=[True, False]).drop(columns="_s")
a, b = table(ws, CR, 4, fmt={"樣本數": "0"})
cols = list(CR.columns)
for c in ["準確率", "Macro F1", "加權Kappa(二次)", "MCC"]:
    L = get_column_letter(cols.index(c) + 1); scale(ws, f"{L}{a}:{L}{b}", rev=True)
widths(ws, [28, 8] + [12] * 13)

ws = wb.create_sheet("6.各等級PRF")
title(ws, "任務三：各等級 Precision／Recall／F1")
PC = MT["PERCLASS"].sort_values(["集合", "模型", "等級"], ascending=[False, True, True])
a, b = table(ws, PC, 4, fmt={"實際筆數": "0"})
L = get_column_letter(list(PC.columns).index("F1") + 1); scale(ws, f"{L}{a}:{L}{b}", rev=True)
widths(ws, [28, 8, 6, 11, 11, 11, 10])

ws = wb.create_sheet("7.各機場分類準確率")
title(ws, "任務三：各機場分類準確率")
r = 4
for s in ["驗證集", "測試集"]:
    ws.cell(r, 1, s).font = F(bold=True, size=11)
    pv = MT["CCITY"][MT["CCITY"].集合 == s].pivot(index="機場", columns="模型", values="準確率").reset_index()
    a, b = table(ws, pv, r + 1, fmt={c: "0.00" for c in pv.columns})
    scale(ws, f"B{a}:{get_column_letter(pv.shape[1])}{b}", rev=True); r = b + 3
widths(ws, [12] + [14] * 10)

# ---------- 8 圖表說明總覽 ----------
ws = wb.create_sheet("8.圖表說明總覽")
title(ws, "圖表說明總覽（共 27 張）", "圖檔另附於壓縮檔，可直接放入報告或簡報")
nd = pd.DataFrame([(n[0].split("_")[0], n[1], n[2], n[3], n[4]) for n in NOTES], columns=["編號", "圖表", "怎麼看", "主要發現", "對專題的意義"])
a, b = table(ws, nd, 4)
for r in range(a, b + 1):
    for j in range(3, 6): ws.cell(r, j).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[r].height = 110
widths(ws, [7, 24, 45, 60, 50])

# ---------- 圖表工作表 ----------
GROUPS = [("A", "圖A 資料探索"), ("B", "圖B 迴歸預測"), ("C", "圖C 分類"), ("D", "圖D 115年11月預測")]
for g, name in GROUPS:
    ws = wb.create_sheet(name)
    title(ws, name, "每張圖上方為說明：怎麼看 → 主要發現 → 對專題的意義")
    widths(ws, [14] + [12] * 14)
    r = 4
    for fn, t, how, find, mean in [n for n in NOTES if n[0].startswith(g)]:
        ws.cell(r, 1, f"{fn.split('_')[0]}　{t}").font = F(bold=True, size=12, color="1F3864"); r += 1
        for lab, txt in [("怎麼看", how), ("主要發現", find), ("意義", mean)]:
            ws.cell(r, 1, lab).font = F(bold=True, size=10); ws.cell(r, 1).fill = SUB; ws.cell(r, 1).alignment = Alignment(vertical="top")
            ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=15)
            c = ws.cell(r, 2, txt); c.font = F(size=10); c.alignment = Alignment(wrap_text=True, vertical="top"); c.fill = NOTE
            ws.row_dimensions[r].height = 15 * (1 + len(txt) // 95); r += 1
        path = f"charts/{fn}.png"
        w0, h0 = PILImage.open(path).size
        W = 1150; H = int(h0 * W / w0)
        img = XLImage(path); img.width, img.height = W, H
        ws.add_image(img, f"A{r + 1}")
        r += int(H / 20) + 4
for s in wb.worksheets:
    s.sheet_view.showGridLines = False
wb.save(OUT); print("saved", OUT)
