"""產出結果 Excel：第二輪建模結果.xlsx"""
import pickle
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.chart import BarChart, Reference
from common import *
import collect as C

OUT = "第二輪建模結果.xlsx"
FONT = "Microsoft JhengHei"
F = lambda **k: Font(name=FONT, **k)
HDR_FILL = PatternFill("solid", fgColor="1F3864")
SUB_FILL = PatternFill("solid", fgColor="D9E1F2")
BEST_FILL = PatternFill("solid", fgColor="E2EFDA")
thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)

wb = Workbook()
wb.remove(wb.active)

def title(ws, text, sub=None):
    ws["A1"] = text; ws["A1"].font = F(bold=True, size=14, color="1F3864")
    if sub:
        ws["A2"] = sub; ws["A2"].font = F(size=10, color="595959")

def table(ws, df, r0, c0=1, fmt=None, widths=None, index=False, hdr_fill=HDR_FILL):
    """寫入 DataFrame；fmt: {欄名: number_format}；回傳 (首列, 末列)"""
    if index:
        df = df.reset_index()
    for j, col in enumerate(df.columns):
        c = ws.cell(r0, c0 + j, str(col))
        c.font = F(bold=True, color="FFFFFF" if hdr_fill is HDR_FILL else "000000"); c.fill = hdr_fill
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True); c.border = BORDER
    for i, row in enumerate(df.itertuples(index=False)):
        for j, v in enumerate(row):
            if isinstance(v, (float, np.floating)) and np.isnan(v):
                v = None
            if isinstance(v, np.generic):
                v = v.item()
            c = ws.cell(r0 + 1 + i, c0 + j, v)
            c.font = F(size=10); c.border = BORDER
            col = df.columns[j]
            if fmt and col in fmt:
                c.number_format = fmt[col]
            elif isinstance(v, float):
                c.number_format = "0.00"
    ws.row_dimensions[r0].height = 32
    return r0 + 1, r0 + len(df)

def widths(ws, w):
    for i, x in enumerate(w, 1):
        ws.column_dimensions[get_column_letter(i)].width = x

T = C.model_table()
CT = C.city_table()
FC = C.fcst_table()
ml, ts, cl = C.ml, C.ts, C.cl

# ================= 0 說明與結論 =================
ws = wb.create_sheet("0.說明與結論")
title(ws, "桃園機場 10 航點月出境旅客量 — 第二輪建模結果", "資料：1204 已補齊（曼谷＝蘇凡納布單一機場，100/01–115/10）＋ 11地假期辦公日曆與選舉日｜所有數值由 Python 程式計算（見附檔程式）")
lines = [
    ("資料切分", ""),
    ("訓練集", "100/01–106/12（前 13 個月僅作落後值輸入）"),
    ("測試集", "107/01–109/01：用來比較模型與篩選特徵"),
    ("驗證集", "112/04–115/10：最終檢查，不參與挑選；另拆前段 112/04–113/03（去年同期落在疫情）與後段 113/04–115/10"),
    ("捨棄", "109/02–112/03 疫情期不作為樣本；112/01–03 實際值僅作為「上月」等輸入"),
    ("預測目標", "log(次月旅客量／本月旅客量)，再換回人數；評估指標 MAPE（平均絕對百分比誤差）、RMSE、MAE"),
    ("驗證方式", "固定模型：以訓練＋測試期重訓一次後逐月預測驗證期；每月重訓：每個月加入最新資料重訓（擴張視窗）"),
    ("", ""),
    ("主要結論", ""),
    ("任務一 假日特徵", "只加假日特徵時，測試集 MAPE 小幅改善（線性 9.66→9.31、RF 8.83→8.65），但驗證集沒有改善甚至略差（線性 9.60→9.97）→ 假日特徵單獨使用效果有限，且有過度配合測試期的現象"),
    ("任務二 季節特徵", "加入季節特徵後誤差大幅下降：測試集 MAPE 由約 9% 降到 5.4–5.8%，驗證集降到 6.4–6.6%。最有用的是 STL 季節指數步長與去年同期季節步長"),
    ("假日特徵的最終角色", "加入季節特徵後，線性模型只保留「目的地假日天數」，RF、HistGB、XGBoost 保留「春節」；SARIMAX 中「目的地假日天數」在香港、首爾、新加坡、胡志明市、馬尼拉達 5% 顯著"),
    ("最佳模型（驗證集）", "版本2 XGBoost 6.44%（每月重訓 6.22%）最低；版本1 Ridge+RF 平均 6.51%（每月重訓 6.32%）；線性迴歸 6.58%、RF 6.59%。前幾名差距不到 0.15 個百分點，可視為同一水準"),
    ("與強基準比較", "簡單規則「上月×去年同期季節步長」驗證集 7.04%，最佳模型約好 0.6 個百分點（約 8.5%）；Seasonal Naive 在驗證前段因疫情高達 71%"),
    ("SARIMA", "疫情前測試集 5.36%，與最佳的 XGBoost（5.39%）同級；但驗證前段 9.83% 偏高：疫情造成序列中斷，模型需要時間重新追上水準；驗證後段 6.24% 已和機器學習相當"),
    ("Prophet", "沒有「上月實際值」輸入，疫情後水準改變時追不上，驗證集 10.12%，不建議作為主要模型"),
    ("任務三 分類", "最佳方法是「迴歸預測再依門檻分級」（V1 Ridge+RF 平均）：驗證集準確率 0.900、MacroF1 0.856，明顯優於直接分類（0.80–0.83）與上月等級基準（0.828）。直接分類模型受訓練期（D、C 多）與驗證期（B、C 多）等級分布差異影響"),
    ("115/11 預測重點", "香港預測約 19.8 萬，落在 A/B 門檻（20 萬）下方，迴歸判 B、分類模型判 A；首爾約 9.7 萬（判 C）與曼谷蘇凡納布約 10.2 萬（判 B）都在 B/C 門檻（10 萬）附近。三者都屬邊界案例，報告中應一併說明"),
    ("", ""),
    ("工作表說明", ""),
    ("1.模型總表", "兩個版本所有模型 × 任務一／二的測試、驗證成績"),
    ("2.任務一 假日篩選", "各模型的前向篩選步驟、單組消融結果"),
    ("3.任務二 季節分析", "各機場 STL 季節指數（log 尺度）與旺淡季"),
    ("4.任務二 特徵篩選", "在任務一結果上加入季節特徵、再檢查假日特徵的步驟"),
    ("5.係數與重要度", "線性模型係數、樹模型特徵重要度、SARIMAX 假日係數與 p 值"),
    ("6.各機場驗證MAPE", "主要模型在各機場的驗證集誤差"),
    ("7.任務三 分類比較", "分類模型與基準成績"),
    ("8.任務三 混淆矩陣", "測試、驗證集混淆矩陣"),
    ("9.任務三 等級分布", "各期間各機場等級筆數"),
    ("10.115年11月預測", "各模型 115/11 預測值與等級"),
    ("11.預測明細", "所有主要模型逐月預測值"),
    ("12.特徵定義", "所有特徵的定義與來源"),
]
for i, (a, b) in enumerate(lines, 4):
    ws.cell(i, 1, a).font = F(bold=bool(a and not b) or a in ("主要結論",), size=11 if not b else 10)
    if a and not b:
        ws.cell(i, 1).fill = SUB_FILL; ws.cell(i, 2).fill = SUB_FILL
    c = ws.cell(i, 2, b); c.font = F(size=10); c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(i, 1).alignment = Alignment(vertical="top")
widths(ws, [22, 120])

# ================= 1 模型總表 =================
ws = wb.create_sheet("1.模型總表")
title(ws, "任務一、二：模型總表（MAPE 單位：%）",
      "版本1＝建議模型；版本2＝指定模型（線性迴歸基準、RF 對照、XGBoost 主要、SARIMA 時間序列基準、Prophet 對照）。SARIMA 兩版共用。Prophet 只有每月重訓版本（測試集也是每月重訓）")
cols = ["版本", "角色", "模型", "任務", "特徵組", "test_MAPE", "valid_MAPE", "valid_A_MAPE", "valid_B_MAPE", "valid_refit_MAPE",
        "test_RMSE", "valid_RMSE", "test_MAE", "valid_MAE"]
order = {"共用": 0, "版本1 建議": 1, "V1＋V2": 2, "版本2 指定": 3}
tk = {"—": 0, "任務一 基本": 1, "任務一 假日篩選": 2, "任務二 假日＋季節篩選": 3}
T2 = T.assign(_o=T["版本"].map(order), _t=T["任務"].map(tk)).sort_values(["_o", "模型", "_t"])[cols]
T2.columns = ["版本", "角色", "模型", "任務", "篩選後特徵組", "測試集MAPE", "驗證集MAPE(固定)", "驗證前段MAPE 112/04–113/03",
              "驗證後段MAPE 113/04–115/10", "驗證集MAPE(每月重訓)", "測試集RMSE", "驗證集RMSE", "測試集MAE", "驗證集MAE"]
fm = {c: "#,##0" for c in T2.columns if "RMSE" in c or "MAE" in c and "MAPE" not in c}
r1, r2 = table(ws, T2, 4, fmt=fm)
# 相對強基準改善（公式）
base_row = r1 + list(T2["模型"]).index("上月×去年同期季節步長")
ws.cell(4, 15, "驗證集MAPE 相對「上月×季節步長」改善").font = F(bold=True, color="FFFFFF")
ws.cell(4, 15).fill = HDR_FILL; ws.cell(4, 15).alignment = Alignment(wrap_text=True, horizontal="center"); ws.cell(4, 15).border = BORDER
for r in range(r1, r2 + 1):
    c = ws.cell(r, 15, f'=IF(G{r}="","",($G${base_row}-G{r})/$G${base_row})')
    c.number_format = "0.0%;-0.0%;-"; c.font = F(size=10); c.border = BORDER
for r in range(r1, r2 + 1):
    if ws.cell(r, 4).value == "任務二 假日＋季節篩選":
        for j in range(1, 16):
            ws.cell(r, j).fill = BEST_FILL
ws.conditional_formatting.add(f"F{r1}:J{r2}", ColorScaleRule(start_type="min", start_color="63BE7B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="F8696B"))
ws.cell(r2 + 2, 1, "綠底列＝任務二最終模型。O 欄為公式：(基準MAPE − 模型MAPE)／基準MAPE。Prophet 的「驗證集MAPE(固定)」空白，因為它沒有固定模型版本。").font = F(size=9, color="595959")
widths(ws, [12, 14, 20, 20, 48, 11, 12, 14, 14, 13, 11, 11, 11, 11, 16])
ws.freeze_panes = "F5"
# 長條圖：任務二最終模型驗證集 MAPE
fin = T2[(T2["任務"] == "任務二 假日＋季節篩選") | (T2["版本"] == "共用")].copy()
fin = fin[fin["模型"] != "Seasonal Naive 去年同月"]
fin["名稱"] = fin["版本"].str.replace(" 建議", "").str.replace(" 指定", "") + " " + fin["模型"]
fin["驗證MAPE"] = fin["驗證集MAPE(固定)"].fillna(fin["驗證集MAPE(每月重訓)"])
fin = fin.sort_values("驗證MAPE")
cr = r2 + 5
ws.cell(cr - 1, 17, "圖表資料：任務二最終模型驗證集 MAPE（Prophet 為每月重訓）").font = F(bold=True, size=10)
a, b = table(ws, fin[["名稱", "驗證MAPE", "測試集MAPE"]], cr, c0=17, hdr_fill=SUB_FILL)
ch = BarChart(); ch.type = "bar"; ch.style = 10
ch.title = "任務二最終模型 MAPE（%）"; ch.y_axis.title = "MAPE %"
ch.add_data(Reference(ws, min_col=18, max_col=19, min_row=cr, max_row=b), titles_from_data=True)
ch.set_categories(Reference(ws, min_col=17, min_row=a, max_row=b))
ch.height, ch.width = 11, 20
ch.roundedCorners = False; ch.legend.overlay = False; ch.title.overlay = False
ch.x_axis.delete = False; ch.y_axis.delete = False
ws.add_chart(ch, "Q4")
ws.column_dimensions["Q"].width = 28

# ================= 2 任務一 假日篩選 =================
ws = wb.create_sheet("2.任務一 假日篩選")
title(ws, "任務一：假日與選舉特徵篩選（以測試集 MAPE 為準）",
      "基本特徵＝機場虛擬變數＋前1、2個月變化率。方法：前向逐組加入，每次加入讓測試集 MAPE 下降最多的一組，改善 < 0.02 個百分點即停止")
r = 4
summ = []
for (ver, name), s in ml["selection"].items():
    summ.append({"版本": ver, "模型": name, "任務一選入的假日特徵組": "、".join(s["t1_sel"]) or "（無）",
                 "基本特徵 測試MAPE": s["ablation"].iloc[0]["測試集MAPE"], "篩選後 測試MAPE": s["t1_path"].iloc[-1]["測試集MAPE"]})
summ = pd.DataFrame(summ)
ws.cell(r, 1, "A. 篩選結果摘要").font = F(bold=True, size=11); r += 1
_, r = table(ws, summ, r)
r += 2
ws.cell(r, 1, "B. 單組消融：在基本特徵上只加入一組時的測試集 MAPE（負值＝改善）").font = F(bold=True, size=11); r += 1
abl = None
for (ver, name), s in ml["selection"].items():
    a = s["ablation"].set_index("特徵組")["相對基本"].rename(f"{ver} {name}")
    abl = a.to_frame() if abl is None else abl.join(a)
abl = abl.loc[[i for i in abl.index if not i.startswith("＋S")]]
a1, a2 = table(ws, abl, r, index=True)
ws.conditional_formatting.add(f"B{a1}:{get_column_letter(1 + abl.shape[1])}{a2}",
                              ColorScaleRule(start_type="min", start_color="63BE7B", mid_type="num", mid_value=0, mid_color="FFFFFF", end_type="max", end_color="F8696B"))
r = a2 + 3
ws.cell(r, 1, "C. 前向篩選步驟（每一步所有嘗試）").font = F(bold=True, size=11); r += 1
for (ver, name), s in ml["selection"].items():
    ws.cell(r, 1, f"{ver} {name}").font = F(bold=True); r += 1
    _, r = table(ws, s["t1_trials"], r, hdr_fill=SUB_FILL); r += 2
widths(ws, [36, 22, 40, 16, 16, 16, 16, 16])

# ================= 3 季節分析 =================
ws = wb.create_sheet("3.任務二 季節分析")
title(ws, "任務二：STL 季節分析（各機場 log 旅客量的季節指數）",
      "STL（季節–趨勢分解）把序列拆成趨勢＋季節＋殘差。數值 ×100 約等於「該月比全年平均高／低幾 %」。上表用訓練期 100/01–106/12，下表用 100/01–109/01")
r = 4
for lab, key in [("A. 測試期使用（訓練期 100/01–106/12 估計）", "test"), ("B. 驗證期與 115/11 預測使用（100/01–109/01 估計）", "valid")]:
    ws.cell(r, 1, lab).font = F(bold=True, size=11); r += 1
    S = ml["stl"][key].copy(); S.index = [f"{m}月" for m in S.index]; S.index.name = "月份"
    a1, a2 = table(ws, (S * 100).round(1), r, index=True, fmt={c: "0.0" for c in S.columns})
    ws.conditional_formatting.add(f"B{a1}:K{a2}", ColorScaleRule(start_type="min", start_color="5B9BD5", mid_type="num", mid_value=0, mid_color="FFFFFF", end_type="max", end_color="F8696B"))
    r = a2 + 1
    pk = pd.DataFrame({c: ["、".join(S[c].sort_values(ascending=False).index[:3]), "、".join(S[c].sort_values().index[:3])] for c in S.columns},
                      index=["旺季（前3月）", "淡季（後3月）"])
    pk.index.name = "月份"
    _, r = table(ws, pk, r, index=True, hdr_fill=SUB_FILL); r += 3
ws.cell(r, 1, "季節特徵定義：S1 月份虛擬變數；S2 去年同期季節步長＝去年同月 log(本月/上月)（若落在疫情期改用 108 年）；S3 STL 季節指數步長＝季節指數(本月)−季節指數(上月)，並含本月季節指數；S4 旺季／淡季標記（STL 指數前 3／後 3 名）").font = F(size=9, color="595959")
widths(ws, [16] + [12] * 10)

# ================= 4 任務二 特徵篩選 =================
ws = wb.create_sheet("4.任務二 特徵篩選")
title(ws, "任務二：季節特徵加入後的第二階段篩選",
      "流程：①以任務一選出的假日特徵為起點 ②前向逐組加入季節特徵 ③逐一嘗試移除假日特徵組，若移除後測試集 MAPE 不變差（≤ +0.005）就移除")
r = 4
summ = []
for (ver, name), s in ml["selection"].items():
    summ.append({"版本": ver, "模型": name, "任務一假日特徵": "、".join(s["t1_sel"]) or "（無）",
                 "任務二最終特徵組": "、".join(s["t2_sel"]),
                 "任務二被移除的假日組": "、".join(s["t2_back"]["特徵組"]) if len(s["t2_back"]) else "（無）",
                 "最終測試MAPE": T[(T["模型"] == name) & (T["版本"].str.startswith("版本" + ver[1])) & (T["任務"] == "任務二 假日＋季節篩選")]["test_MAPE"].iloc[0]})
_, r = table(ws, pd.DataFrame(summ), r); r += 2
ws.cell(r, 1, "單組消融：基本特徵上只加入一組季節特徵（負值＝改善）").font = F(bold=True, size=11); r += 1
abl = None
for (ver, name), s in ml["selection"].items():
    a = s["ablation"].set_index("特徵組")["相對基本"].rename(f"{ver} {name}")
    abl = a.to_frame() if abl is None else abl.join(a)
abl = abl.loc[[i for i in abl.index if i.startswith("＋S")]]
a1, a2 = table(ws, abl, r, index=True)
ws.conditional_formatting.add(f"B{a1}:{get_column_letter(1 + abl.shape[1])}{a2}",
                              ColorScaleRule(start_type="min", start_color="63BE7B", mid_type="num", mid_value=0, mid_color="FFFFFF", end_type="max", end_color="F8696B"))
r = a2 + 3
for (ver, name), s in ml["selection"].items():
    ws.cell(r, 1, f"{ver} {name}：季節特徵前向步驟").font = F(bold=True); r += 1
    _, r = table(ws, s["t2_trials"], r, hdr_fill=SUB_FILL); r += 1
    if len(s["t2_back"]):
        ws.cell(r, 1, "移除假日特徵組").font = F(bold=True, size=10); r += 1
        _, r = table(ws, s["t2_back"], r, hdr_fill=SUB_FILL)
    r += 2
widths(ws, [22, 22, 40, 60, 30, 14])

# ================= 5 係數與重要度 =================
ws = wb.create_sheet("5.係數與重要度")
title(ws, "特徵係數與重要度", "線性模型係數為標準化前（線性迴歸）或標準化後（Ridge／ElasticNet）；樹模型為不純度重要度；SARIMAX 為各機場假日外生變數係數（log 尺度）")
r = 4
coef = pd.DataFrame({f"{v} {n}｜{t}": s for (v, n, t), s in ml["coef"].items() if t.startswith("任務二")})
ws.cell(r, 1, "A. 線性模型係數（任務二最終）").font = F(bold=True, size=11); r += 1
_, r = table(ws, coef.round(4), r, index=True, fmt={c: "0.0000" for c in coef.columns}); r += 2
imp = pd.DataFrame({f"{v} {n}｜{t}": s for (v, n, t), s in ml["importance"].items() if t.startswith("任務二")})
imp = imp.loc[imp.max(axis=1).sort_values(ascending=False).index]
ws.cell(r, 1, "B. 樹模型特徵重要度（任務二最終）").font = F(bold=True, size=11); r += 1
_, r = table(ws, imp, r, index=True, fmt={c: "0.000" for c in imp.columns}); r += 2
ws.cell(r, 1, "C. SARIMAX 假日外生變數（以 100/01–115/10 非疫情資料估計）").font = F(bold=True, size=11); r += 1
s = ts["sarima"].dropna(subset=["exog_p"])
rows = []
for _, x in s.iterrows():
    for k in x.exog_coef:
        rows.append({"機場": x.city, "任務": x.task, "變數": k, "係數": x.exog_coef[k], "p值": x.exog_p[k],
                     "5%顯著": "是" if pd.notna(x.exog_p[k]) and x.exog_p[k] < 0.05 else ""})
_, r = table(ws, pd.DataFrame(rows), r, fmt={"係數": "0.0000", "p值": "0.0000"}); r += 2
ws.cell(r, 1, "D. SARIMA 階數（訓練期依 AIC 選擇）").font = F(bold=True, size=11); r += 1
table(ws, pd.DataFrame([{"機場": c, "非季節(p,d,q)": str(o), "季節(P,D,Q,s)": str(so)} for c, o, so in ts["orders"]]), r)
widths(ws, [24, 22, 22, 22, 22, 22, 22, 22])

# ================= 6 各機場 =================
ws = wb.create_sheet("6.各機場驗證MAPE")
title(ws, "各機場驗證集 MAPE（%，任務二最終模型，112/04–115/10）")
a1, a2 = table(ws, CT.round(2), 4, index=True)
ws.conditional_formatting.add(f"B{a1}:G{a2}", ColorScaleRule(start_type="min", start_color="63BE7B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="F8696B"))
widths(ws, [14, 20, 18, 14, 14, 14, 18])

# ================= 7 任務三 =================
ws = wb.create_sheet("7.任務三 分類比較")
title(ws, "任務三：次月等級分類（A ≥ 20萬、B 10–20萬、C 5–10萬、D < 5萬）",
      "特徵：機場、上月等級、上月量（log）、上月量距三個門檻、前1–2月變化率、季節特徵（S1–S4）、春節、目的地假日。「變動月準確率」＝只看等級和上月不同的月份")
R = cl["results"].copy()
R["集合"] = R["集合"].map({"test": "測試集", "valid": "驗證集(固定)", "valid_refit": "驗證集(每月重訓)"})
R = R.rename(columns={"準確率_A": "驗證前段準確率", "MacroF1_A": "驗證前段MacroF1", "準確率_B": "驗證後段準確率", "MacroF1_B": "驗證後段MacroF1"})
a1, a2 = table(ws, R, 4, fmt={c: "0.000" for c in R.columns if "率" in c or "F1" in c or "占比" in c})
for r in range(a1, a2 + 1):
    if str(ws.cell(r, 1).value).startswith("迴歸再分級(V1"):
        for j in range(1, R.shape[1] + 1):
            ws.cell(r, j).fill = BEST_FILL
ws.cell(a2 + 2, 1, "綠底＝建議方法：用任務二最佳迴歸模型（V1 Ridge+RF 平均）預測人數，再依門檻分級。直接分類模型使用類別加權（balanced）處理不平衡。").font = F(size=9, color="595959")
widths(ws, [28, 16, 9, 9, 8, 12, 11, 12, 12, 13, 13, 13, 13])

ws = wb.create_sheet("8.任務三 混淆矩陣")
title(ws, "任務三：混淆矩陣（列＝實際，欄＝預測）")
r = 3
for prot, lab in [("test", "測試集"), ("valid", "驗證集")]:
    for name in ["基準：上月等級", "迴歸再分級(V1 Ridge+RF平均)", "迴歸再分級(V2 XGBoost)", "XGBoost分類", "有序邏輯斯(Frank-Hall)", "隨機森林分類"]:
        cm = pd.DataFrame(cl["cm"][(prot, name)], index=[f"實際{g}" for g in "ABCD"], columns=[f"預測{g}" for g in "ABCD"])
        cm.index.name = f"{lab}｜{name}"
        a1, a2 = table(ws, cm, r, index=True, fmt={c: "0" for c in cm.columns})
        r = a2 + 2
widths(ws, [36, 10, 10, 10, 10])

ws = wb.create_sheet("9.任務三 等級分布")
title(ws, "任務三：各期間等級筆數", "訓練期以 C、D 為主，驗證期以 B、C 為主，等級分布明顯移動，這是直接分類模型在驗證集表現下降的主因")
dist = cl["dist"].copy(); dist.index = dist.index.map({"train": "訓練 100/01–106/12", "test": "測試 107/01–109/01", "valid": "驗證 112/04–115/10"})
_, r = table(ws, dist, 4, index=True, fmt={c: "0" for c in dist.columns}); r += 2
cd = cl["city_dist"].copy(); cd.columns = ["訓練", "測試", "驗證"]
table(ws, cd, r, index=True)
widths(ws, [22, 16, 16, 16, 10])

# ================= 10 115/11 預測 =================
ws = wb.create_sheet("10.115年11月預測")
title(ws, "115 年 11 月預測（以 100/01–115/10 全部非疫情資料重訓）",
      "建議採用 V1 Ridge+RF 平均的預測值，並以門檻分級。旅客量單位：人次；RF P(·) 為隨機森林分類機率")
fc = FC.copy(); fc.index.name = "機場"
num = [c for c in fc.columns if fc[c].dtype != object and not c.startswith("RF P")]
a1, a2 = table(ws, fc, 4, index=True, fmt={**{c: "#,##0" for c in num}, **{c: "0.0%" for c in fc.columns if c.startswith("RF P")}})
# 與上月、去年同月比較（公式）
n = fc.shape[1] + 2
for k, (lab, ref) in enumerate([("建議預測 vs 115/10", "B"), ("建議預測 vs 114/11", "C")]):
    col = n + k
    c = ws.cell(4, col, lab); c.font = F(bold=True, color="FFFFFF"); c.fill = HDR_FILL; c.border = BORDER; c.alignment = Alignment(wrap_text=True, horizontal="center")
    pc = get_column_letter(list(fc.columns).index("建議預測值(V1 Ridge+RF平均)") + 2)
    for r in range(a1, a2 + 1):
        x = ws.cell(r, col, f"={pc}{r}/{ref}{r}-1"); x.number_format = "+0.0%;-0.0%;0.0%"; x.font = F(size=10); x.border = BORDER
for r in range(a1, a2 + 1):
    if ws.cell(r, 1).value in ("香港", "首爾仁川", "曼谷蘇凡納布"):
        for j in range(1, n + 2):
            ws.cell(r, j).fill = PatternFill("solid", fgColor="FFF2CC")
ws.cell(a2 + 2, 1, "黃底＝邊界案例：香港預測接近 A/B 門檻 20 萬，首爾、曼谷蘇凡納布接近 B/C 門檻 10 萬；迴歸分級與分類模型判斷不一致，建議報告時同時呈現機率與門檻距離。最後兩欄為公式。").font = F(size=9, color="595959")
widths(ws, [12] + [13] * (n + 1))

# ================= 11 預測明細 =================
ws = wb.create_sheet("11.預測明細")
title(ws, "逐月預測明細（測試集與驗證集，固定模型）")
pr = ml["preds"]
keep = {"上月×去年同期季節步長": "基準 上月×季節步長", "V1|Ridge+RF平均|任務二 假日＋季節篩選": "V1 Ridge+RF平均",
        "V2|LinearRegression|任務二 假日＋季節篩選": "V2 線性迴歸", "V2|RandomForest|任務二 假日＋季節篩選": "V2 隨機森林",
        "V2|XGBoost|任務二 假日＋季節篩選": "V2 XGBoost"}
d = pr[pr.model.isin(keep) & pr.protocol.isin(["test", "valid"])].copy()
d["model"] = d.model.map(keep)
w = d.pivot_table(index=["protocol", "city", "t"], columns="model", values="pred").reset_index()
yv = d.drop_duplicates(["protocol", "city", "t"]).set_index(["protocol", "city", "t"]).y
w["實際"] = yv.reindex(list(zip(w.protocol, w.city, w.t))).values
s = ts["sarima"]; s = s[(s.task == "任務二 假日＋季節篩選") & s.protocol.isin(["test", "valid"])].set_index(["protocol", "city", "t"]).pred
w["SARIMAX"] = s.reindex(list(zip(w.protocol, w.city, w.t))).values
p = ts["prophet"]; p = p[(p.task == "任務二 假日＋季節篩選")].copy(); p["protocol"] = p.protocol.replace({"valid_refit": "valid"})
w["Prophet(每月重訓)"] = p.set_index(["protocol", "city", "t"]).pred.reindex(list(zip(w.protocol, w.city, w.t))).values
w["年月"] = w.t.map(t2roc); w["集合"] = w.protocol.map({"test": "測試", "valid": "驗證"})
w = w.sort_values(["protocol", "city", "t"])
w = w[["集合", "city", "年月", "實際", "基準 上月×季節步長", "V1 Ridge+RF平均", "V2 線性迴歸", "V2 隨機森林", "V2 XGBoost", "SARIMAX", "Prophet(每月重訓)"]].rename(columns={"city": "機場"})
table(ws, w, 3, fmt={c: "#,##0" for c in w.columns[3:]})
widths(ws, [8, 12, 10] + [14] * 8)
ws.freeze_panes = "D4"

# ================= 12 特徵定義 =================
ws = wb.create_sheet("12.特徵定義")
title(ws, "特徵定義")
defs = [
    ("基本", "c_機場", "機場虛擬變數", "1205"),
    ("基本", "f_mom1 / f_mom2", "前1、2個月的 log 變化率（上月/前月、前月/前前月）", "1205"),
    ("G1", "tw_hol / tw_off", "台灣當月平日國定假日天數／放假總天數（含週末）", "台灣辦公日曆"),
    ("G2", "tw_long / tw_maxrun", "台灣當月屬於連續放假≥3天的天數／最長連假長度", "台灣辦公日曆"),
    ("G3", "tw_makeup", "台灣當月補班天數（週末上班）", "台灣辦公日曆"),
    ("G4", "tw_cny / d_cny", "台灣／目的地春節（農曆新年）是否落在當月", "假期總表"),
    ("G5", "d_hol", "目的地當月平日假日天數（放假、補假、調整放假、選舉放假）", "假期總表"),
    ("G6", "tw_elec / d_elec", "台灣當月有投票日／目的地當月有選舉放假", "選舉日、假期總表"),
    ("G7", "*_d12", "上述 tw_hol、tw_long、tw_maxrun、tw_cny、d_hol、d_cny 與去年同月的差", "計算"),
    ("S1", "m_1…m_12", "月份虛擬變數", "計算"),
    ("S2", "s_lagstep", "去年同月 log(本月/上月)；若落在疫情期，往前推到 108 年", "1205"),
    ("S3", "s_stlstep / s_stlidx", "STL 季節指數 本月−上月／本月季節指數", "STL 分解"),
    ("S4", "s_peak / s_off", "STL 季節指數前 3 名（旺季）／後 3 名（淡季）月份", "STL 分解"),
    ("任務三", "gp_ord / dist0–2", "上月等級（D=0…A=3）／上月 log 量距 5萬、10萬、20萬 門檻", "1205"),
    ("說明", "", "東京成田、大阪關西共用日本假日；曼谷蘇凡納布使用泰國假日；目的地資料來自假期檔，台灣部分已與人事行政總處辦公日曆核對", ""),
]
table(ws, pd.DataFrame(defs, columns=["組別", "變數", "定義", "來源"]), 3)
widths(ws, [10, 22, 80, 20])

for s in wb.worksheets:
    s.sheet_view.showGridLines = False
wb.save(OUT)
print("saved", OUT)
