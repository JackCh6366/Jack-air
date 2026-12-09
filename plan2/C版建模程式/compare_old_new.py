"""新增工作表：1205（曼谷合併）vs 1204（曼谷蘇凡納布）結果對照"""
import pickle, pandas as pd, numpy as np, openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
OLD, NEW = "/home/claude/work/project", "."
def load(d):
    return pickle.load(open(f"{d}/out_metrics.pkl", "rb")), pickle.load(open(f"{d}/out_cls.pkl", "rb"))
(mo, co), (mn, cn) = load(OLD), load(NEW)
rows = []
for v, m, lab in [("版本1", "Ridge+RF平均", "V1 Ridge+RF平均"), ("版本2", "XGBoost", "V2 XGBoost"), ("版本2", "LinearRegression", "V2 線性迴歸"),
                  ("版本2", "RandomForest", "V2 隨機森林"), ("共用", "SARIMA／SARIMAX", "SARIMAX"), ("版本2", "Prophet", "Prophet")]:
    for s in ["測試集", "驗證集"]:
        def g(M):
            R = M["REG"]; return R[(R.版本 == v) & (R.模型 == m) & (R.任務 == "任務二 假日＋季節篩選") & (R.集合 == s)].iloc[0]
        a, b = g(mo), g(mn)
        rows.append(["迴歸 MAPE(%)", lab, s, a["MAPE(%)"], b["MAPE(%)"]])
        rows.append(["迴歸 R²(各機場平均)", lab, s, a["R²(各機場平均)"], b["R²(各機場平均)"]])
for m in ["迴歸再分級(V1 Ridge+RF平均)", "XGBoost分類", "基準：上月等級"]:
    for s in ["測試集", "驗證集"]:
        a = mo["CR"][(mo["CR"].模型 == m) & (mo["CR"].集合 == s)].iloc[0]; b = mn["CR"][(mn["CR"].模型 == m) & (mn["CR"].集合 == s)].iloc[0]
        rows.append(["分類 準確率", m, s, a["準確率"], b["準確率"]]); rows.append(["分類 Macro F1", m, s, a["Macro F1"], b["Macro F1"]])
for lab, ko, kn in [("曼谷 驗證集 MAPE(%)：V1", "曼谷", "曼谷蘇凡納布")]:
    a = mo["CITY"][(mo["CITY"].機場 == ko) & (mo["CITY"].集合 == "驗證集") & (mo["CITY"].模型 == "V1 Ridge+RF平均")]["MAPE(%)"].iloc[0]
    b = mn["CITY"][(mn["CITY"].機場 == kn) & (mn["CITY"].集合 == "驗證集") & (mn["CITY"].模型 == "V1 Ridge+RF平均")]["MAPE(%)"].iloc[0]
    rows.append(["曼谷", lab, "驗證集", a, b])
a = mo["CCITY"][(mo["CCITY"].機場 == "曼谷") & (mo["CCITY"].集合 == "驗證集") & (mo["CCITY"].模型 == "迴歸再分級(V1 Ridge+RF平均)")]["準確率"].iloc[0]
b = mn["CCITY"][(mn["CCITY"].機場 == "曼谷蘇凡納布") & (mn["CCITY"].集合 == "驗證集") & (mn["CCITY"].模型 == "迴歸再分級(V1 Ridge+RF平均)")]["準確率"].iloc[0]
rows.append(["曼谷", "曼谷 分類準確率：迴歸再分級", "驗證集", a, b])
T = pd.DataFrame(rows, columns=["項目", "模型", "集合", "舊：1205 曼谷合併", "新：1204 曼谷蘇凡納布"])
wb = openpyxl.load_workbook("第二輪建模結果.xlsx")
ws = wb.create_sheet("13.新舊資料對照")
F = lambda **k: Font(name="Microsoft JhengHei", **k)
ws["A1"] = "新舊資料對照：1205（曼谷＝蘇凡納布＋廊曼）vs 1204 已補齊（曼谷＝蘇凡納布）"; ws["A1"].font = F(bold=True, size=14, color="1F3864")
ws["A2"] = "其他 9 個機場資料完全相同；曼谷 103 年起 116 個月數值下修（約為舊值的 77%–89%）。F 欄為公式：新 − 舊"; ws["A2"].font = F(size=10, color="595959")
hdr = list(T.columns) + ["差異(新−舊)"]
thin = Side(style="thin", color="BFBFBF"); BD = Border(left=thin, right=thin, top=thin, bottom=thin)
for j, h in enumerate(hdr, 1):
    c = ws.cell(4, j, h); c.font = F(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F3864"); c.border = BD; c.alignment = Alignment(horizontal="center", wrap_text=True)
for i, r in enumerate(T.itertuples(index=False), 5):
    for j, v in enumerate(r, 1):
        c = ws.cell(i, j, float(v) if isinstance(v, (float, np.floating)) else v); c.font = F(size=10); c.border = BD
        if j >= 4: c.number_format = "0.000"
    c = ws.cell(i, 6, f"=E{i}-D{i}"); c.number_format = "+0.000;-0.000;0.000"; c.font = F(size=10); c.border = BD
for k, w in zip("ABCDEF", [22, 30, 9, 18, 20, 14]): ws.column_dimensions[k].width = w
ws.sheet_view.showGridLines = False
wb.save("第二輪建模結果.xlsx"); print(T.round(3).to_string())
