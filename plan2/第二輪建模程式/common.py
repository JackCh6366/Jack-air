"""共用：資料讀取、假日特徵、資料切分、評估函式
桃園機場 10 航點月出境旅客量 — 監督式學習專題（第二輪）
"""
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ---------- 檔案路徑（依實際位置修改） ----------
PATH_DATA = "11511監督式學習專案資料處理調整內容1205_曼谷合併.xlsx"   # 1205 曼谷合併
PATH_HOL = "11地假期辦公日曆與選舉日_2011-2026.xlsx"            # 假期辦公日曆與選舉日

CITY_LOC = {  # 1205 欄名 -> 假期檔「地點」
    "香港": "香港", "東京成田": "東京成田・大阪關西", "大阪關西": "東京成田・大阪關西",
    "首爾仁川": "首爾仁川", "曼谷": "曼谷蘇凡納布", "新加坡": "新加坡", "上海浦東": "上海浦東",
    "胡志明市": "胡志明市", "馬尼拉": "馬尼拉", "吉隆坡": "吉隆坡",
}
CITIES = list(CITY_LOC)

def ym(roc_year, month):
    """民國年月 -> 連續月序 t"""
    return (roc_year + 1911) * 12 + month - 1

def t2roc(t):
    return f"{t // 12 - 1911}/{t % 12 + 1:02d}"

# ---------- 期間 ----------
T_START = ym(100, 1)
TRAIN = (ym(100, 1), ym(106, 12))
TEST = (ym(107, 1), ym(109, 1))
COVID = (ym(109, 2), ym(112, 3))       # 捨棄（不當樣本），但 112/01–03 可作為輸入
VALID = (ym(112, 4), ym(115, 10))
VALID_A = (ym(112, 4), ym(113, 3))     # 驗證前段（去年同期落在疫情）
VALID_B = (ym(113, 4), ym(115, 10))    # 驗證後段
FCST = ym(115, 11)

def in_rng(t, r):
    return (t >= r[0]) & (t <= r[1])

GRADE_TH = [50000, 100000, 200000]
def grade(v):
    return "A" if v >= 200000 else "B" if v >= 100000 else "C" if v >= 50000 else "D"
GRADES = ["D", "C", "B", "A"]          # 序位 0..3

# ---------- 旅客資料 ----------
def load_traffic():
    df = pd.read_excel(PATH_DATA)
    L = df.melt(id_vars=["年度", "月份"], var_name="city", value_name="y")
    L["t"] = ym(L["年度"], L["月份"])
    L = L.sort_values(["city", "t"]).reset_index(drop=True)
    return L

# ---------- 假日特徵 ----------
CNY_PAT = "春節|農曆除夕|農曆新年|農曆年初|農曆正月|農曆臘月|설날|小年夜"
HOLI_TYPES = ["放假", "補假", "調整放假", "放假（選舉）"]

def holiday_features():
    """回傳 (t, city) 層級的假日特徵表，涵蓋 2011/01–2026/12"""
    h = pd.read_excel(PATH_HOL, sheet_name="假期總表")
    h["t"] = h["日期"].dt.year * 12 + h["日期"].dt.month - 1
    h["wkday"] = h["日期"].dt.weekday < 5
    cal = pd.read_excel(PATH_HOL, sheet_name="台灣辦公日曆", header=None)
    s = cal.index[cal[0].astype(str) == "日期"][0]
    cal = cal.iloc[s + 1:, :7]
    cal.columns = ["日期", "西元年", "民國年", "星期", "狀態", "類型", "假期名稱"]
    cal = cal[pd.to_datetime(cal["日期"], errors="coerce").notna()].copy()
    cal["日期"] = pd.to_datetime(cal["日期"])
    cal = cal.sort_values("日期").reset_index(drop=True)
    cal["off"] = (cal["狀態"] == "放假").astype(int)
    cal["t"] = cal["日期"].dt.year * 12 + cal["日期"].dt.month - 1
    # 連假：連續放假 >=3 天
    run_id = (cal["off"] != cal["off"].shift()).cumsum()
    run_len = cal.groupby(run_id)["off"].transform("size")
    cal["in_long"] = ((cal["off"] == 1) & (run_len >= 3)).astype(int)
    cal["run_len"] = np.where(cal["off"] == 1, run_len, 0)
    cal["makeup"] = ((cal["狀態"] == "上班") & (cal["日期"].dt.weekday >= 5)).astype(int)
    cal["nat"] = ((cal["off"] == 1) & (cal["類型"].astype(str) != "週末")).astype(int)
    tw = cal.groupby("t").agg(tw_hol=("nat", "sum"), tw_off=("off", "sum"),
                              tw_long=("in_long", "sum"), tw_maxrun=("run_len", "max"),
                              tw_makeup=("makeup", "sum"))
    twh = h[h["地點"] == "台灣"]
    tw["tw_cny"] = twh[twh["假期名稱（中文）"].str.contains(CNY_PAT)].groupby("t").size().reindex(tw.index).fillna(0).gt(0).astype(int)
    el = pd.read_excel(PATH_HOL, sheet_name="選舉日")
    el["t"] = el["日期"].dt.year * 12 + el["日期"].dt.month - 1
    tw["tw_elec"] = el[el["地點"] == "台灣"].groupby("t").size().reindex(tw.index).fillna(0).gt(0).astype(int)

    rows = []
    for city, loc in CITY_LOC.items():
        d = h[(h["地點"] == loc) & h["類型"].isin(HOLI_TYPES)]
        hol = d[d["wkday"]].drop_duplicates("日期").groupby("t").size()
        cny = d[d["假期名稱（中文）"].str.contains(CNY_PAT)].groupby("t").size().gt(0).astype(int)
        ele = d[d["類型"] == "放假（選舉）"].groupby("t").size().gt(0).astype(int)
        f = pd.DataFrame(index=tw.index)
        f["d_hol"] = hol.reindex(f.index).fillna(0)
        f["d_cny"] = cny.reindex(f.index).fillna(0)
        f["d_elec"] = ele.reindex(f.index).fillna(0)
        f = f.join(tw)
        f["city"] = city
        rows.append(f.reset_index())
    F = pd.concat(rows, ignore_index=True)
    F = F.sort_values(["city", "t"])
    for c in ["tw_hol", "tw_long", "tw_maxrun", "tw_cny", "d_hol", "d_cny"]:
        F[c + "_d12"] = F[c] - F.groupby("city")[c].shift(12)   # 與去年同月差
    return F

HOL_GROUPS = {
    "G1 台灣國定假日天數": ["tw_hol", "tw_off"],
    "G2 台灣連假": ["tw_long", "tw_maxrun"],
    "G3 台灣補班": ["tw_makeup"],
    "G4 春節(台灣+目的地)": ["tw_cny", "d_cny"],
    "G5 目的地假日天數": ["d_hol"],
    "G6 選舉(台灣投票日+目的地選舉放假)": ["tw_elec", "d_elec"],
    "G7 假日年差(今年−去年同月)": ["tw_hol_d12", "tw_long_d12", "tw_maxrun_d12", "tw_cny_d12", "d_hol_d12", "d_cny_d12"],
}

# ---------- 建立樣本表 ----------
def build_panel():
    L = load_traffic()
    # 補上 115/11 預測列
    add = pd.DataFrame({"city": CITIES, "t": FCST, "y": np.nan})
    add["年度"], add["月份"] = 115, 11
    L = pd.concat([L, add], ignore_index=True).sort_values(["city", "t"]).reset_index(drop=True)
    L["ly"] = np.log(L["y"].clip(lower=100))
    g = L.groupby("city")["ly"]
    for k in [1, 2, 3, 12, 13]:
        L[f"l{k}"] = g.shift(k)
    L["tgt"] = L["ly"] - L["l1"]               # 目標：log(本月/上月)
    L["f_mom1"] = L["l1"] - L["l2"]
    L["f_mom2"] = L["l2"] - L["l3"]
    # 季節步長（去年同期 本月/上月）；若去年同期落在疫情，改用 108 年同月
    ly_map = L.set_index(["city", "t"])["ly"]
    def seas_step(row):
        t = row.t - 12
        while in_rng(t, COVID) or in_rng(t - 1, COVID):
            t -= 12
        try:
            return ly_map[(row.city, t)] - ly_map[(row.city, t - 1)]
        except KeyError:
            return np.nan
    L["s_lagstep"] = L.apply(seas_step, axis=1)
    F = holiday_features()
    L = L.merge(F, on=["city", "t"], how="left")
    L["月份"] = L["t"] % 12 + 1
    L["is_covid"] = in_rng(L["t"], COVID)
    L["set"] = np.select([in_rng(L.t, TRAIN), in_rng(L.t, TEST), in_rng(L.t, VALID), L.t == FCST],
                         ["train", "test", "valid", "fcst"], "drop")
    L.loc[L["is_covid"], "set"] = "drop"
    L["grade"] = L["y"].apply(lambda v: grade(v) if pd.notna(v) else None)
    L["g_prev"] = L.groupby("city")["y"].shift(1).apply(lambda v: grade(v) if pd.notna(v) else None)
    return L

# ---------- 評估 ----------
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y > 0
    y, p = y[m], p[m]
    return {"MAPE": np.mean(np.abs(y - p) / y) * 100,
            "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "MAE": np.mean(np.abs(y - p))}
