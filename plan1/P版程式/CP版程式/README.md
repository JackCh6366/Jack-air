# README.md

## 檔案清單與用途

| 檔案 | 用途 |
|---|---|
| `common.py` | 路徑、資料切分、共用指標與工具函式 |
| `features.py` | 讀取資料、建立所有特徵、輸出特徵表 |
| `models.py` | 建立 ETS、SARIMAX、Ridge、RandomForest、平均模型、多步預測 |
| `classify.py` | 任務二等級分類（A/B/C/D） |
| `report.py` | 彙整所有結果並輸出建模結果_v3.xlsx |
| `README.md` | 執行說明 |

## 需要的套件

```bash
pip install pandas numpy statsmodels scikit-learn openpyxl joblib
```

## 執行順序

```bash
python features.py
python models.py
python classify.py
python report.py
```

| 步驟 | 大約時間 |
|---|---|
| features.py | 約 10–30 秒 |
| models.py | 約 4–5 分鐘 |
| classify.py | 約 15 秒 |
| report.py | 約 10–30 秒 |

## 資料檔案

程式使用的資料檔是拼音檔名：

- `11511Jian-Du-Shi-Xue-Xi-Zhuan-An-Zi-Liao-Chu-Li-Diao-Zheng-Nei-Rong-1204_Yi-Bu-Qi.xlsx`
- `11Di-Jia-Qi-Ban-Gong-Ri-Li-Yu-Xuan-Ju-Ri-_2011-2026.xlsx`

如果你手上的是中文檔名：

- `11511監督式學習專案資料處理調整內容1204_已補齊.xlsx`
- `11地假期辦公日曆與選舉日_2011-2026.xlsx`

請複製一份並改成拼音檔名，或修改 `common.py` 的 `DATA_XLSX`、`CAL_XLSX`。

## 輸出檔案

| 檔案 | 說明 |
|---|---|
| `output_v3/特徵表_v3.xlsx` | 所有特徵 |
| `output_v3/models_output.pkl` | 模型預測、係數、重要度、115/11 預測 |
| `output_v3/classify_output.pkl` | 分類結果、混淆矩陣、115/11 分類預測 |
| `output_v3/建模結果_v3.xlsx` | 最終報告 |

## 主要假設與限制

- ETS 疫情期用 2019 年值填補。
- SARIMAX 疫情期設為缺值。
- 版本 B 是即時估計，115/11 預測時為空值。
- 驗證期起點 2023/03，另一版本 2023/04 的差異已分開列出。
- 颱風特徵保留但不放入任何模型。
