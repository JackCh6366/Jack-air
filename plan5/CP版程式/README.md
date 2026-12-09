# README.md

## 檔案清單與用途

| 檔案 | 用途 |
|---|---|
| `common.py` | 路徑、資料切分、共用指標與工具函式 |
| `features.py` | 讀取資料、建立所有特徵、輸出特徵表 |
| `models.py` | 建立 ETS、SARIMAX、Ridge、RandomForest、平均模型、多步預測 |
| `classify.py` | 任務二等級分類（A/B/C/D） |
| `report.py` | 彙整所有結果並輸出建模結果_v3.xlsx（含給講解者的 0.一頁結論～4.名詞對照 5 張工作表） |
| `charts.py` | 產生 23 張圖檔（資料探索、迴歸、分類、115/11 預測） |
| `chart_report.py` | 產生圖表與解釋說明 PDF（技術附錄，說明中的數字由程式計算） |
| `charts_public.py` | 產生給一般大眾看的 12 張圖（P03–P14）與 public_numbers.json |
| `report_public.py` | 產生展示版 PDF（17 頁，橫式 A4，每頁含「怎麼看這張圖」與「講解小抄」） |
| `report_backup.py` | 更新前的 report.py 備份（不需執行） |
| `README.md` | 執行說明 |

## 需要的套件

```bash
pip install pandas numpy scipy statsmodels scikit-learn openpyxl joblib matplotlib
```

## 執行順序

```bash
python features.py
python models.py
python classify.py
python report.py
python charts.py
python chart_report.py
python charts_public.py   # 需要先跑完 report.py
python report_public.py   # 需要先跑完 report.py 與 charts_public.py
```

| 步驟 | 大約時間 |
|---|---|
| features.py | 約 10–30 秒 |
| models.py | 約 4–5 分鐘 |
| classify.py | 約 15 秒 |
| report.py | 約 10–30 秒 |
| charts.py | 約 10–30 秒 |
| chart_report.py | 約 10–30 秒 |
| charts_public.py | 約 10–30 秒 |
| report_public.py | 約 10 秒 |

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
| `output_v3/charts/` | 23 張 PNG 圖檔 |
| `output_v3/圖表與解釋說明_v3.pdf` | 圖表與解釋說明 PDF（技術附錄） |
| `output_v3/charts_public/` | 大眾版 12 張 PNG 與 public_numbers.json |
| `output_v3/展示版_旅客量預測.pdf` | 展示版 PDF（給一般大眾） |

## 主要假設與限制

- ETS 疫情期用 2019 年值填補。
- SARIMAX 疫情期設為缺值。
- 版本 B 是即時估計，115/11 預測時為空值。
- 驗證期起點 2023/03，另一版本 2023/04 的差異已分開列出。
- 颱風特徵保留但不放入任何模型。
- 大眾版（Excel 講解工作表、展示版圖表與 PDF）的疫情後指標一律以 2023/04 起計算。
- report_public.py 的名詞對照頁標題（「名詞對照表」）為 Claude 補上的一行，其餘程式由 Perplexity 撰寫。
