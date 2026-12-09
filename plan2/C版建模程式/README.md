# 第二輪建模程式（1204 已補齊資料版）

資料：11511監督式學習專案資料處理調整內容1204_已補齊.xlsx（曼谷＝蘇凡納布單一機場）
＋ 11地假期辦公日曆與選舉日_2011-2026.xlsx，兩個檔案放在本資料夾。

安裝：pip install pandas numpy scipy scikit-learn xgboost statsmodels prophet openpyxl joblib matplotlib pillow

| 步驟 | 指令 | 內容 | 約略時間 |
|---|---|---|---|
| 1 | python ml_models.py | 任務一、二：機器學習模型＋特徵篩選 | 8 分鐘 |
| 2 | python ts_models.py | 任務一、二：SARIMA／SARIMAX、Prophet | 8 分鐘 |
| 3 | python classify.py | 任務三：ABCD 分類 | 2 分鐘 |
| 4 | python build_excel.py | 產出「第二輪建模結果.xlsx」 | 1 分鐘 |
| 5 | python metrics_full.py | 完整評分（R²、MASE、常態檢定、Kappa、MCC、AUC…） | 1 分鐘 |
| 6 | python charts.py | 27 張圖到 charts/（需中文字型） | 1 分鐘 |
| 7 | python build_report.py | 產出「第二輪_評分與圖表分析.xlsx」 | 1 分鐘 |

compare_old_new.py 需要舊版（1205）結果才能執行，一般重跑不需要。
切分：訓練 100/01–106/12、測試 107/01–109/01、驗證 112/04–115/10；109/02–112/03 疫情期不作樣本。
