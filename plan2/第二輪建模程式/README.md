# 第二輪建模程式（桃園機場 10 航點月出境旅客量）

## 準備
1. 把以下兩個 Excel 放在本資料夾（檔名要一致，或修改 common.py 開頭的路徑）：
   - 11511監督式學習專案資料處理調整內容1205_曼谷合併.xlsx
   - 11地假期辦公日曆與選舉日_2011-2026.xlsx
2. 安裝套件（Python 3.12 以上）：
   pip install pandas numpy scikit-learn xgboost statsmodels prophet openpyxl joblib

## 執行順序
| 步驟 | 指令 | 內容 | 約略時間 |
|---|---|---|---|
| 1 | python ml_models.py | 任務一、二：線性迴歸、Ridge、ElasticNet、隨機森林、HistGB、XGBoost＋特徵篩選 | 5 分鐘 |
| 2 | python ts_models.py | 任務一、二：SARIMA／SARIMAX、Prophet | 10 分鐘 |
| 3 | python classify.py | 任務三：ABCD 分類 | 1 分鐘 |
| 4 | python build_excel.py | 產出「第二輪建模結果.xlsx」 | 1 分鐘 |

## 檔案說明
- common.py：資料讀取、假日特徵、資料切分、評估函式
- ml_models.py：機器學習模型與特徵篩選（版本1建議、版本2指定）
- ts_models.py：時間序列模型
- classify.py：分類模型
- collect.py：整合結果
- build_excel.py：輸出 Excel

## 資料切分
- 訓練 100/01–106/12、測試 107/01–109/01、驗證 112/04–115/10
- 109/02–112/03 疫情期不作為樣本；112/01–03 實際值只作為「上月」輸入
- 隨機種子固定為 42，重跑結果應一致（Prophet、SARIMA 最佳化可能有極小差異）

## 評分與圖表（第二階段）
| 步驟 | 指令 | 內容 |
|---|---|---|
| 5 | python metrics_full.py | R²、MASE、方向正確率、殘差常態檢定、分類 Kappa／MCC／AUC 等完整評分 |
| 6 | python charts.py | 產出 27 張分析圖到 charts/ 資料夾（需要 matplotlib 與中文字型，如 Noto Sans CJK TC 或微軟正黑體） |
| 7 | python build_report.py | 產出「第二輪_評分與圖表分析.xlsx」 |

※ classify.py 已更新為同時儲存分類機率（AUC 需要），請在步驟 3 使用新版。
