# 桃園機場出境 10 大航點旅客預測

以交通部民用航空局《民航統計月報》表 33-1（桃園機場定期航班出境載客人數，民國 100/1～115/10）預測下月各航點人數與 A～D 等級的監督式學習專題。

## 結構
- `public/`　網站（純靜態，直接開 `index.html` 即可瀏覽）
- `model/`　建模程式：`model_v2.py`（建模與測試）、`export_web.py`（產生 `public/data.js`）
- `data/`　原始資料（旅客人數、假期日曆）

## 重新產生網站資料
    pip install -r model/requirements.txt
    python model/export_web.py

## 部署到 Vercel
匯入此儲存庫即可，設定已寫在 `vercel.json`（輸出目錄 `public`，不需建置）。

## 隱藏某張圖
修改 `public/config.js`，將對應項目改為 `false`。

## 資料來源
- 旅客人數：交通部民用航空局《民航統計月報》
- 假期：python-holidays 套件、行政院人事行政總處辦公日曆表、中央選舉委員會公告

## 限制
學習專題，預測僅供參考；模型無法預測疫情、天災等突發事件。
