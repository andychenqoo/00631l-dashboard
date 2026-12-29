# 00631L 動態對數回歸儀表板（GitHub Pages + Actions 版）

這套專案可以免費託管在 **GitHub Pages**，並由 **GitHub Actions** 於每個台股交易日 **09:20、盤中每小時（10:00–13:00）、13:50、21:30（台灣時間）** 自動抓取 `00631L.TW` 還原日線、重算雙模式 OLS 對數線性回歸 5 軌道，以及更新籌碼、情緒與 5 大總經維度指標。

## 5 分鐘上線步驟（免裝 Git、免寫指令）

1. **建立倉庫（Repository）**
   - 登入 GitHub，點右上角 **+** → **New repository**。
   - Repository name 填入 `00631l-dashboard`（或其他你喜歡的名稱）。
   - 選擇 **Public**（免費版 GitHub Pages 僅支援 Public），勾選 **Add a README file** 後按 **Create repository**。

2. **上傳壓縮包內的檔案**
   - 先將 `00631l-dashboard.zip` 解壓縮。
   - 進入剛建好的倉庫頁面，點 **Add file** → **Upload files**。
   - 把解壓縮後的 `index.html`、`requirements.txt`、`scripts/`、`data/`、`.github/`（**注意：`.github` 是隱藏資料夾**，在 Mac 按 `Cmd + Shift + .` 可顯示；或在 Windows 檔案總管開啟「顯示隱藏的項目」）整包拖進去，按 **Commit changes**。
   - 如果網頁上傳不小心漏掉 `.github` 資料夾，也可以直接在倉庫點 **Add file** → **Create new file**，檔名輸入 `.github/workflows/daily_update.yml`，把內容貼上去儲存即可。

3. **開啟 Actions 自動更新權限**
   - 點上方 **Settings** → 左側 **Actions** → **General**。
   - 拉到最下方 **Workflow permissions**，選取 **Read and write permissions**，按 **Save**。

4. **開啟 GitHub Pages 網站**
   - 點上方 **Settings** → 左側 **Pages**。
   - **Branch** 選擇 `main`（資料夾選 `/ (root)`），按 **Save**。
   - 等待約 1 分鐘後，同一頁面就會出現你的固定網址：
     `https://你的帳號.github.io/00631l-dashboard/`

5. **手動跑第一次更新（立即取得完整 2022-11-30 至今的真實回歸線）**
   - 點上方 **Actions** → 左側 **每日更新 00631L 對數回歸數據** → 右側 **Run workflow** 按鈕。
   - 等約 30～60 秒亮綠勾後，重新整理你的 GitHub Pages 網址就完成上線！

## 專案結構

- `index.html`：ECharts 互動式儀表板（支援 6 個月／1 年／2 年／全部縮放、對數／線性座標切換、淺色／深色模式、本機部位損益試算）。
- `scripts/update_data.py`：自動抓取還原日線並重算 OLS 對數線性回歸（內建大比例分割斷層防護）。
- `.github/workflows/daily_update.yml`：台灣時間週一至週五 09:20、10:00–13:00 每小時、13:50、21:30 自動執行更新並推送 `data/*.json`。
- `data/latest.json`、`data/history.json`：前端讀取的最新指標與完整歷史序列。
