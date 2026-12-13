# 時間序列基礎模型能否追上本地模型？台灣 PM2.5 零樣本預測

*Can Time Series Foundation Models Close the Gap? Covariate-Informed Zero-Shot PM2.5 Forecasting in Taiwan*

人工智慧導論期末專題。比較零樣本（Zero-shot）時間序列基礎模型（TSFM，Chronos-Bolt／Chronos-2）與各測站自行訓練的模型（XGBoost、LSTM），預測台灣 12 個測站未來 1、6、24 小時的逐時 PM2.5。

**互動式預測瀏覽器：<https://pekkachiu.github.io/pm25-tsfm/>**
選測站、測試年與提前時間，比較各模型的預測曲線、80% 預測區間與誤差。

## 研究問題

- **RQ1**：零樣本 TSFM 能否追上本地訓練的基準模型？微調（Fine-tuning）之後呢？
- **RQ2**：Chronos-2 以情境學習（In-context Learning）加入風場共變數（Covariates），能否降低誤差？當所有模型都拿到同樣的數值天氣預報（NWP）風場時呢？
- **RQ3**：高污染事件與季節轉換（概念漂移，Concept Drift）時，模型表現如何？

## 主要結果

12 站合併的 MAE（μg/m³，越低越好），每個模型每個時距約 10 萬筆預測。測試年 2025 用 2021–2024 訓練；2024 用 2021–2023 訓練，用來檢查結論穩不穩健。

| 模型 | 類型 | 1h | 6h | 24h | 24h（2024） |
|---|---|---:|---:|---:|---:|
| 持續性（Persistence） | 基準 | 2.92 | 5.34 | 6.86 | 7.07 |
| XGBoost | 各站訓練 | 2.71 | 4.51 | 5.70 | 5.95 |
| LSTM | 各站訓練 | 2.73 | 4.52 | 5.81 | 5.98 |
| XGBoost＋NWP | 各站訓練 | 2.70 | 4.42 | 5.41 | 5.63 |
| XGBoost＋鄰站＋NWP | 各站訓練 | 2.62 | 4.31 | 5.39 | 5.62 |
| Chronos-Bolt Small | 零樣本 | 2.87 | 4.79 | 6.02 | 6.39 |
| Chronos-Bolt Base | 零樣本 | 2.84 | 4.84 | 6.16 | 6.41 |
| Chronos-2（只看 PM2.5） | 零樣本 | 2.85 | 4.80 | 6.09 | 6.46 |
| Chronos-2＋過去共變數 | 零樣本 | 2.78 | 4.62 | 5.88 | 6.25 |
| Chronos-2＋NWP 風場 | 零樣本 | 2.80 | 4.60 | 5.70 | 5.92 |
| Chronos-2＋觀測未來風（上界） | 零樣本 | 2.82 | 4.56 | 5.56 | 5.89 |
| Chronos-2 微調＋NWP | 微調 | 2.76 | 4.37 | 5.26 | 5.55 |
| **Chronos-2 微調＋鄰站＋NWP** | 微調 | 2.69 | **4.27** | **5.25** | **5.53** |

1 小時最佳的是 XGBoost＋全部 11 個鄰站（2.61）。完整表格（RMSE、覆蓋率、WQL、超標 F1，以及依空品區、季節、事件分的結果）可以用下方「重現」的指令產生。

![縮小差距階梯圖](figures/gap_ladder_h24.png)

*Chronos-2 每多一步（共變數、NWP、微調、鄰站）和「拿到同樣資訊的 XGBoost」相比的 24 小時 MAE 差距。實心點：DM 檢定顯著（p < 0.05）。*

## 結論

統計檢定都用 Diebold-Mariano 檢定（Newey-West 48 小時，12 站合併），百分比都是 24 小時 MAE 的相對變化。

### RQ1：零樣本 TSFM 能否追上本地訓練模型？

**零樣本不行，微調後可以，但優勢很小，而且只有一年顯著。**

- 零樣本 Chronos-2 比持續性模型好 11.1%（2024：8.5%），但比 XGBoost 差 6.8%（2024：8.6%），12 站全輸，p < 0.001。
- Chronos-Bolt Base 沒有比 Small 好（2025 反而差 2.2%，p = 0.03；2024 無顯著差異），模型變大沒有幫助。
- 微調一個全域 Chronos-2 後，比零樣本版本好 6–8%。微調＋NWP 在 2025 勝 XGBoost＋NWP 2.8%（p = 0.008，12/12 站），在 2024 只勝 1.5%（p = 0.16，10/12 站）。加入鄰站後也一樣：2025 勝 2.6%（p = 0.009），2024 勝 1.6%（p = 0.15）。
- 1 小時：所有模型都很接近（2.6–2.9），持續性也不差；最佳是用鄰站的 XGBoost。

![逐站比較](figures/station_gap_h24.png)

### RQ2：風場共變數能否降低誤差？

**能，但所有模型都拿到同樣資訊時，Chronos-2 的優勢就不見了。**

- 加入過去的共變數（風、共污染物）後，零樣本 Chronos-2 和 XGBoost 的差距由 6.8% 縮小到 3.1%（2024：8.6% → 5.0%）。
- NWP 預報風場（JMA GSM）讓每個模型都變好：XGBoost −5.1%、Chronos-2 −3.0%、LSTM −2.7%（2024：XGBoost、Chronos-2 都約 −5.2%）。所以 NWP 對 XGBoost 的幫助更大，同資訊下 Chronos-2＋NWP 仍落後 XGBoost＋NWP 5.4%（2024：5.0%），兩年 p < 0.001。
- 用觀測到的未來風（不可能事先知道，作為上界）在 2025 比 NWP 再好 2.5%（p < 0.001），2024 則無顯著差異（p = 0.40）。換用 Open-Meteo best_match 和 JMA GSM 沒有顯著差異（p = 0.46）。
- 鄰站 PM2.5 主要幫助短時距：1h／6h 約改善 2–3%，24h 不到 1%。用全部 11 站比最近 3 站好，最近 3 站又比同空品區好。

### RQ3：高污染事件與季節轉換

**誤差跟著季節變化；高污染事件時所有模型都大幅低估，而微調在事件期反而變差。**

- **季節**：誤差在秋冬最高、夏季最低（例如 XGBoost＋NWP 24h：2 月 8.7、6 月 3.3）。所有模型的月誤差曲線幾乎平行，ADWIN 偵測到的變化點也在冬春最多。季節轉換時誤差上升可以被偵測到，但**沒有看到「有共變數的模型恢復較快」**：各模型從誤差上升到下降的中位恢復時間都在 160–224 小時之間（大多是 192 小時），模型之間沒有一致的差異。
- **事件期**（PM2.5 ≥ 30.5 μg/m³，新版 AQI 101 以上）：所有模型 24h MAE 都超過 13，約是平常的兩倍以上，且普遍低估。秋冬事件期最好的是有 NWP 的模型：XGBoost＋NWP 13.43、Chronos-2 零樣本＋NWP 13.61；微調＋NWP 反而是 14.35（加鄰站 13.99），2024 年結果相同。
- **為什麼微調在事件期變差**：微調讓預測整體往下移，平均偏差從零樣本的 +0.19 變成 −1.03。這在 PM2.5 < 15 時修正了高估，MAE 的改善幾乎都來自這裡（貢獻 −0.53）；但高濃度時本來就低估，往下移只會更糟（≥ 30.5 時段變差）。也就是說，整體 MAE 最佳的模型不一定最適合用來發布高污染警報。
- **超標警報**（用 q90 預測發警報）：2025 年 24h 的 F1 只有 0.31–0.38（2024：0.35–0.44），最佳是微調＋鄰站＋NWP（0.38）與 XGBoost＋鄰站＋NWP（0.37）。提前一天的高污染警報仍然很難。

![微調診斷](figures/ft_diagnosis_h24.png)

![月誤差與 ADWIN 變化點](figures/monthly_drift_h24.png)

### 機率預測：預測區間偏窄

24 小時預測中，各模型原始的 80% 預測區間實際只涵蓋 73–77%。用自適應保形推論（ACI）線上校正後，覆蓋率都達到 79–80%，代價是區間變寬約 3–12%。持續性模型套 ACI 後，秋冬只有 0.65，代表區間不能只靠事後校正，模型本身要有好的不確定性估計。

![ACI 校正前後的覆蓋率](figures/aci_coverage_h24.png)

### 總結

1. 零樣本時間序列基礎模型「開箱即用」就比持續性好 10% 左右，但還贏不了每站各自訓練的 XGBoost。
2. 共變數（特別是 NWP 預報風場）是最有效的改進，但它對傳統模型一樣有用，所以不會改變排名。
3. 只有微調後，Chronos-2 才小幅超越 XGBoost，而且這個優勢在第二個測試年不顯著，主要來自低濃度時段；高污染事件反而變差。
4. 實務上：要精準的整體預測可以用微調 Chronos-2；要做高污染警報，零樣本 Chronos-2＋NWP 或 XGBoost＋NWP 更可靠，而且預測區間都需要 ACI 校正。

### 限制

- 只有 12 個測站、兩個測試年；2024 年部分結論不顯著。
- NWP 只用 JMA GSM 的風場，沒有用降雨、邊界層高度等其他氣象變數。
- 微調受限於算力，只試了兩個學習率與 1000 步。

## 資料與實驗設計

- **資料**：環境部環境資料開放平臺 AQX_P_13 逐時測值，2021–2025 年，含 PM2.5、PM10、NO2、O3、風速、風向。
- **測站**：北部、中部、雲嘉南、高屏空品區各 3 站，共 12 站。
- **前處理**：無效值視為缺值；連續缺值 ≤ 3 小時線性內插；風向編碼為 (sin θ, cos θ)。
- **滾動評估**：每小時一個預測起點，context 512 小時，預測 24 步，取第 1、6、24 步。
- **NWP 風場**：Open-Meteo previous-runs 的 JMA GSM，使用有效時間前 24 小時發布的版本，預測起點時已可取得，沒有資訊洩漏。
- **模型**：
  - Persistence
  - XGBoost（多分位數、直接多步）
  - LSTM（pinball loss）
  - Chronos-Bolt Small／Base
  - Chronos-2：單變量、過去共變數、NWP、觀測未來風（oracle 上界）、鄰站
  - 全域微調 Chronos-2
- **評估**：MAE、RMSE、80% 區間覆蓋率、WQL、區間分數、超標（≥ 30.5 μg/m³，AQI 100）的 P/R/F1；並依空品區、季節、事件分析，以 ADWIN 偵測漂移，以 DM 檢定比較模型，以 ACI 校正區間。

## 重現

需要 Python 3.10–3.12 與 [uv](https://docs.astral.sh/uv/)。macOS 上 XGBoost 另需 `brew install libomp`。

```bash
uv sync --extra models
./scripts/test.sh                                   # Python + 網頁 JS 測試

# 下載資料需要環境部開放資料 API 金鑰：放在 .env 的 MOENV_API_KEY（不要提交）
uv run --env-file .env python -m pm25.data.download
uv run python -m pm25.data.build
uv run python -m pm25.data.wind_forecast --model jma_gsm

# 實驗（加 --test-year 2024 跑第二測試年）
uv run python -m pm25.experiment --family baseline|xgboost|lstm|chronos|nwp_xgboost|nwp_torch|finetuned|spatial_xgboost|spatial_chronos
uv run python -m pm25.evaluation.report
uv run python -m pm25.evaluation.analysis
uv run python -m pm25.evaluation.figures

# 更新網頁資料（docs/data）
uv run python -m pm25.web.export
```

Chronos 與 LSTM 較耗時的實驗在 GPU 上執行（`notebooks/` 內的 Colab notebook，`./scripts/build_colab_zip.sh` 打包專案）。macOS 上 torch 與 xgboost 不能在同一個行程執行，所以兩者分開跑。

## 專案結構

```
src/pm25/
  config.py        # 所有實驗常數（測站、時距、門檻、模型設定）
  data/            # 下載、前處理、NWP 風場、鄰站
  models/          # persistence、xgboost、lstm、chronos、微調
  evaluation/      # 滾動評估、指標、報表、DM 檢定、ACI、圖
  web/export.py    # 網頁資料匯出
  experiment.py    # 依實驗組執行滾動評估
figures/           # README 用的關鍵圖（由 pm25.evaluation 產生）
docs/              # GitHub Pages 預測瀏覽器（靜態網頁與資料）
notebooks/         # Colab notebook（GPU 實驗、微調）
tests/             # pytest 與網頁 JS 測試
```

## 資料來源

- 空氣品質：[環境部環境資料開放平臺](https://data.moenv.gov.tw/)（AQX_P_13）
- 預報風場：[Open-Meteo](https://open-meteo.com/)（JMA GSM）
- 地圖：© [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors
