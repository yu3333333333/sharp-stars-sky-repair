# SHARP 星空視差修復：兩條外接式後處理路線

本專案研究單張星空照片經 Apple SHARP 轉成新視角影片後，星空因深度估計而產生不自然位移的問題。流程不修改 SHARP 網路或原始 renderer，而是在 SHARP 輸出之後比較兩種修復方式：**Route A 將天空 Gaussian 推到遠場，再交給 SHARP renderer；Route B 將天空視為獨立背景，使用 SAM 2.1 追蹤山稜並依相機旋轉合成。**

目前只以 `stars.JPG` 這一個場景做視覺實驗；結果是可討論的案例研究，不代表已驗證所有星空或風景影像。

## 問題說明：SHARP 將星空估成近景

真實星空相對地景應位於極遠處，但 SHARP 原始輸出的 frame 0 深度視覺化中，天空區域呈現較低的預測深度值，而大部分山景呈現較高值。依 SHARP 使用的 Turbo 色盤，藍色代表較低深度值、紅色代表較高深度值；這與「天空遠、山景近」的場景關係相反，顯示模型在這張照片上的天空幾何估計有問題。這張深度圖是 SHARP 的渲染深度預測，不是真值深度；實際問題也可從原始影片中星空隨相機移動而產生的明顯漂移觀察到。

![原始星空照片與 SHARP frame 0 深度預測](assets/results/sharp_depth_failure.png)

完整深度預測影片：[Original SHARP depth video](assets/results/sharp_depth_original.mp4)。色彩對應方式參照 SHARP 的 [depth visualization code](https://github.com/apple/ml-sharp/blob/main/src/sharp/utils/vis.py)。

## 結果預覽

下方 GIF 將三種結果依相同影格並排，方便直接比較。完整解析度版本可下載：[三路對照 MP4](assets/results/three_way_comparison.mp4)。

![Original SHARP、Route A 20x、Route B SAM 2.1 三路同步比較](assets/results/three_way_comparison.gif)

每段影片皆為 60 幀、30 fps、約 2 秒；Route A 選 20× 作為代表。5×/20×/100× 的多個相機位姿比較圖與 Route B 的山稜追蹤預覽分別列在各路線說明中。

- [Route A：Original SHARP vs 20× far 對照影片](assets/results/route_a_20x_comparison.mp4)
- [Route B：SAM 2.1 星天空合成成果影片](assets/results/route_b_sam2.mp4)
- [Route B：Original SHARP vs SAM 2.1 對照影片](assets/results/route_b_sam2_comparison.mp4)

## 核心想法與流程總覽

```mermaid
flowchart TD
    I[單張星空照片] --> S[官方 SHARP predict / render]
    S --> P[SHARP PLY 與原始新視角影片]
    P --> A1
    P --> B1

    subgraph A[Route A：調整天空深度後重用 SHARP renderer]
      M[輸入照片的已審核天空遮罩] --> A1[天空遮罩對應 Gaussian 網格]
      A1 --> A2[天空中心推至 5× / 20× / 100× 遠場]
      A2 --> A3[輸出修改後 PLY]
      A3 --> A4[官方 SHARP renderer 重生影片]
      A4 --> A5[比較視差與清晰度]
    end

    subgraph B[Route B：天空獨立成背景影像]
      B1[首幀已審核地景遮罩] --> B2[SAM 2.1 沿 SHARP 影片追蹤地景]
      P --> B2
      B2 --> B3[抽取逐幀地景邊界並做時序與局部邊界平滑]
      G[遮除地景的照片] --> GI[GPT 圖像生成補全天空]
      GI --> B4[完整星空底圖]
      B4 --> B5[依 SHARP 相機旋轉投影天空]
      C[SHARP PLY 相機姿態與內參] --> B5
      B3 --> B6[遮罩外保留 SHARP 山景]
      B5 --> B6
      B6 --> B7[逐幀合成結果]
    end
```

## Route A：推遠天空 Gaussian

### 方法

`far_sky_ply.py` 讀取 SHARP PLY、原圖與白色代表天空的 mask。這份 mask 是以提示式 Meta SAM ViT-B 單張分割從原圖產生，再經人工確認山稜邊界；白色地景遮罩保存在 `assets/masks/land_seed_mask.png`，其反相天空遮罩為 `assets/masks/sky_mask.png`。它是預先準備的靜態輸入，不是 Route A 執行時由 SAM 2 逐幀產生的。Route B 也使用這份經確認的首幀遮罩作為 SAM 2.1 video propagation 的 seed；實際跨幀追蹤由專案附帶的 `sam2_video_skyline.py` 完成。以下圖示出遮罩如何用於 GPT 補圖，以及 Route B 追蹤的初始提示。Route A 將遮罩映射到 SHARP Gaussian 網格，再把天空區的 Gaussian 中心沿原視線方向推往遠場；實驗使用 5×、20×、100×。本次設定同時縮放切平面上的 Gaussian footprint，並保留 SHARP 官方 renderer 產生影片。

### 結果與討論

下圖將 SHARP 原始結果與 5×、20×、100× 三種 far-plane 倍率並列，並取多個相機位姿觀察深度調整對視差與細節的影響。推遠後星空的平移視差有減少，但星點與銀河細節在鏡頭移動時變得明顯模糊。倍率掃描顯示改動深度可以改變視差，卻不能同時保持原始 SHARP 的清晰感。因此保留 20× 影片作代表；這條路線不作為最終修復。

![SHARP 原始與 5×、20×、100× 多視角比較](assets/results/route_a_scale_sweep.jpg)

比較影片：[Original SHARP vs Route A 20×](assets/results/route_a_20x_comparison.mp4)。

可能的原因是 SHARP 輸出並非單純的「像素顏色加深度」，而是由位置、三軸尺度、旋轉、顏色與 opacity 等參數共同描述的 3D Gaussian 場景。SHARP 的論文描述模型會共同預測並調整 Gaussian 屬性，再透過可微渲染的新視角影像訓練。事後只把天空中心移遠，即使補償來源視角的 footprint，也會改變 Gaussian 在其他視角的投影大小、形狀、重疊與遮擋順序，造成星點融合或模糊。這是依表示方式推導的合理解釋；本實驗沒有逐一消融所有因素，因此不把模糊歸因於單一機制。

### 執行參考

先依 [Apple SHARP 官方說明](https://github.com/apple/ml-sharp)取得 `stars.ply`，並準備與輸入照片同尺寸的天空遮罩（白色為天空、黑色為地景）。

```bash
python scripts/far_sky_ply.py \
  --input-ply /path/to/stars.ply \
  --image assets/input/stars.JPG \
  --sky-mask assets/masks/sky_mask.png \
  --output-dir output/route_a \
  --far-multipliers 5 20 100 \
  --render
```

Route A 不會執行分割模型；它直接讀取已隨專案提供的 `sky_mask.png`。這份遮罩原先以提示式 Meta SAM ViT-B 單張分割產生，再經人工確認。專案不附單張分割程式或權重；若要套用到其他照片，需先建立並檢查同尺寸的天空遮罩。SHARP PLY 和模型權重不隨專案發佈。

## Route B：SAM 2.1 追蹤山稜，旋轉合成完整星空

### 方法

1. 使用已審核的首幀地景遮罩作為 SAM 2.1 的 mask prompt。SAM 2.1 沿 SHARP 影片傳播地景遮罩；專案附上此階段的完整程式與遮罩輸入。
2. 從追蹤結果抽取逐幀地景邊界，並以連通區域篩選、時序平滑及局部邊界異常清理，降低遮罩在影格間抖動或出現孤立邊界的情形。這些步驟以一般地景邊界追蹤為目標，不針對單一山谷形狀設定規則。
3. 將山景遮除後的照片交給 **GPT 圖像生成/編輯**補成完整星空。輸入與生成結果分別收錄於 `assets/intermediate/gpt_inpainting_input.png` 和 `assets/intermediate/complete_sky_plate.png`。本次紀錄未保留精確 GPT 模型版本與完整提示詞。完整底圖用於遠場天空，避免 SHARP 山景移動後露出原照的第二層山景。

遮罩與補圖素材：首幀地景 seed 由提示式 Meta SAM ViT-B 單張分割起始，再經人工檢視確認；同一份遮罩在 Route A 作為靜態區域輸入，在 Route B 作為 SAM 2.1 的首幀提示。跨影格追蹤由專案附帶的 `sam2_video_skyline.py` 完成。

![原圖、人工確認的靜態地景 seed、GPT 補圖輸入與完整天空底圖](assets/results/route_b_mask_and_fill_steps.jpg)

4. 由 SHARP PLY 匯出的相機旋轉與內參計算天空旋轉 homography：`H = K R_t R_0^T K^-1`。不使用相機平移，因為遠場天空不應有平移視差。
5. 依 SAM 2.1 的逐幀山稜線覆蓋天空；山稜以下保留 SHARP 每幀的原始地景。

### 結果

![SAM 2.1 追蹤影格與合成前後檢視](assets/results/route_b_sam2_samples.jpg)

目前這組結果中，SAM 2.1 將首幀提示延續至後續影格，再以一致的邊界後處理完成合成。適用性仍只在一張星空照片與一段短相機路徑上觀察；其他場景需要重新確認 seed mask、追蹤品質與天空/地景交界。

### 執行參考

SAM 2.1 權重不放入 GitHub。請依 [Meta SAM 2 官方安裝說明](https://github.com/facebookresearch/sam2)安裝套件、下載 `sam2.1_hiera_base_plus.pt`，並確認 CUDA/PyTorch 版本相容。

```bash
python scripts/sam2_video_skyline.py \
  --video assets/results/sharp_original.mp4 \
  --seed-mask assets/masks/land_seed_mask.png \
  --checkpoint /path/to/sam2.1_hiera_base_plus.pt \
  --output output/route_b/skylines.npy \
  --preview output/route_b/skylines_preview.jpg
```

若要重作最終合成，需另備完整星空底圖與從 SHARP PLY 匯出的相機姿態 JSON：

```bash
python scripts/composite_rotating_sky.py \
  --background assets/intermediate/complete_sky_plate.png \
  --video assets/results/sharp_original.mp4 \
  --skylines output/route_b/skylines.npy \
  --camera assets/intermediate/camera_rotations.json \
  --output output/route_b/final.mp4 \
  --comparison output/route_b/comparison.mp4 \
  --samples output/route_b/samples.jpg
```

## 實驗結果整理

| 方法 | 星空視差 | 星空清晰度 | 山景呈現 | 結論 |
|---|---|---|---|---|
| SHARP 原始影片 | 星空隨錯估深度產生明顯位移 | 星點清楚 | SHARP 原生 3D 山景 | 基準結果 |
| Route A：Gaussian 推遠（20×） | 位移減少 | 星空細節變糊 | SHARP renderer 原生輸出 | 保留作討論 |
| Route B：SAM 2.1 + 旋轉天空 | 忽略平移，只隨相機旋轉 | 完整星空底圖清楚 | 逐幀保留 SHARP 山景 | 目前較好的候選結果 |

Route B 使用生成式補圖建立延伸的天空底圖；天空內容可能與輸入照片略有差異。邊界自然度取決於山稜追蹤品質與 feather 寬度，仍需在更多星空、地平線及山稜場景測試。

## 專案結構

```text
stars-sky-repair/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── far_sky_ply.py
│   ├── sam2_video_skyline.py
│   └── composite_rotating_sky.py
└── assets/
    ├── input/stars.JPG
    ├── masks/                 # 人工確認的 land seed 與其天空反相遮罩
    ├── intermediate/          # GPT 補圖輸入/結果、相機姿態與 SAM 2.1 山稜線
    └── results/               # 原始 SHARP、兩路線結果、比較影片與流程圖
```

本專案不包含 SHARP/SAM 2.1 模型權重、SHARP 原始程式碼或 66 MB 的 SHARP PLY。重現推論時需依各官方專案取得相應程式、模型與輸入 PLY。

## 環境需求

- Python 3.10 或更新版本
- Route A：`plyfile`、NumPy、SciPy、Pillow，以及可用的 SHARP `sharp render`
- Route B：PyTorch/CUDA、官方 `sam2`、OpenCV、ImageIO、NumPy、SciPy、Pillow

請先依硬體安裝相容的 PyTorch/CUDA，再安裝其他 Python 依賴：

```bash
pip install -r requirements.txt
```

## 主要參考

- Apple, [SHARP: 3D Gaussian Splatting for Efficient 3D Reconstruction](https://github.com/apple/ml-sharp)（官方程式與論文連結）
- [SHARP 論文](https://arxiv.org/abs/2512.10685)
- Meta, [Segment Anything](https://github.com/facebookresearch/segment-anything)（用於準備本案例的單張初始遮罩）
- Meta, [Segment Anything 2](https://github.com/facebookresearch/sam2)
- [SAM 2 論文](https://arxiv.org/abs/2408.00714)

## 授權與素材

SHARP、SAM 2.1 與其模型權重依各自上游授權條款使用。本專案影片以 SHARP 輸出及使用者提供的 `stars.JPG` 製作；完整星空底圖由 GPT 圖像生成/編輯功能補全。
