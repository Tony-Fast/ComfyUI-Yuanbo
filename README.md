# ComfyUI-Yuanbo — 20+ Cloud AI Video & Image Nodes for ComfyUI

> Run **MiniMax H3, Seedance 2.6, Kling 4.5, Google Veo 3.1, Wan 3.0, GPT Image 2.6, Nano Banana 3, Midjourney V8.2** plus **Cloud 2× Video Upscale & Subtitle Removal** right inside your ComfyUI graph — **zero VRAM bottlenecks, zero foreign credit card, zero forced monthly subscription, 100% auto-refund on failed runs**.

[中文说明](#-中文快速上手) · [English Quickstart](#-installation) · [Live Pricing](https://yuanboai.pro/pricing?ref=github_comfyui) · [Starter Workflow](workflows/ecom_product_to_video.json)

---

## Why ComfyUI Creators Use `ComfyUI-Yuanbo`

- **Mix Local + Cloud Seamlessly**: Generate keyframes locally with Flux/SDXL (or via `YuanboImageGen` at `¥0.02/img`), wire the `IMAGE` tensor directly into `YuanboVideoGen` (`first_frame` / `last_frame` / `ref_image`), and finish with `YuanboVideoTools` 2× upscale — all in one graph.
- **Draft Cheap, Finalize Crisp**: Iterate camera motion on **MiniMax H3 480p (`¥0.015/s`)**, lock the winning take, then switch to 1080p or Seedance 2.6 / Kling 4.5 without changing nodes.
- **100% Auto-Refund on Failure**: If an upstream model fails, credits are refunded automatically and logged cleanly in the ComfyUI console.
- **Zero Vendor Lock-In**: MIT open source; override `base_url` or `YUANBO_BASE_URL` anytime.

---

## 🚀 Installation

### Option 1: Via ComfyUI-Manager / Comfy Registry (Recommended)
Search **`Yuanbo`** in ComfyUI-Manager → Install → Restart ComfyUI.

### Option 2: Manual Git Clone
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Tony-Fast/ComfyUI-Yuanbo.git
cd ComfyUI-Yuanbo
pip install -r requirements.txt
```

### Set Your API Key
Get an API key (`sk-yb-...`) at **[yuanboai.pro/console](https://yuanboai.pro/console?ref=github_comfyui)**, then either:
- Set environment variable `YUANBO_API_KEY=sk-yb-...` (recommended so workflows never leak keys), OR
- Paste it in the optional `api_key` field for local testing.

*(Open-source testers: Star this repo and leave your GitHub handle in our pinned Discussion to claim a **200-credit test voucher**.)*

---

## 🧩 Included Nodes (4 Nodes)

1. **`YuanboAI Image Gen`** (`YuanboImageGen`): GPT Image 2.6 (`¥0.02/img`), Seedream 5.5, Nano Banana 3, Midjourney V8.2 → outputs standard ComfyUI `IMAGE` tensor + URL.
2. **`YuanboAI Video Gen`** (`YuanboVideoGen`): MiniMax H3, Seedance 2.6, Kling 4.5, Veo 3.1, Wan 3.0 with `first_frame` / `last_frame` / `ref_image` tensor auto-upload → outputs local MP4 `video_path` + URL + billing receipt JSON.
3. **`YuanboAI Video Tools`** (`YuanboVideoTools`): 1.5× / 2× cloud super-resolution upscale & hardcoded subtitle cleanup.
4. **`YuanboAI Director Prompt Optimizer`** (`YuanboPromptOptimize`): Turns rough scene notes into model-native director prompts.

---

## 🇨🇳 中文快速上手

1. 装好节点后，直接把仓库里的 [`workflows/ecom_product_to_video.json`](workflows/ecom_product_to_video.json) 拖进 ComfyUI 即可跑通「GPT Image 2.6 出商品首帧 → H3 480p 试错出 6 秒带货片 → 云端 2× 超分」完整闭环。
2. **国内直连免折腾**：中国香港高速节点 + 阿里云香港 OSS 直传，¥10 起充余额永不过期，**生成失败 100% 自动退分**。
3. **诚实说明**：本地显卡充裕且只跑单一开源模型，本地跑更省；需要**多模型快速横向切测、做电商/短剧首尾帧连拍、或者轻薄本/低显存想跑顶尖视频模型**时，这套节点能省大量试错费和配环境时间。

## License

MIT © Yuanbo AI (`https://yuanboai.pro`)
