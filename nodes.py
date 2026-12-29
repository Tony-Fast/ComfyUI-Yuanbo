"""Yuanbo AI Multimodal Video & Image Custom Nodes for ComfyUI.

Zero vendor lock-in: set `base_url` or `YUANBO_BASE_URL` to any compatible gateway.
API keys are always read from node input or `YUANBO_API_KEY` env var (never hardcoded).
"""

from __future__ import annotations

import io
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

try:
    import torch
except ImportError:  # Allows lightweight unit testing without torch
    torch = None

try:
    import folder_paths
except ImportError:
    folder_paths = None

DEFAULT_BASE_URL = "https://yuanboai.pro"

VIDEO_MODELS = [
    "h3",
    "seedance-2.6",
    "kling-4.5",
    "veo-3.1",
    "wan-3",
    "h3-prism",
    "h3-flex",
    "muse-2",
    "magi-2",
    "pixverse-7",
    "grok-1.5",
]

IMAGE_MODELS = [
    "gpt-img-2.6",
    "gpt-img-2.5",
    "seedream-5.5",
    "banana-3",
    "muse-img",
    "grok-img-2.0",
    "mj-v8.2",
]


def _resolve_api_key(explicit_key: str) -> str:
    key = (explicit_key or os.environ.get("YUANBO_API_KEY") or os.environ.get("API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "Missing Yuanbo API Key. Set YUANBO_API_KEY env var or paste sk-yb-... from https://yuanboai.pro/console"
        )
    return key


def _resolve_base_url(explicit_url: str) -> str:
    url = (explicit_url or os.environ.get("YUANBO_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    return url or DEFAULT_BASE_URL


def _output_dir() -> Path:
    if folder_paths is not None:
        base = Path(folder_paths.get_output_directory())
    else:
        base = Path(os.environ.get("YUANBO_OUTPUT_DIR", "./output"))
    target = base / "yuanbo"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _pil_to_comfy_tensor(img: Image.Image) -> Any:
    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
    arr = arr[None, ...]  # [1, H, W, 3]
    if torch is not None:
        return torch.from_numpy(arr)
    return arr


def _comfy_tensor_to_png_bytes(tensor: Any) -> bytes:
    if torch is not None and isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor)
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class YuanboApiHelper:
    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL, opener: Any = None):
        self.api_key = _resolve_api_key(api_key)
        self.base_url = _resolve_base_url(base_url)
        self.opener = opener or urllib.request.urlopen

    def _headers(self, idempotency_key: Optional[str] = None) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "ComfyUI-Yuanbo/1.0.0",
        }
        if idempotency_key:
            h["Idempotency-Key"] = idempotency_key
        return h

    def _http_call(self, method: str, url: str, headers: dict[str, str], data: Optional[bytes] = None, timeout: int = 120) -> tuple[int, bytes]:
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self.opener(req, timeout=timeout) as resp:
                return int(getattr(resp, "status", 200)), resp.read()
        except urllib.error.HTTPError as e:
            return int(e.code), e.read()

    def request_json(self, method: str, endpoint: str, payload: Optional[dict[str, Any]] = None, idempotency: bool = False) -> dict[str, Any]:
        headers = self._headers(str(uuid.uuid4()) if idempotency else None)
        body_bytes = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body_bytes = json.dumps(payload).encode("utf-8")
        status, raw = self._http_call(method, f"{self.base_url}{endpoint}", headers, data=body_bytes, timeout=120)
        text = raw.decode("utf-8", errors="replace")
        try:
            data = json.loads(text) if text else {}
        except ValueError:
            data = {"raw": text}
        if status < 200 or status >= 300:
            msg = data.get("error", {}).get("message") if isinstance(data.get("error"), dict) else data.get("message")
            raise RuntimeError(f"Yuanbo API HTTP {status}: {msg or text[:300]}")
        return data

    def upload_bytes(self, content: bytes, filename: str, mime_type: str) -> str:
        presign = self.request_json(
            "POST",
            "/api/v1/assets/presign",
            {"filename": filename, "mime_type": mime_type, "size_bytes": len(content)},
        )
        upload_url = presign.get("upload_url") or presign.get("uploadUrl") or presign.get("url")
        put_headers = dict(presign.get("headers") or {})
        put_headers["Content-Type"] = mime_type
        put_status, _ = self._http_call("PUT", upload_url, put_headers, data=content, timeout=180)
        if put_status < 200 or put_status >= 300:
            raise RuntimeError(f"Direct OSS upload failed: HTTP {put_status}")

        confirm_token = presign.get("confirm_token") or presign.get("confirmToken")
        confirmed = self.request_json("POST", "/api/v1/assets/confirm", {"confirm_token": confirm_token})
        asset_id = confirmed.get("asset_id") or confirmed.get("id")
        if not asset_id:
            raise RuntimeError(f"Asset confirm succeeded without asset_id: {confirmed}")
        return str(asset_id)

    def fetch_bytes(self, url: str, timeout: int = 180) -> bytes:
        status, raw = self._http_call("GET", url, {"User-Agent": "ComfyUI-Yuanbo/1.0.0"}, timeout=timeout)
        if status < 200 or status >= 300:
            raise RuntimeError(f"Download failed HTTP {status} for {url}")
        return raw

    def poll_task(self, task_id: str, poll_interval_sec: float = 4.0, timeout_sec: int = 360) -> dict[str, Any]:
        deadline = time.time() + timeout_sec
        while True:
            task = self.request_json("GET", f"/api/v1/tasks/{task_id}")
            status = str(task.get("status", "")).lower()
            if status == "succeeded":
                return task
            if status in ("failed", "refunded"):
                err_msg = task.get("error_message") or task.get("error_code") or "Upstream generation failed"
                raise RuntimeError(
                    f"Task {task_id} {status} (credits 100% auto-refunded): {err_msg}"
                )
            if time.time() >= deadline:
                raise TimeoutError(f"Task {task_id} timed out after {timeout_sec}s (last status={status})")
            time.sleep(poll_interval_sec)

    def download_file(self, url: str, suffix: str = ".mp4") -> str:
        content = self.fetch_bytes(url, timeout=180)
        out_path = _output_dir() / f"yuanbo_{int(time.time())}_{uuid.uuid4().hex[:8]}{suffix}"
        out_path.write_bytes(content)
        return str(out_path)


class YuanboImageGen:
    CATEGORY = "YuanboAI"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "image_url")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "Studio product photo of a frosted glass perfume bottle on dark volcanic rock, warm rim lighting"}),
                "model": (IMAGE_MODELS, {"default": "gpt-img-2.6"}),
                "aspect_ratio": (["1:1", "9:16", "16:9", "3:4", "4:3"], {"default": "9:16"}),
                "resolution": (["1k", "2k", "4k"], {"default": "1k"}),
            },
            "optional": {
                "ref_image": ("IMAGE",),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL, "multiline": False}),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        aspect_ratio: str,
        resolution: str,
        ref_image: Any = None,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
    ):
        helper = YuanboApiHelper(api_key=api_key, base_url=base_url)
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "response_format": "url",
            "async": False,
        }
        if ref_image is not None:
            asset_id = helper.upload_bytes(_comfy_tensor_to_png_bytes(ref_image), "ref.png", "image/png")
            payload["ref_image_asset_ids"] = [asset_id]

        res = helper.request_json("POST", "/v1/images/generations", payload, idempotency=True)
        image_url = ""
        if isinstance(res.get("data"), list) and res["data"]:
            image_url = res["data"][0].get("url", "")
        if not image_url:
            image_url = res.get("image_url") or res.get("output_url") or ""
        if not image_url:
            raise RuntimeError(f"No image URL returned from gateway: {json.dumps(res, ensure_ascii=False)[:300]}")

        img_bytes = helper.fetch_bytes(image_url, timeout=120)
        pil_img = Image.open(io.BytesIO(img_bytes))
        return (_pil_to_comfy_tensor(pil_img), image_url)


class YuanboVideoGen:
    CATEGORY = "YuanboAI"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_path", "video_url", "receipt_json")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "35mm macro orbit shot around the product with subtle water ripples and warm golden side light"}),
                "model": (VIDEO_MODELS, {"default": "h3"}),
                "resolution": (["480p", "720p", "768p", "960p", "1080p"], {"default": "480p"}),
                "duration_sec": ("INT", {"default": 6, "min": 4, "max": 30, "step": 1}),
                "aspect_ratio": (["9:16", "16:9", "1:1", "3:4", "4:3", "21:9"], {"default": "9:16"}),
                "generate_audio": ("BOOLEAN", {"default": True}),
                "optimize_prompt": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "ref_image": ("IMAGE",),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL, "multiline": False}),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        resolution: str,
        duration_sec: int,
        aspect_ratio: str,
        generate_audio: bool,
        optimize_prompt: bool,
        first_frame: Any = None,
        last_frame: Any = None,
        ref_image: Any = None,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
    ):
        helper = YuanboApiHelper(api_key=api_key, base_url=base_url)
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "resolution": resolution,
            "duration_sec": int(duration_sec),
            "aspect_ratio": aspect_ratio,
            "generate_audio": bool(generate_audio),
            "optimize_prompt": bool(optimize_prompt),
        }
        if first_frame is not None:
            payload["first_frame_asset_id"] = helper.upload_bytes(
                _comfy_tensor_to_png_bytes(first_frame), "first_frame.png", "image/png"
            )
        if last_frame is not None:
            payload["last_frame_asset_id"] = helper.upload_bytes(
                _comfy_tensor_to_png_bytes(last_frame), "last_frame.png", "image/png"
            )
        if ref_image is not None:
            payload["ref_image_asset_ids"] = [
                helper.upload_bytes(_comfy_tensor_to_png_bytes(ref_image), "ref_image.png", "image/png")
            ]

        created = helper.request_json("POST", "/api/v1/videos", payload, idempotency=True)
        task_id = created.get("id")
        if not task_id:
            raise RuntimeError(f"Video creation failed without task id: {created}")

        done = helper.poll_task(str(task_id))
        video_url = done.get("video_url") or done.get("output_url") or ""
        if not video_url:
            raise RuntimeError(f"Task {task_id} succeeded without video_url: {done}")
        local_path = helper.download_file(video_url, suffix=".mp4")
        receipt = {
            "task_id": task_id,
            "model": done.get("model", model),
            "credits_charged": done.get("credits_charged"),
            "auto_routed": done.get("auto_routed", False),
            "video_url": video_url,
            "video_path": local_path,
        }
        return (local_path, video_url, json.dumps(receipt, ensure_ascii=False, indent=2))


class YuanboVideoTools:
    CATEGORY = "YuanboAI"
    FUNCTION = "process"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "video_url")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["upscale_2x", "upscale_1.5x", "remove_subtitles"], {"default": "upscale_2x"}),
                "video_input": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL, "multiline": False}),
            },
        }

    def process(self, mode: str, video_input: str, api_key: str = "", base_url: str = DEFAULT_BASE_URL):
        helper = YuanboApiHelper(api_key=api_key, base_url=base_url)
        src = video_input.strip()
        if not src:
            raise ValueError("video_input must be a local MP4 path or a public https:// URL")

        body: dict[str, Any] = {}
        if src.startswith(("http://", "https://")):
            body["video_url"] = src
        else:
            p = Path(src)
            if not p.is_file():
                raise FileNotFoundError(f"Local video file not found: {src}")
            mime = mimetypes.guess_type(p.name)[0] or "video/mp4"
            body["asset_id"] = helper.upload_bytes(p.read_bytes(), p.name, mime)

        if mode.startswith("upscale_"):
            body["scale"] = 2 if mode == "upscale_2x" else 1.5
            endpoint = "/api/v1/videos/upscale"
        else:
            body["operation"] = "remove_subtitles"
            endpoint = "/api/v1/videos/cleanup"

        created = helper.request_json("POST", endpoint, body, idempotency=True)
        done = helper.poll_task(str(created["id"]))
        video_url = done.get("video_url") or done.get("output_url") or ""
        local_path = helper.download_file(video_url, suffix=".mp4")
        return (local_path, video_url)


class YuanboPromptOptimize:
    CATEGORY = "YuanboAI"
    FUNCTION = "optimize"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("optimized_prompt",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model_key": (["minimax-h3", "seedance-2.6", "kling-4.5", "veo-3.1", "wan-3"], {"default": "minimax-h3"}),
                "aspect_ratio": (["9:16", "16:9", "1:1"], {"default": "9:16"}),
                "duration_sec": ("INT", {"default": 6, "min": 4, "max": 30}),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL, "multiline": False}),
            },
        }

    def optimize(
        self,
        prompt: str,
        model_key: str,
        aspect_ratio: str,
        duration_sec: int,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
    ):
        helper = YuanboApiHelper(api_key=api_key, base_url=base_url)
        res = helper.request_json(
            "POST",
            "/api/v1/prompts/optimize",
            {
                "prompt": prompt,
                "modelKey": model_key,
                "optimize_style": "cinema_drama",
                "aspect_ratio": aspect_ratio,
                "duration_sec": int(duration_sec),
            },
        )
        text = res.get("optimized_prompt") or res.get("prompt") or res.get("result") or prompt
        return (str(text),)


NODE_CLASS_MAPPINGS = {
    "YuanboImageGen": YuanboImageGen,
    "YuanboVideoGen": YuanboVideoGen,
    "YuanboVideoTools": YuanboVideoTools,
    "YuanboPromptOptimize": YuanboPromptOptimize,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YuanboImageGen": "YuanboAI Image Gen (GPT Image / Banana / Seedream)",
    "YuanboVideoGen": "YuanboAI Video Gen (H3 / Seedance 2.6 / Kling 4.5 / Veo 3.1)",
    "YuanboVideoTools": "YuanboAI Video Tools (2x Upscale / Subtitle Cleanup)",
    "YuanboPromptOptimize": "YuanboAI Director Prompt Optimizer",
}
