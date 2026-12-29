import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nodes  # noqa: E402


class TestYuanboComfyNodes(unittest.TestCase):
    def test_node_mappings_complete(self):
        self.assertIn("YuanboImageGen", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("YuanboVideoGen", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("YuanboVideoTools", nodes.NODE_CLASS_MAPPINGS)
        self.assertIn("YuanboPromptOptimize", nodes.NODE_CLASS_MAPPINGS)

    def test_image_gen_returns_tensor_and_url(self):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color=(12, 34, 56)).save(buf, format="PNG")
        png_bytes = buf.getvalue()

        with patch.object(
            nodes.YuanboApiHelper,
            "request_json",
            return_value={"data": [{"url": "https://media.yuanboai.pro/demo.png"}]},
        ), patch.object(nodes.YuanboApiHelper, "fetch_bytes", return_value=png_bytes):
            node = nodes.YuanboImageGen()
            tensor, url = node.generate(
                prompt="test prompt",
                model="gpt-img-2.6",
                aspect_ratio="9:16",
                resolution="1k",
                api_key="sk-yb-test",
            )
            arr = tensor.numpy() if hasattr(tensor, "numpy") else np.asarray(tensor)
            self.assertEqual(arr.shape, (1, 16, 16, 3))
            self.assertEqual(url, "https://media.yuanboai.pro/demo.png")

    def test_failed_task_raises_with_refund_notice(self):
        helper = nodes.YuanboApiHelper(api_key="sk-yb-test")
        with patch.object(
            helper,
            "request_json",
            return_value={"id": "t1", "status": "refunded", "error_message": "upstream busy"},
        ):
            with self.assertRaises(RuntimeError) as ctx:
                helper.poll_task("t1", poll_interval_sec=0.01, timeout_sec=5)
            self.assertIn("100% auto-refunded", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
