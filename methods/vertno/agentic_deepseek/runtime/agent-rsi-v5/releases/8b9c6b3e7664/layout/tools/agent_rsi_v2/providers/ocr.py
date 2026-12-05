"""Local CPU-only packaging OCR using Paddle's official det/rectification/CTC pipeline."""
from pathlib import Path

import numpy as np


class PaddleText:
    def __init__(self, detection_dir, recognition_dir, *, threads=2):
        from paddleocr import PaddleOCR
        dirs = [Path(p).resolve(strict=True) for p in (detection_dir, recognition_dir)]
        for folder in dirs:
            for name in ("inference.onnx", "inference.yml"):
                if not (folder/name).is_file():
                    raise FileNotFoundError(folder/name)
        # https://www.paddleocr.ai/latest/en/version3.x/inference_deployment/local_inference/inference_engine.html
        self.pipeline = PaddleOCR(
            text_detection_model_name="PP-OCRv6_medium_det", text_detection_model_dir=str(dirs[0]),
            text_recognition_model_name="PP-OCRv6_medium_rec", text_recognition_model_dir=str(dirs[1]),
            use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
            device="cpu", engine="onnxruntime",
            engine_config={"providers": ["CPUExecutionProvider"], "intra_op_num_threads": threads,
                           "inter_op_num_threads": 1})

    def read(self, upright_rgb):
        """Receive a label-preserving crop without its annotation or neighbouring packaging."""
        if min(upright_rgb.shape[:2]) < 4:
            return []
        bgr = np.ascontiguousarray(upright_rgb[..., ::-1])
        lines = []
        for page in self.pipeline.predict(bgr):
            texts, scores = page["rec_texts"], page["rec_scores"]
            if len(texts) != len(scores):
                raise RuntimeError("Paddle OCR produced unpaired text and confidence values")
            lines.extend({"text": str(text), "score": float(score)} for text, score in zip(texts, scores))
        return lines

