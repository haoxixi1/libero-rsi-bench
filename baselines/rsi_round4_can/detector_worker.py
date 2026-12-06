"""Local, persistent Grounding DINO worker. Only RGB and a short class list cross the pipe."""
import base64
import io
import json
import sys

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


def main():
    weights = sys.argv[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        weights, local_files_only=True
    ).to(device).eval()
    print(json.dumps({"ready": True, "device": device}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        image = Image.open(io.BytesIO(base64.b64decode(request["png"]))).convert("RGB")
        detections = {}
        for name, caption in request["queries"].items():
            inputs = processor(images=image, text=caption, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model(**inputs)
            data = processor.post_process_grounded_object_detection(
                output, inputs.input_ids, box_threshold=0.19, text_threshold=0.17,
                target_sizes=[(image.height, image.width)],
            )[0]
            boxes = zip(data["scores"].tolist(), data["boxes"].tolist())
            detections[name] = [
                {"score": score, "box": box} for score, box in sorted(boxes, reverse=True)[:12]
            ]
        print(json.dumps(detections), flush=True)


if __name__ == "__main__":
    main()
