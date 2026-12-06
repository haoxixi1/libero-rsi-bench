"""Local inference worker. Reads one image and one skill decision request per line."""
import base64
import io
import json
import sys

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def main():
    weights = sys.argv[1]
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        weights, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    ).eval()
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        image = Image.open(io.BytesIO(base64.b64decode(req["png"]))).convert("RGB")
        image = image.resize((image.width*2, image.height*2), Image.Resampling.BICUBIC)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": req["prompt"]},
        ]}]
        batch = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            seq = model.generate(**batch, do_sample=False, max_new_tokens=240)
        length = batch["input_ids"].shape[1]
        result = seq[0, length:]
        print(json.dumps({"text": processor.decode(result, skip_special_tokens=True),
                          "prompt_tokens": length, "completion_tokens": result.shape[0]}), flush=True)


if __name__ == "__main__":
    main()
