"""训练 IL/BC 模型（单任务一个模型）。

用法（在数据根目录与 ckpt 目录可自定义）：
    python methods/il_bc/train.py --task-key spatial_t0 --steps 10000 --img 96
    python methods/il_bc/train.py --task-key object_t0  --steps 20000 --img 128
    python methods/il_bc/train.py --task-key long_t0    --steps 20000 --chunk 6 --grip-weight 3.0

数据集：HuggingFaceVLA/libero（LeRobot v3.0），列名为
    observation.images.image   = agentview
    observation.images.image2  = wrist
    observation.state          = [eef_pos(3), eef_axisangle(3), gripper_qpos(2)]
    action                     = 7 维 osc_delta_eef

注意：task_index 为**合并数据集的全局索引**（README 里的 0/0/0/5 是 suite 内序号）。
"""
from __future__ import annotations

import argparse
import io
import pathlib
import random

import numpy as np
import pyarrow.dataset as ds
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

# 全局 task_index（用 meta/tasks.parquet 的任务文本逐一核对）
TASK_INDEX = {"spatial_t0": 34, "object_t0": 24, "goal_t0": 19, "long_t0": 5}

COLS = ["observation.images.image", "observation.images.image2",
        "observation.state", "action", "episode_index", "frame_index"]


class ChunkDataset(Dataset):
    """按 (episode, frame) 构造「当前观测 → 未来 chunk 步动作」的监督样本。"""

    def __init__(self, task_key: str, data_root: str, img: int = 96,
                 chunk: int = 10, train: bool = True, val_ratio: float = 0.15):
        ti = TASK_INDEX[task_key]
        dset = ds.dataset(str(pathlib.Path(data_root) / "data"), format="parquet")
        table = dset.to_table(columns=COLS, filter=ds.field("task_index") == ti)

        self.img_a = table.column(COLS[0]).combine_chunks()
        self.img_w = table.column(COLS[1]).combine_chunks()
        self.state = np.stack(table.column("observation.state").to_pylist()).astype(np.float32)
        self.action = np.stack(table.column("action").to_pylist()).astype(np.float32)
        self.ep = np.array(table.column("episode_index").to_pylist())
        self.fr = np.array(table.column("frame_index").to_pylist())
        self.img, self.chunk = img, chunk

        n = len(self.ep)
        starts = [i for i in range(n - chunk)
                  if self.ep[i + chunk - 1] == self.ep[i]
                  and self.fr[i + chunk - 1] - self.fr[i] == chunk - 1]
        starts = np.array(starts, dtype=np.int64)

        episodes = np.unique(self.ep).tolist()
        random.Random(0).shuffle(episodes)
        val_eps = set(episodes[:max(1, int(len(episodes) * val_ratio))])
        is_val = np.array([int(self.ep[i]) in val_eps for i in starts])
        self.starts = starts[~is_val] if train else starts[is_val]

        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.starts)

    def _img(self, arr, i):
        cell = arr[int(i)].as_py()
        im = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        return self.tf(im.resize((self.img, self.img), Image.BILINEAR))

    def __getitem__(self, k):
        i = int(self.starts[k])
        return (self._img(self.img_a, i),
                self._img(self.img_w, i),
                torch.from_numpy(self.state[i].copy()),
                torch.from_numpy(self.action[i:i + self.chunk].copy()))


class BCNet(nn.Module):
    """双视角共享一个 ResNet18 主干（ImageNet 预训练），接 MLP 输出动作块。"""

    def __init__(self, chunk: int = 10, adim: int = 7, sdim: int = 8):
        super().__init__()
        bb = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(bb.children())[:-1])
        self.head = nn.Sequential(
            nn.Linear(512 * 2 + sdim, 512), nn.ReLU(True),
            nn.Linear(512, 256), nn.ReLU(True),
            nn.Linear(256, chunk * adim),
        )
        self.chunk, self.adim = chunk, adim

    def forward(self, img_a, img_w, state):
        fa = self.backbone(img_a).flatten(1)
        fw = self.backbone(img_w).flatten(1)
        return self.head(torch.cat([fa, fw, state], 1)).view(-1, self.chunk, self.adim)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a single-task BC policy.")
    ap.add_argument("--task-key", required=True, choices=list(TASK_INDEX))
    ap.add_argument("--data-root", default="datasets/libero_lerobot")
    ap.add_argument("--ckpt-dir", default="ckpts")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--img", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--grip-weight", type=float, default=1.0,
                    help="夹爪维（第 7 维）损失权重；1.0 = 标准 L1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds = ChunkDataset(args.task_key, args.data_root, args.img, args.chunk, True)
    val_ds = ChunkDataset(args.task_key, args.data_root, args.img, args.chunk, False)
    print(f"[data] train={len(train_ds)} val={len(val_ds)} samples", flush=True)

    idx = train_ds.starts[:min(4000, len(train_ds.starts))]
    acts = np.stack([train_ds.action[i:i + args.chunk] for i in idx]).reshape(-1, 7)
    mean = acts.mean(0).astype(np.float32)
    std = np.clip(acts.std(0), 1e-3, None).astype(np.float32)
    print("[data] action mean", mean.round(3), "std", std.round(3), flush=True)

    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True,
                        persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=args.batch, num_workers=0)

    net = BCNet(args.chunk).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    m = torch.from_numpy(mean).to(device)
    s = torch.from_numpy(std).to(device)
    w = torch.ones(7, device=device)
    w[6] = float(args.grip_weight)
    print(f"[loss] grip_weight={args.grip_weight} weights={w.tolist()}", flush=True)

    step, it = 0, iter(loader)
    while step < args.steps:
        try:
            img_a, img_w, state, target = next(it)
        except StopIteration:
            it = iter(loader)
            continue
        img_a = img_a.to(device, non_blocking=True)
        img_w = img_w.to(device, non_blocking=True)
        state = state.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        tgt = (target - m) / s

        with torch.cuda.amp.autocast(enabled=(device == "cuda")):
            loss = (torch.abs(net(img_a, img_w, state) - tgt) * w).mean()

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 200 == 0:
            print("step %6d  loss %.4f" % (step, loss.item()), flush=True)
        step += 1

    net.eval()
    with torch.no_grad():
        total, count = 0.0, 0
        for k, (img_a, img_w, state, target) in enumerate(val_loader):
            if k >= 20:
                break
            pred = net(img_a.to(device), img_w.to(device), state.to(device))
            total += nn.functional.l1_loss(pred, (target.to(device) - m) / s).item()
            count += 1
        print("[val] L1 = %.4f" % (total / max(1, count)), flush=True)

    out = args.out or str(pathlib.Path(args.ckpt_dir) / f"{args.task_key}.pt")
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": net.state_dict(),
        "chunk": args.chunk,
        "img": args.img,
        "action_mean": mean,
        "action_std": std,
        "task_key": args.task_key,
        "task_index": TASK_INDEX[args.task_key],
        "steps": args.steps,
        "img_size": args.img,
        "grip_weight": args.grip_weight,
        "control_mode": "osc_delta_eef",
    }, out)
    print("saved ->", out, flush=True)


if __name__ == "__main__":
    main()
