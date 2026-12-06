"""IL / Behavior Cloning 策略：双视角 ResNet18（共享主干）+ 8 维本体状态 → 10 步动作块。

对应 benchmark 接口：`harness.policy_protocol.BasePolicy`
- family = "il"
- control_mode = "osc_delta_eef"（7 维相对末端增量 + 夹爪）

两种用法：
  1) HTTP 解耦（推荐，本方法实际采用的路径）
         python server.py --ckpts '{"spatial_t0":".../spatial_t0.pt"}' --port 8002
  2) 同环境直接加载（要求评测环境里同时有 torch + torchvision）
         --policy-class methods.il_bc.policy:ILPolicy --policy-kwargs '{"ckpts":{...}}'
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18

# 找到仓库根目录（含 harness/ 的那一层），与目录嵌套深度无关
def _find_repo_root(start: pathlib.Path) -> pathlib.Path:
    for p in [start, *start.parents]:
        if (p / "harness" / "policy_protocol.py").is_file():
            return p
    return start


_ROOT = _find_repo_root(pathlib.Path(__file__).resolve().parent)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from harness.policy_protocol import BasePolicy  # noqa: E402


def make_transform(size: int):
    """与训练时完全一致的预处理（缺一不可）。"""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class BCNet(nn.Module):
    """必须与 train.py 中的结构完全一致，否则 state_dict 加载失败。"""

    def __init__(self, chunk: int = 10, adim: int = 7, sdim: int = 8):
        super().__init__()
        bb = resnet18(weights=None)          # 权重从 ckpt 加载，这里不下载
        self.backbone = nn.Sequential(*list(bb.children())[:-1])   # → 512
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


class ILPolicy(BasePolicy):
    """每个任务一个 ckpt；未加载的任务返回中立动作（便于只挂部分模型调试）。"""

    policy_id = "group_il_bc"
    family = "il"
    control_mode = "osc_delta_eef"

    def __init__(self, ckpts: dict, repeat: int = 1):
        """
        ckpts: {"spatial_t0": "/abs/path/spatial_t0.pt", ...}
        repeat: 每个动作重复次数；实测 1 正确（数据集 10fps vs 环境 20Hz）
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.repeat = int(repeat)
        self.models = {}
        for task_key, path in ckpts.items():
            ck = torch.load(path, map_location=self.device)
            net = BCNet(ck["chunk"]).to(self.device).eval()
            net.load_state_dict(ck["model"])
            self.models[task_key] = (
                net, ck["action_mean"], ck["action_std"], ck["chunk"], ck["img"],
            )
        self._dom = next(iter(self.models), None)
        print(f"[ILPolicy] loaded={list(self.models)} repeat={self.repeat} device={self.device}",
              flush=True)

    def reset(self, task_meta):
        self._dom = task_meta.get("task_key", self._dom)

    @torch.no_grad()
    def act(self, obs):
        if self._dom not in self.models:
            return [0.0] * 6 + [-1.0], {}

        net, mean, std, _chunk, img_size = self.models[self._dom]
        tf = make_transform(img_size)
        img_a = tf(Image.fromarray(obs["images"]["agentview"]))[None].to(self.device)
        img_w = tf(Image.fromarray(obs["images"]["wrist"]))[None].to(self.device)
        state = torch.from_numpy(np.asarray(obs["state"], np.float32))[None].to(self.device)

        pred = net(img_a, img_w, state)[0].cpu().numpy()   # [chunk, 7] 归一化空间
        act = pred * std + mean                            # 反标准化（std/mean 必须来自 ckpt）
        act[:, 6] = np.sign(act[:, 6])                     # 夹爪二值化：>0 闭合
        act = np.clip(act, -1, 1).tolist()

        if self.repeat > 1:
            act = [a for a in act for _ in range(self.repeat)]
        return act, {}
