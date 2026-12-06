"""启动 IL 策略的 HTTP 服务（供 harness/evaluate.py --policy-url 连接）。

示例：
    python methods/il_bc/server.py \
        --ckpts '{"spatial_t0":"ckpts/spatial_t0.pt","object_t0":"ckpts/object_t0_v2.pt",
                  "goal_t0":"ckpts/goal_t0.pt","long_t0":"ckpts/long_t0_v2.pt"}' \
        --port 8002 --repeat 1

说明：
    - 必须在装有 torch + torchvision 的环境里运行（通常是训练环境，而非 libero-bench）
    - 服务通过 GET /health 上报 policy_id / family / control_mode，评测器据此配置动作空间
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent


def _find_repo_root(start: pathlib.Path) -> pathlib.Path:
    for p in [start, *start.parents]:
        if (p / "harness" / "policy_protocol.py").is_file():
            return p
    return start


for _p in (str(_HERE), str(_find_repo_root(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.policy_protocol import PolicyHTTPServer          # noqa: E402
from policy import ILPolicy                                   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve IL/BC policy over localhost HTTP.")
    ap.add_argument("--ckpts", required=True,
                    help='JSON: {"task_key": "/abs/path/to.pt", ...}')
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--repeat", type=int, default=1,
                    help="每个动作重复次数（10fps 数据集 vs 20Hz 环境；实测 1 正确）")
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    policy = ILPolicy(json.loads(args.ckpts), repeat=args.repeat)
    server = PolicyHTTPServer(policy, host=args.host, port=args.port)
    print(f"serving at {server.url}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
