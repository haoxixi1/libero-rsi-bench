"""Serial, request-seeded adapter for the pinned NVIDIA GraspGen REP service."""
import argparse
from contextlib import contextmanager
import os
import random
import hashlib
import json
import sqlite3
from pathlib import Path

import msgpack
import msgpack_numpy

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from grasp_gen.serving.zmq_server import GraspGenZMQServer


@contextmanager
def request_rng(seed):
    # The upstream REP socket handles one request at a time.
    cpu = random.getstate()
    numpy_state = np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        try:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            yield
        finally:
            random.setstate(cpu)
            np.random.set_state(numpy_state)


class SeededGraspServer(GraspGenZMQServer):
    def _handle_infer(self, request):
        seed = request.get("seed")
        if type(seed) is not int or not 0 <= seed < 2**63:
            return {"error": "A validated per-request V3 seed is required"}
        raw = np.ascontiguousarray(request["point_cloud"], dtype="<f4")
        if raw.ndim!=2 or raw.shape[1]!=3 or not np.isfinite(raw).all():
            return {"error":"Invalid finite public point cloud"}
        settings = {k:v for k,v in request.items() if k not in ("action","point_cloud")}
        identity=json.dumps([self.cache_identity,raw.shape,settings],sort_keys=True,separators=(",",":")).encode()
        key=hashlib.sha256(identity+b"\\0"+raw.tobytes()).hexdigest()
        if self.cache is not None:
            item=self.cache.execute("select response,sha from results where key=?",(key,)).fetchone()
            if item is not None:
                if hashlib.sha256(item[0]).hexdigest()!=item[1]:raise RuntimeError("Grasp cache integrity failure")
                result=msgpack.unpackb(item[0],object_hook=msgpack_numpy.decode,raw=False)
                return dict(result,seed=seed,cache_key=key,cache_hit=True)
        with request_rng(seed):
            answer = super()._handle_infer(dict(request,point_cloud=raw.copy()))
        if self.cache is not None and "error" not in answer:
            packet=msgpack.packb(answer,default=msgpack_numpy.encode,use_bin_type=True)
            with self.cache:
                self.cache.execute("insert into results values(?,?,?)",(key,packet,hashlib.sha256(packet).hexdigest()))
        return dict(answer,seed=seed,cache_key=key,cache_hit=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", required=True)
    cli.add_argument("--port", type=int, default=5558)
    cli.add_argument("--cache",type=Path)
    args = cli.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    server = SeededGraspServer(args.config, host="127.0.0.1", port=args.port)
    server._metadata["seed_protocol"] = "v3-sha256-request-v1"
    def file_sha(path):
        h=hashlib.sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda:f.read(4*1024**2),b""):h.update(block)
        return h.hexdigest()
    config=Path(args.config)
    import grasp_gen
    upstream=Path(grasp_gen.__file__).resolve().parent
    assets=[config,Path(server._cfg.eval.checkpoint),Path(server._cfg.discriminator.checkpoint),
            Path(__file__),*sorted(upstream.rglob("*.py"))]
    fingerprints=[file_sha(p) for p in assets]
    server.cache_identity=hashlib.sha256(json.dumps([fingerprints,torch.__version__,torch.version.cuda,
                                                       torch.cuda.get_device_name()],default=str).encode()).hexdigest()
    server.cache=sqlite3.connect(args.cache) if args.cache is not None else None
    if server.cache is not None:
        server.cache.execute("pragma synchronous=FULL")
        server.cache.execute("create table if not exists results(key TEXT PRIMARY KEY,response BLOB NOT NULL,sha TEXT NOT NULL)")
    server._metadata.update(cache_identity=server.cache_identity,content_cache=server.cache is not None)
    server.serve_forever()
