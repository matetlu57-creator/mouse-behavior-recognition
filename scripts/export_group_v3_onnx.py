"""Export Group v3 neural backbones to ONNX (dynamic K, T, B), verify parity & benchmark latency."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mouse_behavior.group_features_v3 import EDGE_V3_DIM, HYPER_V3_DIM, NODE_V3_DIM
from mouse_behavior.group_models_v3 import GroupV3ONNXWrapper, build_group_v3_model


def _make_dummy_inputs(batch: int, k_mice: int, t_len: int, seed: int = 0) -> tuple[torch.Tensor, ...]:
    rng = np.random.default_rng(seed)
    nf = torch.from_numpy(rng.normal(0, 0.3, (batch, k_mice, t_len, NODE_V3_DIM)).astype(np.float32))
    ef = torch.from_numpy(rng.normal(0, 0.3, (batch, k_mice, k_mice, t_len, EDGE_V3_DIM)).astype(np.float32))
    hf = torch.from_numpy(rng.normal(0, 0.3, (batch, t_len, HYPER_V3_DIM)).astype(np.float32))
    nm = torch.ones((batch, k_mice, t_len), dtype=torch.bool)
    tm = torch.ones((batch, t_len), dtype=torch.bool)
    mm = torch.ones((batch, k_mice), dtype=torch.bool)
    dur = torch.full((batch,), float(t_len) / 10.0, dtype=torch.float32)
    return nf, ef, hf, nm, tm, mm, dur


def export_and_verify_model(
    ckpt_path: Path,
    default_arch: str,
    onnx_out: Path,
    *,
    opset: int = 17,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    backbone = build_group_v3_model(
        ckpt.get("model_name", default_arch),
        dim=int(ckpt.get("dim", 64)),
        dropout=float(ckpt.get("dropout", 0.22)),
    ).eval()
    backbone.load_state_dict(ckpt["state_dict"])
    wrapper = GroupV3ONNXWrapper(backbone).eval()

    dummy = _make_dummy_inputs(2, 4, 60, seed=7)
    input_names = ["node_feats", "edge_feats", "hyper_feats", "node_mask", "time_mask", "mouse_mask", "duration_s"]
    output_names = ["clip_ovr_probs", "frame_ovr_probs", "member_probs"]
    dynamic_axes = {
        "node_feats": {0: "batch", 1: "k_mice", 2: "t_len"},
        "edge_feats": {0: "batch", 1: "k_mice", 2: "k_mice", 3: "t_len"},
        "hyper_feats": {0: "batch", 1: "t_len"},
        "node_mask": {0: "batch", 1: "k_mice", 2: "t_len"},
        "time_mask": {0: "batch", 1: "t_len"},
        "mouse_mask": {0: "batch", 1: "k_mice"},
        "duration_s": {0: "batch"},
        "clip_ovr_probs": {0: "batch"},
        "frame_ovr_probs": {0: "batch", 1: "t_len"},
        "member_probs": {0: "batch", 1: "k_mice"},
    }

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_out),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    model_proto = onnx.load(str(onnx_out))
    onnx.checker.check_model(model_proto)

    # Numeric parity across variable shapes (K in 3..6, T in 30..120)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_out), providers=providers)
    max_diff = 0.0
    shape_checks = []
    for (b, k, t) in ((1, 3, 30), (2, 4, 60), (4, 6, 120)):
        inp = _make_dummy_inputs(b, k, t, seed=b * 100 + k * 10 + t)
        with torch.no_grad():
            pt_outs = [x.numpy() for x in wrapper(*inp)]
        ort_feed = {name: arr.numpy() for name, arr in zip(input_names, inp)}
        ort_outs = sess.run(output_names, ort_feed)
        diff_cur = max(float(np.max(np.abs(a - b_arr))) for a, b_arr in zip(pt_outs, ort_outs))
        max_diff = max(max_diff, diff_cur)
        shape_checks.append({"shape": [b, k, t], "max_abs_diff": round(diff_cur, 7)})

    # Benchmark latency on ONNX Runtime and PyTorch (CPU + CUDA if available)
    latencies: dict[str, Any] = {"ort_providers": sess.get_providers(), "ort_ms": {}, "pytorch_cpu_ms": {}}
    if torch.cuda.is_available():
        latencies["pytorch_cuda_fp16_ms"] = {}
        wrapper_cuda = GroupV3ONNXWrapper(copy.deepcopy(backbone)).cuda().eval()

    for b in (1, 8, 32):
        inp = _make_dummy_inputs(b, 4, 70, seed=b + 99)
        ort_feed = {name: arr.numpy() for name, arr in zip(input_names, inp)}
        for _ in range(5):
            sess.run(output_names, ort_feed)
        t0 = time.perf_counter()
        n_iters = 20
        for _ in range(n_iters):
            sess.run(output_names, ort_feed)
        latencies["ort_ms"][f"bs{b}"] = round((time.perf_counter() - t0) * 1000.0 / n_iters, 3)

        with torch.no_grad():
            for _ in range(3):
                wrapper(*inp)
            t1 = time.perf_counter()
            for _ in range(10):
                wrapper(*inp)
            latencies["pytorch_cpu_ms"][f"bs{b}"] = round((time.perf_counter() - t1) * 1000.0 / 10, 3)

            if torch.cuda.is_available():
                c_inp = tuple(x.cuda() for x in inp)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    for _ in range(5):
                        wrapper_cuda(*c_inp)
                    torch.cuda.synchronize()
                    t2 = time.perf_counter()
                    for _ in range(30):
                        wrapper_cuda(*c_inp)
                    torch.cuda.synchronize()
                latencies["pytorch_cuda_fp16_ms"][f"bs{b}"] = round((time.perf_counter() - t2) * 1000.0 / 30, 3)

    return {
        "model": default_arch,
        "checkpoint": str(ckpt_path),
        "onnx_path": str(onnx_out),
        "onnx_bytes": onnx_out.stat().st_size,
        "max_abs_diff": float(max_diff),
        "shape_checks": shape_checks,
        "latencies": latencies,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Group v3 ONNX models and benchmark parity/latency.")
    parser.add_argument("--model-dir", default=str(PROJECT_ROOT / "runs" / "group_v3"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "group_v3" / "onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    mdir = Path(args.model_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    results = []
    for sub, arch in (("st_hypergraph_v3", "st_hypergraph_v3"), ("mstcn_hyperpool_v3", "mstcn_hyperpool_v3")):
        ckpt_p = mdir / sub / "seed_0.pt"
        onnx_p = odir / f"{arch}.onnx"
        res = export_and_verify_model(ckpt_p, arch, onnx_p, opset=args.opset)
        if res["max_abs_diff"] >= 1e-4:
            raise AssertionError(f"ONNX parity exceeded 1e-4 for {arch}: {res['max_abs_diff']}")
        results.append(res)

    deploy_guide = {
        "onnx_exports": results,
        "rtx_3070ti_3080_realtime_trtexec_fp16": [
            (
                f"trtexec --onnx={r['model']}.onnx --saveEngine={r['model']}_fp16.engine --fp16 "
                f"--minShapes=node_feats:1x3x20x24,edge_feats:1x3x3x20x15,hyper_feats:1x20x34,node_mask:1x3x20,time_mask:1x20,mouse_mask:1x3,duration_s:1 "
                f"--optShapes=node_feats:8x4x70x24,edge_feats:8x4x4x70x15,hyper_feats:8x70x34,node_mask:8x4x70,time_mask:8x70,mouse_mask:8x4,duration_s:8 "
                f"--maxShapes=node_feats:32x8x150x24,edge_feats:32x8x8x150x15,hyper_feats:32x150x34,node_mask:32x8x150,time_mask:32x150,mouse_mask:32x8,duration_s:32"
            )
            for r in results
        ],
        "a100_server_batch_command": (
            "python scripts/predict_group_v3_video.py --model-dir runs/group_v3 "
            "--stats-json runs/group_v3/cache/train_physics_stats.json "
            "--device cuda --precision bf16 --compile --sample <clip_dir> --output pred.json"
        ),
    }
    guide_path = odir / "tensorrt_deploy_guide.json"
    guide_path.write_text(json.dumps(deploy_guide, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in results:
        print(
            f"ONNX OK: {r['model']} ({r['onnx_bytes']} B) | max_abs_diff={r['max_abs_diff']:.2e} | "
            f"ort_bs8={r['latencies']['ort_ms']['bs8']}ms | "
            f"cuda_fp16_bs8={r['latencies'].get('pytorch_cuda_fp16_ms', {}).get('bs8')}ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
