"""Production ONNX Export, Dynamic INT8 Quantization, Parity Audit & Latency Profiler."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .modeling_psialign import PsiAlignForCodonDesign


class _OnnxLogitsWrapper(nn.Module):
    """Thin wrapper returning raw logits tensor for clean ONNX graph export."""

    def __init__(self, model: PsiAlignForCodonDesign) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids).logits


@dataclass(frozen=True)
class RuntimeProfile:
    backend: str
    mean_latency_ms: float
    p95_latency_ms: float
    tokens_per_sec: float
    max_abs_logit_diff: float
    artifact_size_mb: Optional[float]


def export_to_onnx(
    model: PsiAlignForCodonDesign,
    onnx_path: str | Path,
    seq_len: int = 80,
    opset_version: int = 18,
) -> Path:
    """Export a merged ``PsiAlignForCodonDesign`` model to ONNX with dynamic batch & sequence axes."""
    out = Path(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    wrapper = _OnnxLogitsWrapper(cpu_model).eval()
    dummy = torch.randint(low=1, high=cpu_model.config.vocab_size, size=(2, seq_len), dtype=torch.long)

    # Prefer modern PyTorch 2.x dynamo ONNX exporter with dynamic batch & sequence shapes
    try:
        batch_dim = torch.export.Dim("batch", min=1, max=64)
        seq_dim = torch.export.Dim("seq_len", min=2, max=cpu_model.config.max_position_embeddings)
        exported = torch.onnx.export(
            wrapper,
            (dummy,),
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_shapes={"input_ids": {0: batch_dim, 1: seq_dim}},
            opset_version=opset_version,
            dynamo=True,
            external_data=False,
        )
        if exported is not None:
            exported.save(str(out))
    except Exception:
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out),
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq_len"}, "logits": {0: "batch", 1: "seq_len"}},
            opset_version=17,
            dynamo=False,
        )
    return out


def benchmark_inference_backends(
    model: PsiAlignForCodonDesign,
    work_dir: str | Path,
    batch_size: int = 4,
    seq_len: int = 80,
    warmup_iters: int = 5,
    bench_iters: int = 25,
) -> Dict[str, object]:
    """Compare PyTorch Eager FP32 vs. ONNX Runtime FP32 (and INT8 Dynamic Quantized if supported)."""
    import onnxruntime as ort

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    onnx_fp32 = work / "psialign_fp32.onnx"
    onnx_int8 = work / "psialign_int8.onnx"

    cpu_model = model.to("cpu").eval()
    export_to_onnx(cpu_model, onnx_fp32, seq_len=seq_len)

    torch.manual_seed(2026)
    sample_ids = torch.randint(
        low=1, high=cpu_model.config.vocab_size, size=(batch_size, seq_len), dtype=torch.long
    )
    sample_np = sample_ids.numpy()
    total_tokens = batch_size * seq_len

    # 1. PyTorch Eager FP32 baseline
    with torch.inference_mode():
        ref_logits = cpu_model(input_ids=sample_ids).logits.numpy()
        for _ in range(warmup_iters):
            _ = cpu_model(input_ids=sample_ids).logits
        pt_times: List[float] = []
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            _ = cpu_model(input_ids=sample_ids).logits
            pt_times.append((time.perf_counter() - t0) * 1000.0)

    pt_mean = float(np.mean(pt_times))
    pt_p95 = float(np.percentile(pt_times, 95))
    profiles: List[RuntimeProfile] = [
        RuntimeProfile(
            backend="PyTorch Eager (FP32 CPU)",
            mean_latency_ms=round(pt_mean, 3),
            p95_latency_ms=round(pt_p95, 3),
            tokens_per_sec=round(total_tokens / (pt_mean / 1000.0), 1),
            max_abs_logit_diff=0.0,
            artifact_size_mb=round(
                sum(p.numel() * p.element_size() for p in cpu_model.parameters()) / (1024.0 * 1024.0), 3
            ),
        )
    ]

    # 2. ONNX Runtime FP32
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp32 = ort.InferenceSession(str(onnx_fp32), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_logits = sess_fp32.run(["logits"], {"input_ids": sample_np})[0]
    fp32_diff = float(np.max(np.abs(ref_logits - ort_logits)))

    for _ in range(warmup_iters):
        _ = sess_fp32.run(["logits"], {"input_ids": sample_np})
    ort_times: List[float] = []
    for _ in range(bench_iters):
        t0 = time.perf_counter()
        _ = sess_fp32.run(["logits"], {"input_ids": sample_np})
        ort_times.append((time.perf_counter() - t0) * 1000.0)

    ort_mean = float(np.mean(ort_times))
    ort_p95 = float(np.percentile(ort_times, 95))
    profiles.append(
        RuntimeProfile(
            backend="ONNX Runtime (FP32 CPU)",
            mean_latency_ms=round(ort_mean, 3),
            p95_latency_ms=round(ort_p95, 3),
            tokens_per_sec=round(total_tokens / (ort_mean / 1000.0), 1),
            max_abs_logit_diff=float(f"{fp32_diff:.2e}"),
            artifact_size_mb=round(onnx_fp32.stat().st_size / (1024.0 * 1024.0), 3),
        )
    )

    # 3. ONNX Runtime Dynamic INT8 Quantization (MatMul weights -> QUInt8)
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(onnx_fp32),
            model_output=str(onnx_int8),
            weight_type=QuantType.QUInt8,
        )
        sess_int8 = ort.InferenceSession(str(onnx_int8), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        int8_logits = sess_int8.run(["logits"], {"input_ids": sample_np})[0]
        int8_diff = float(np.max(np.abs(ref_logits - int8_logits)))

        for _ in range(warmup_iters):
            _ = sess_int8.run(["logits"], {"input_ids": sample_np})
        int8_times: List[float] = []
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            _ = sess_int8.run(["logits"], {"input_ids": sample_np})
            int8_times.append((time.perf_counter() - t0) * 1000.0)

        int8_mean = float(np.mean(int8_times))
        int8_p95 = float(np.percentile(int8_times, 95))
        profiles.append(
            RuntimeProfile(
                backend="ONNX Runtime (Dynamic INT8)",
                mean_latency_ms=round(int8_mean, 3),
                p95_latency_ms=round(int8_p95, 3),
                tokens_per_sec=round(total_tokens / (int8_mean / 1000.0), 1),
                max_abs_logit_diff=round(int8_diff, 5),
                artifact_size_mb=round(onnx_int8.stat().st_size / (1024.0 * 1024.0), 3),
            )
        )
    except Exception:
        pass

    speedup_fp32 = round(pt_mean / max(ort_mean, 1e-6), 2)
    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "ort_fp32_speedup_vs_pytorch": speedup_fp32,
        "profiles": [asdict(p) for p in profiles],
    }
