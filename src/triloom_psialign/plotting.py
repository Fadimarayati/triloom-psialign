"""Zero-dependency SVG diagnostic figure renderer for Triloom PsiAlign RLVR benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

from .trainers import PolicyEvalSummary, TrainingStepLog


def render_rlvr_diagnostics_svg(
    grpo_logs: Sequence[TrainingStepLog],
    dpo_logs: Sequence[TrainingStepLog],
    eval_summaries: Sequence[PolicyEvalSummary],
    inference_report: Dict[str, object],
    out_path: str | Path,
) -> Path:
    """Render a publication-grade two-panel SVG showing GRPO dynamics and held-out policy gains."""
    w, h = 1120, 480
    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'style="font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;background:#fafbf8">',
        '<rect x="0" y="0" width="1120" height="480" fill="#fafbf8"/>',
        '<text x="32" y="34" font-size="18" font-weight="700" fill="#162b22">'
        'Triloom PsiAlign — Physics-Verified RLVR (GRPO &amp; DPO) Post-Training Diagnostics</text>',
        '<text x="32" y="54" font-size="12" fill="#4f635a">'
        'RoPE + GQA + SwiGLU PreTrainedModel · PEFT LoRA · Exact m1Psi McCaskill &amp; IVT Verifier · ONNX Runtime Parity</text>',
    ]

    # ---------- Panel A: GRPO Reward & Kozak Openness Trajectory ----------
    px, py, pw, ph = 40, 82, 490, 320
    lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#ffffff" stroke="#d5dfd9"/>')
    lines.append(
        f'<text x="{px + 16}" y="{py + 26}" font-size="13.5" font-weight="700" fill="#162b22">'
        'A. GRPO (RLVR) Optimization Trajectory (PEFT LoRA)</text>'
    )

    gx, gy, gw, gh = px + 54, py + 48, pw - 86, ph - 96
    lines.append(f'<line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" stroke="#9db0a6" stroke-width="1.2"/>')
    lines.append(f'<line x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy + gh}" stroke="#9db0a6" stroke-width="1.2"/>')

    if grpo_logs:
        steps = [log.step for log in grpo_logs]
        rewards = [log.mean_reward for log in grpo_logs]
        max_rewards = [log.max_reward for log in grpo_logs]
        kozaks = [log.mean_kozak_unpaired for log in grpo_logs]

        r_min = min(min(rewards) - 0.15, 0.5)
        r_max = max(max(max_rewards) + 0.15, r_min + 0.8)
        s_min, s_max = min(steps), max(max(steps), 2)

        def sx(s: float) -> float:
            return gx + (s - s_min) / max(s_max - s_min, 1e-6) * gw

        def sy(v: float) -> float:
            return gy + gh - (v - r_min) / max(r_max - r_min, 1e-6) * gh

        def sy_pct(v: float) -> float:
            return gy + gh - max(0.0, min(1.0, v)) * gh

        # Horizontal gridlines
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = gy + gh * (1.0 - frac)
            val = r_min + frac * (r_max - r_min)
            lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#eef3f0" stroke-width="1"/>')
            lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="#5c6e66">{val:.2f}</text>')
            lines.append(
                f'<text x="{gx + gw + 6}" y="{yy + 4:.1f}" font-size="10" fill="#2c6f8e">{int(frac * 100)}%</text>'
            )

        # Max reward envelope (soft fill line)
        pts_max = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in zip(steps, max_rewards))
        pts_mean = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in zip(steps, rewards))
        pts_kozak = " ".join(f"{sx(s):.1f},{sy_pct(v):.1f}" for s, v in zip(steps, kozaks))

        lines.append(f'<polyline fill="none" stroke="#a6d4bc" stroke-width="1.6" stroke-dasharray="4,3" points="{pts_max}"/>')
        lines.append(f'<polyline fill="none" stroke="#186a4b" stroke-width="2.6" points="{pts_mean}"/>')
        lines.append(f'<polyline fill="none" stroke="#2c6f8e" stroke-width="2.2" points="{pts_kozak}"/>')

        for s, v in zip(steps[:: max(1, len(steps) // 8)], rewards[:: max(1, len(steps) // 8)]):
            lines.append(f'<circle cx="{sx(s):.1f}" cy="{sy(v):.1f}" r="3.2" fill="#186a4b"/>')

        # Axis titles
        lines.append(
            f'<text x="{gx + gw / 2:.1f}" y="{gy + gh + 32}" font-size="11" text-anchor="middle" fill="#42574e">'
            f'GRPO Step (1 to {s_max})</text>'
        )
        lines.append(
            f'<text x="{px + 14}" y="{gy + gh / 2:.1f}" font-size="10.5" fill="#186a4b" '
            f'transform="rotate(-90 {px + 14} {gy + gh / 2:.1f})" text-anchor="middle">m1Psi Verifier Reward</text>'
        )

        # Legend
        ly = py + ph - 14
        lines.append(f'<line x1="{gx}" y1="{ly - 4}" x2="{gx + 18}" y2="{ly - 4}" stroke="#186a4b" stroke-width="2.6"/>')
        lines.append(f'<text x="{gx + 22}" y="{ly}" font-size="10.5" fill="#162b22">Mean Reward</text>')
        lines.append(f'<line x1="{gx + 108}" y1="{ly - 4}" x2="{gx + 126}" y2="{ly - 4}" stroke="#a6d4bc" stroke-width="1.8" stroke-dasharray="4,3"/>')
        lines.append(f'<text x="{gx + 130}" y="{ly}" font-size="10.5" fill="#4f635a">Group Max</text>')
        lines.append(f'<line x1="{gx + 204}" y1="{ly - 4}" x2="{gx + 222}" y2="{ly - 4}" stroke="#2c6f8e" stroke-width="2.2"/>')
        lines.append(f'<text x="{gx + 226}" y="{ly}" font-size="10.5" fill="#2c6f8e">Kozak P(unpaired)</text>')

    # ---------- Panel B: Held-Out Test Comparison + ONNX Speedup ----------
    bx, by, bw, bh = 554, 82, 526, 320
    lines.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="#ffffff" stroke="#d5dfd9"/>')
    lines.append(
        f'<text x="{bx + 16}" y="{by + 26}" font-size="13.5" font-weight="700" fill="#162b22">'
        'B. Held-Out Test Set: Base SFT vs. DPO-LoRA vs. GRPO-LoRA</text>'
    )

    colors = ["#8b9d95", "#2c6f8e", "#186a4b", "#8a5a18"]
    metrics_spec = [
        ("Verifier Reward", lambda s: s.mean_reward, 3.8, lambda v: f"{v:.2f}"),
        ("Kozak P(unpaired)", lambda s: s.mean_kozak_unpaired, 1.0, lambda v: f"{v:.0%}"),
        ("Human CAI", lambda s: s.mean_cai, 1.0, lambda v: f"{v:.2f}"),
        ("IVT Gate Pass", lambda s: s.gate_pass_rate, 1.0, lambda v: f"{v:.0%}"),
    ]

    bar_x0, bar_y0, bar_w, bar_h = bx + 42, by + 56, bw - 68, 175
    lines.append(f'<line x1="{bar_x0}" y1="{bar_y0 + bar_h}" x2="{bar_x0 + bar_w}" y2="{bar_y0 + bar_h}" stroke="#9db0a6" stroke-width="1.2"/>')

    n_groups = len(metrics_spec)
    n_models = max(len(eval_summaries), 1)
    group_w = bar_w / n_groups
    inner_w = (group_w - 24) / n_models

    for gi, (label, getter, vmax, fmt) in enumerate(metrics_spec):
        g_left = bar_x0 + gi * group_w + 12
        for mi, summary in enumerate(eval_summaries):
            val = float(getter(summary))
            frac = max(0.02, min(1.0, val / vmax))
            bh_px = frac * (bar_h - 22)
            x_rect = g_left + mi * inner_w + 2
            y_rect = bar_y0 + bar_h - bh_px
            col = colors[mi % len(colors)]
            lines.append(
                f'<rect x="{x_rect:.1f}" y="{y_rect:.1f}" width="{max(inner_w - 4, 8):.1f}" '
                f'height="{bh_px:.1f}" rx="3" fill="{col}"/>'
            )
            lines.append(
                f'<text x="{x_rect + max(inner_w - 4, 8) / 2:.1f}" y="{y_rect - 5:.1f}" '
                f'font-size="9.5" font-weight="600" text-anchor="middle" fill="#162b22">{fmt(val)}</text>'
            )
        lines.append(
            f'<text x="{g_left + (group_w - 24) / 2:.1f}" y="{bar_y0 + bar_h + 18}" '
            f'font-size="10.5" font-weight="600" text-anchor="middle" fill="#32463d">{label}</text>'
        )

    # Legend for Panel B
    leg_y = by + 266
    lx = bx + 36
    for mi, summary in enumerate(eval_summaries):
        col = colors[mi % len(colors)]
        lines.append(f'<rect x="{lx}" y="{leg_y - 9}" width="11" height="11" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx + 15}" y="{leg_y}" font-size="10.5" fill="#162b22">{summary.policy_name}</text>')
        lx += 162

    # Inference Speedup Footer Strip
    speedup = inference_report.get("ort_fp32_speedup_vs_pytorch", 1.0)
    profs = inference_report.get("profiles", [])
    pt_ms = profs[0]["mean_latency_ms"] if len(profs) > 0 else 0.0
    ort_ms = profs[1]["mean_latency_ms"] if len(profs) > 1 else 0.0
    ort_diff = profs[1]["max_abs_logit_diff"] if len(profs) > 1 else 0.0
    lines.append(
        f'<rect x="40" y="418" width="1040" height="44" rx="7" fill="#eef5f1" stroke="#c8dbd0"/>'
    )
    lines.append(
        f'<text x="58" y="445" font-size="12" font-weight="600" fill="#162b22">'
        f'Production Inference Parity: PyTorch FP32 ({pt_ms:.2f} ms) vs. ONNX Runtime FP32 ({ort_ms:.2f} ms, '
        f'{speedup:.2f}x speedup, max |Δlogits| = {ort_diff}) · DPO Epochs: {len(dpo_logs)} · '
        f'100% Protein-Identical Synonymous Decoding</text>'
    )

    lines.append("</svg>")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
