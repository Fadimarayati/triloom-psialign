"""HuggingFace Spaces (Gradio) interactive demo for Triloom PsiAlign."""

from __future__ import annotations

from pathlib import Path

from triloom_psialign import (
    HBA1_UTR5,
    HBB_UTR3,
    M1PsiBiophysicalVerifier,
    PsiAlignConfig,
    PsiAlignForCodonDesign,
    PsiAlignTokenizer,
    generate_synonymous_batch,
)


def _load_model():
    ckpt = Path("checkpoints/hf_bundle/merged_safetensors")
    if ckpt.exists():
        return PsiAlignForCodonDesign.from_pretrained(str(ckpt)), PsiAlignTokenizer.from_pretrained(str(ckpt))
    tok = PsiAlignTokenizer()
    return PsiAlignForCodonDesign(PsiAlignConfig(vocab_size=tok.vocab_size, tie_word_embeddings=False)), tok


def build_demo():
    import gradio as gr

    model, tokenizer = _load_model()
    verifier = M1PsiBiophysicalVerifier(max_span=42)

    def design_and_audit(protein: str, utr5: str, utr3: str, num_samples: int, temperature: float):
        prot = protein.strip().upper()
        rollout = generate_synonymous_batch(
            model, tokenizer, prot, num_samples=int(num_samples), temperature=float(temperature)
        )
        scored = [
            (verifier.verify(prot, cds, utr5, utr3, compute_canonical_u=True), cds)
            for cds in rollout.cds_sequences
        ]
        best_rep, best_cds = max(scored, key=lambda x: x[0].r_total)
        summary = {
            "verifier_reward": round(best_rep.r_total, 3),
            "m1psi_dg_kcal": round(best_rep.m1psi_dg_kcal, 2),
            "canonical_u_dg_kcal": round(best_rep.u_dg_kcal, 2),
            "m1psi_kozak_p_unpaired": f"{best_rep.m1psi_kozak_unpaired:.1%}",
            "m1psi_aug_p_unpaired": f"{best_rep.m1psi_aug_unpaired:.1%}",
            "human_cai": round(best_rep.human_cai, 3),
            "slippery_m1psi4_runs": best_rep.slippery_u4_runs,
            "restriction_hits": best_rep.restriction_hits,
            "passed_all_ivt_gates": best_rep.passed_hard_gates,
        }
        return best_cds, summary

    with gr.Blocks(title="Triloom PsiAlign — Physics-Verified m1Psi mRNA Post-Training") as demo:
        gr.Markdown(
            "# Triloom PsiAlign\n"
            "Generate 100% protein-identical mRNA coding sequences under **$N^1$-methylpseudouridine ($m^1\\Psi$)** thermodynamics."
        )
        with gr.Row():
            protein_in = gr.Textbox(
                label="Target Protein (1-letter amino acids)",
                value="MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSR",
            )
        with gr.Row():
            utr5_in = gr.Textbox(label="5' UTR (RNA)", value=HBA1_UTR5)
            utr3_in = gr.Textbox(label="3' UTR (RNA)", value=HBB_UTR3)
        with gr.Row():
            n_in = gr.Slider(1, 16, value=8, step=1, label="Best-of-N Rollouts")
            temp_in = gr.Slider(0.2, 1.5, value=0.85, step=0.05, label="Sampling Temperature")
        btn = gr.Button("Design & Verify m1Psi mRNA", variant="primary")
        cds_out = gr.Textbox(label="Best Protein-Identical RNA CDS", lines=3)
        metrics_out = gr.JSON(label="Deterministic m1Psi Biophysical Audit")
        btn.click(design_and_audit, [protein_in, utr5_in, utr3_in, n_in, temp_in], [cds_out, metrics_out])

    return demo


if __name__ == "__main__":
    build_demo().launch()
