# Triloom PsiAlign — Mathematical & ML Systems Methodology

## 1. Synonymous-Constrained Codon-Conditioned Architecture

Given a target protein sequence $p = (p_0, \dots, p_{L-1})$ of length $L$, `PsiAlignForCodonDesign` encodes the prompt as:

$$x = [\langle\text{bos}\rangle, \langle\text{aa}:p_0\rangle, \dots, \langle\text{aa}:p_{L-1}\rangle, \langle\text{sep}\rangle]$$

and generates codons $y = (c_0, \dots, c_{L-1})$ autoregressively using a modern Pre-RMSNorm Transformer equipped with:

* **Rotary Position Embeddings (RoPE)** with base $\theta = 10{,}000$,
* **Grouped-Query Attention (GQA)** executed via PyTorch's fused `F.scaled_dot_product_attention`,
* **SwiGLU Feed-Forward Networks**: $\text{SwiGLU}(h) = W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}} h) \odot (W_{\text{up}} h)\big)$,
* **Exact Synonymous Support Masking:** At decoding step $t$, logits outside the synonymous codon set $\mathcal{S}(p_t)$ are masked to $-\infty$ prior to softmax:

$$\pi_\theta(c_t \mid x, c_{<t}) = \frac{\mathbb{I}[c_t \in \mathcal{S}(p_t)] \exp(z_{\theta,t}[c_t])}{\sum_{c' \in \mathcal{S}(p_t)} \exp(z_{\theta,t}[c'])}$$

This guarantees **zero translation errors** across every exploration rollout, DPO pair, and inference sample.

---

## 2. Deterministic $m^1\Psi$ Biophysical Verifier ($R(y \mid x)$)

Each full-length transcript $T = \text{UTR}_5 \Vert y \Vert \text{UTR}_3$ is evaluated under an exact span-bounded Inside–Outside McCaskill partition function using $N^1$-methylpseudouridine ($\text{m}^1\Psi$) nearest-neighbor stacking parameters ($\Delta\Delta G_{37^\circ} \in [-0.56, -0.36]\text{ kcal/mol}$ per modified step):

$$Z_{\text{m}^1\Psi}(T) = \sum_{\mathcal{S}} \exp\left(-\frac{E_{\text{m}^1\Psi}(T, \mathcal{S})}{RT}\right), \qquad \Delta G_{\text{ens}} = -RT \ln Z_{\text{m}^1\Psi}(T)$$

From the Outside pass we recover exact marginal unpaired probabilities $u_i = 1 - \sum_j P(i,j)$ and form the decomposed RLVR reward:

$$R(y \mid x) = w_{\text{kozak}}\,\big(0.7\,\bar{u}_{[-18:+24]} + 0.3\,\bar{u}_{\text{AUG}}\big) + w_{\text{stab}}\,\text{clip}\!\left(\frac{-\Delta G_{\text{ens}} / |T|}{0.55}, 0, 2\right) + w_{\text{cai}}\,\text{CAI}(y) - w_{\text{gate}}\,\big(N_{\text{UUUU}} + 1.5\,N_{\text{RE}} + P_{\text{GC}}\big)$$

---

## 3. Post-Training Objectives (PEFT LoRA / DoRA)

Both post-training regimes freeze the pre-trained MLE reference policy $\pi_{\text{ref}}$ and train only low-rank PEFT adapters (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).

### A. Group Relative Policy Optimization (GRPO / RLVR)

For each prompt $x$, we draw $G$ rollouts $\{y_1, \dots, y_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$, compute deterministic verifier rewards $R_i = R(y_i \mid x)$, and form critic-free group-relative advantages:

$$A_i = \frac{R_i - \mu_G}{\sigma_G + \epsilon}$$

We minimize the clipped surrogate objective regularized by the unbiased non-negative Schulman $k_3$ KL estimator $D_{\text{KL}}^{(k_3)}(r) = e^r - r - 1 \ge 0$ with $r_t = \log\pi_{\text{ref}}(c_t) - \log\pi_\theta(c_t)$:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G L}\sum_{i=1}^{G}\sum_{t=1}^{L} \min\!\Big(\rho_{i,t} A_i,\;\text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i\Big) + \beta\, D_{\text{KL}}^{(k_3)} - \alpha\, H(\pi_\theta)$$

### B. Direct Preference Optimization (DPO)

From verifier-ranked pairs $(y_w, y_l)$ satisfying $R(y_w) - R(y_l) \ge \delta$, we optimize the closed-form Bradley–Terry preference objective:

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x,y_w,y_l)}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$
