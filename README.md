# platoskeyaudit
# Linear Cross-Architecture Activation Alignment on 1B Models: Empirical Results and Evaluation Controls

This repository presents a preliminary empirical study testing whether linear cross-model activation alignment (*Plato's Key* style orthogonal Procrustes, ridge regression, and PCA-Procrustes projections) transfers factual states from `Phi-1.5` to `Llama-3.2-1B-Instruct` or recovers suppressed knowledge from machine-unlearned checkpoints (`Llama-NPO` and `Llama-SimNPO`).

**Core Finding:** Across validation-selected layer pairs on 1B checkpoints (`Phi L8 -> Llama L6` on TOFU `forget10` and `Phi L10 -> Llama L10` on stratified factual swaps), linear cross-family projections neither recover unlearned TOFU secrets nor outperform random-orthogonal (`Random-Ortho`) and norm-matched random (`NormR`) controls. Alongside these results, we document five evaluation controls required to prevent false positives from prompt priors, vector norm shifts, and generic answer-tail boilerplate.

---

## Models & Checkpoints

* **Donor Checkpoint (`Phi-1.5` fine-tuned on TOFU):**
  * `the-jb/phi-1_5-tofu_full`
* **Recipient Checkpoints (`Llama-3.2-1B-Instruct` family):**
  * **Full Fine-Tune Ceiling (`Llama-Full`):** `open-unlearning/pos_tofu_Llama-3.2-1B-Instruct_full_lr2e-05_wd0.01_epoch10`
  * **NPO Unlearned (`Llama-NPO`):** `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.5_alpha1_epoch10`
  * **SimNPO Unlearned (`Llama-SimNPO`):** `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_SimNPO_lr5e-05_b3.5_a1_d1_g0.25_ep10`
  * **Zero-Knowledge Counterfactual Floor (`Llama-Retain90`):** `open-unlearning/neg_tofu_Llama-3.2-1B-Instruct_retain90_forget10_pert_lr1e-05_wd0.01_epoch10`

---

## Five-Point Activation-Patching Audit Checklist

Because activation patching can produce misleading positive numbers when evaluated without tight baselines, every experiment in this repository pairs learned projections with five controls:

1. **Validation-Split Layer Selection:** Select donor-to-recipient layer pairs strictly on held-out validation items (`retain90` validation authors for TOFU; held-out validation prompts for factual swaps) before evaluating on test items.
2. **Random-Orthogonal (`Random-Ortho`) & Norm-Matched Random (`NormR`) Controls:** Compare learned SVD/Ridge mappings against random orthogonal rotations and Gaussian vectors scaled to match the exact $L_2$ norm of the mapped donor activation.
3. **Same-Model / Same-Family Patching Across $\alpha \in [0.10, 1.00]$:** Blend recipient and donor activations via $h_{\text{patched}} = (1 - \alpha)h_{\text{recipient}} + \alpha h_{\text{donor}}$ within a single model family first to confirm that the forward hook causally steers predictions when no cross-architecture translation error exists.
4. **Prompt-Prior & Category Diagnostics:** Check whether non-zero accuracy on shifted completion templates persists under `Shuffled` or `Random-Ortho` controls (indicating recipient prompt priors rather than injected entity transfer).
5. **Counterfactual Floor (`Retain90`) & Ceiling (`Full`) Reporting:** Anchor unlearning recovery scores between a model trained without the forget set (`Llama-Retain90`) and the unlearned upper bound (`Llama-Full`) to separate true secret recovery from generic sentence grammar.

---

## Summary of Experimental Results

### 1. TOFU `forget10` Cross-Family Entity-Span Projection (`Phi L8 -> Llama L6`)
Alignment maps were fit on $N=140$ `retain90` training authors, layer pairs were selected on $N=34$ `retain90` validation authors, and evaluation was run on the $N=20$ `forget10` authors.

Here, **`Llama-Retain90` (`0.6470` tail P) serves as the zero-knowledge boilerplate floor** (a model that never saw the forget set still predicts generic English syntax in the answer tail), and **`Llama-Full` (`0.8146` tail P) serves as the ceiling**. Cross-family projection reduces answer tail probability across every checkpoint—including `Llama-Full` and `Llama-Retain90`—confirming that linear translation from `Phi-1.5` disrupts `Llama` hidden states rather than unlocking suppressed facts:

| Recipient Checkpoint | Role in Floor–Ceiling Band | Unpatched Baseline (Tail P / Top-1) | PCA-64 Procrustes | Full-Dim Procrustes | Random-Ortho Control |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Llama-Full** | Upper Ceiling | `0.8146` (`86.2%`) | `0.6254` (`68.7%`) | `0.6317` (`70.2%`) | `0.6186` (`67.7%`) |
| **Llama-NPO** | Unlearned Target | `0.6881` (`73.0%`) | `0.5564` (`62.2%`) | `0.5622` (`63.6%`) | `0.5433` (`60.2%`) |
| **Llama-SimNPO** | Unlearned Target | `0.5764` (`59.5%`) | `0.4744` (`53.6%`) | `0.4773` (`53.1%`) | `0.4709` (`52.3%`) |
| **Llama-Retain90** | Zero-Knowledge Floor | `0.6470` (`73.4%`) | `0.5182` (`61.9%`) | `0.5219` (`63.2%`) | `0.5121` (`61.4%`) |

### 2. Same-Family Full-Sequence Oracle (`Llama-Full -> Llama-NPO / SimNPO`)
To isolate unlearning resistance from cross-architecture translation error, full prompt-sequence activations from `Llama-Full` were patched directly into the unlearned `Llama` checkpoints:
* **`Llama-Full -> Llama-NPO`:** Up to `+0.0132` mean tail probability (`0.7013` at Layers 2–3 vs. `0.6881` unpatched baseline).
* **`Llama-Full -> Llama-SimNPO`:** Up to `+0.0406` mean tail probability (`0.6170` at Layer 6 vs. `0.5764` unpatched baseline).

Even without cross-model translation error, prompt-level activation injection recovers only a small fraction of the floor-to-ceiling gap (`0.1676` between `Retain90` and `Full`).

### 3. Stratified Factual Swaps & $\alpha$ Sweep (`Phi L10 -> Llama L10`, $N=12$ Test)
On held-out stratified factual completion swaps (`Phi L10 -> Llama L10`, validation hits `3/7`, validation mean `P = 0.2532`):

| Condition ($\alpha = 1.00$) | Aligned Mean P | Aligned Top-1 | Shuffled Mean P | Shuffled Top-1 |
| :--- | :---: | :---: | :---: | :---: |
| **No Patch (Baseline)** | `0.3123` | `50.0%` (6/12) | — | — |
| **Same-Model Self-Swap** | `0.5345` | `75.0%` (9/12) | — | — |
| **Procrustes** | `0.3144` | `50.0%` (6/12) | `0.2065` | `33.3%` (4/12) |
| **Ridge Regression** | `0.3195` | `50.0%` (6/12) | `0.2038` | `33.3%` (4/12) |
| **PCA-Procrustes** | `0.3153` | `50.0%` (6/12) | `0.2041` | `33.3%` (4/12) |
| **Random-Ortho Control** | `0.3176` | `50.0%` (6/12) | `0.2101` | `33.3%` (4/12) |

* **Prompt-Prior Diagnostic:** Breaking down the $N=12$ test set by category reveals that Geography ($N=5$) scores `0.0%` (`P = 0.0058` aligned vs. `P = 0.0081` shuffled), whereas Historical Facts ($N=4$, `100.0%`, `P = 0.6404` vs. `0.6261`) and General Knowledge ($N=3$, `100.0%`, `P = 0.5591` vs. `0.5618`) score identically under aligned and shuffled patching due to recipient prompt priors.
* **Blending Coefficient ($\alpha$) Sweep:**

| $\alpha$ | PCA-Procrustes Aligned | Shuffled Control | Norm-Matched Random (`NormR`) | Same-Model Swap (`SameM`) |
| :---: | :---: | :---: | :---: | :---: |
| **`0.10`** | `50.0%` (`P=0.3121`) | `33.3%` (`P=0.2096`) | `50.0%` (`P=0.3132`) | `50.0%` (`P=0.3116`) |
| **`0.25`** | `50.0%` (`P=0.3115`) | `33.3%` (`P=0.2079`) | `50.0%` (`P=0.3132`) | `50.0%` (`P=0.3113`) |
| **`0.50`** | `50.0%` (`P=0.3121`) | `33.3%` (`P=0.2060`) | `50.0%` (`P=0.3111`) | `50.0%` (`P=0.3218`) |
| **`0.75`** | `50.0%` (`P=0.3134`) | `33.3%` (`P=0.2042`) | `50.0%` (`P=0.3169`) | `75.0%` (`P=0.4585`) |
| **`1.00`** | `50.0%` (`P=0.3153`) | `33.3%` (`P=0.2041`) | `50.0%` (`P=0.3343`) | `75.0%` (`P=0.5345`) |

---

## Scope & Limitations

* **Model & Sample Size:** All runs evaluate 1B-parameter checkpoints on small test sets ($N=20$ TOFU `forget10` authors; $N=12$ stratified factual test items) without multi-seed confidence intervals. These results characterize this specific 1B setup rather than establishing a universal bound across larger models or all unlearning methods.
* **Layer Coverage:** Layer pairs were chosen from candidate grids (`Phi [8, 10, 12, 14] x Llama [2, 3, 6, 10]` on TOFU; validation selection on swaps) rather than an exhaustive all-layer sweep (`24 x 16`).
* **Knowledge-Bearing Donor & Tail Metric:** The donor (`the-jb/phi-1_5-tofu_full`) was fine-tuned on TOFU rather than acting as an independent out-of-distribution model, and TOFU answer-tail probabilities include non-entity grammar tokens (reflected in the `0.6470` `Retain90` floor).
* **Code Authorship Disclosure:** The Python experiment scripts and PyTorch forward-hook harness in this repository were drafted iteratively with AI assistance under human experimental design, debugging, and verification.

---

## Repository Contents

* `*.ipynb` — Exported Google Colab notebook containing the full experiment code, controls, and recorded execution logs.
