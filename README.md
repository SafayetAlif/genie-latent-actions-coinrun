# Latent actions vs. true actions in a Genie-style world model (CoinRun)

Bachelor Deep Learning course project. A small-scale re-implementation of the Genie pipeline
(Bruce et al., 2024, *Genie: Generative Interactive Environments*, arXiv:2402.15391) on the Procgen game
**CoinRun**, trained on free Kaggle GPUs (2× Tesla T4). It is used to study whether the
**latent actions** that Genie learns without labels correspond to the **real game buttons**.

**Research question.** To what extent do the learned discrete latent actions match the true game actions,
and how do codebook size, controllability and code utilization influence this?

> Status (stages 1–3 complete): video tokenizer, supervised action classifier (IDM reference),
> latent action model (LAM) sweep over codebook size k ∈ {4, 6, 8, 12} × 3 seeds, dynamics models,
> and a no-training exploration of what the codes capture.

---

## Project status

| Stage | What it does | Notebook | Status |
|---|---|---|---|
| 1 | Data generation (~402k train / 40k test frames), video tokenizer (VQ, K=1024), supervised inverse-dynamics model (IDM) as the reference | [`stage1_tokenizer_and_idm.ipynb`](notebooks/stage1_tokenizer_and_idm.ipynb) | ✅ done |
| 2 | Latent action model sweep, k = 4, 6, 8, 12 × 3 seeds (12 runs); MaskGIT dynamics model per k; design checks (additive vs. prepend action, co-training, no dead-code restart) | [`stage2_lam_sweep_session1.ipynb`](notebooks/stage2_lam_sweep_session1.ipynb), [`stage2_lam_sweep_session2.ipynb`](notebooks/stage2_lam_sweep_session2.ipynb) | ✅ done (2 Kaggle sessions; session 1 hit the 9 h cap, session 2 finished the rest) |
| 3 | Exploration, no training: balanced code→action mapping, labels needed, momentum check, code–action heatmaps | [`stage3_explore.ipynb`](notebooks/stage3_explore.ipynb) | ✅ done |
| — | Cross-run statistical analysis and summary figure | [`analysis/`](analysis/) | ✅ done |
| 4 | Follow-up analyses of what the codes encode | — | ⏳ planned |

The notebooks are the **executed Kaggle versions with their outputs**, so the logs and results can be read
on GitHub without re-running anything.

## Pipeline

```
CoinRun frames (random policy, 64×64)
   │
   ├─► [1] Video tokenizer (VQ-VAE, 8×8 patches, K=1024 codes)  ── frozen after stage 1
   │
   ├─► [1] Supervised IDM (true actions)  ── reference "ceiling"
   │
   ├─► [2] Latent action model (VQ, k codes)  ── unsupervised, k ∈ {4,6,8,12}, 3 seeds each
   │
   └─► [2] MaskGIT dynamics model (tokens + latent action → next frame tokens)
           │
           └─► [2–3] Evaluation: alignment with true actions, code use, controllability (ΔPSNR)
```

## Key results (from `results/`)

| k | Balanced code→action accuracy (chance 0.167, IDM 0.497) | Action information (bits, of 2.04) | Code entropy (bits) | Codebook perplexity | ΔPSNR (dB) |
|---|---|---|---|---|---|
| 4 | 0.221 ± 0.004 | 0.067 ± 0.014 | 1.722 ± 0.213 | 3.32 ± 0.48 | 6.65 |
| 6 | 0.239 ± 0.006 | 0.062 ± 0.002 | 2.424 ± 0.065 | 5.37 ± 0.24 | 7.99 |
| 8 | 0.263 ± 0.017 | 0.080 ± 0.017 | 2.785 ± 0.046 | 6.90 ± 0.22 | 7.23 |
| 12 | 0.250 ± 0.015 | 0.078 ± 0.009 | 3.322 ± 0.106 | 10.02 ± 0.74 | 8.25 |

Mean ± std over 3 LAM seeds. ΔPSNR uses one dynamics model per k, so it is not compared across k.
Stage 1: tokenizer test PSNR **33.25 dB**, **1024 / 1024** codes used; IDM balanced accuracy **0.497**.

**Main finding (so far).** The latent actions are **controllable but not semantic**. They steer the generated
video by about 7–8 dB at every k, yet carry only about 3–4% of the information that identifies the pressed button
(mostly jump vs. no-jump). Changing the codebook size around the "true" 6 actions changes this very little.
Full analysis, statistics and limitations: [`docs/results_analysis.md`](docs/results_analysis.md).

![Results summary](figures/results_summary.png)

<details>
<summary>More figures</summary>

**Tokenizer, real vs. reconstructed (unseen levels)**
![Tokenizer reconstruction](figures/stage1_tokenizer_real_vs_reconstructed.png)

**Tokenizer training curves**
![Tokenizer training](figures/stage1_tokenizer_training_curves.png)

**Stage-2 k sweep: alignment, code use, controllability**
![k sweep](figures/stage2_k_sweep.png)

**Stage 3: do codes follow the current button, past buttons, or motion?**
![button vs motion](figures/stage3_codes_button_vs_motion.png)

**Stage 3: which codes go with which action (seed 0)**
![lift heatmaps](figures/stage3_code_action_lift_heatmaps.png)
</details>

## Deviations from Genie

1. The LAM and the dynamics model are trained separately (LAM first, then dynamics on the frozen LAM), not together.
   Genie stops the gradient from the dynamics model into the latent actions. A co-trained k=6 run was added as a check.
2. Dead-code restart is used in the VQ layers. Without it the LAM collapses to a single code (`lam_k6_s0_norestart`).
3. Training uses fp16 with a gradient scaler, not bfloat16, because the T4 GPU does not support bfloat16.
4. The models are smaller and the dataset is ≈400k frames, not 10M.

## Repository structure

```
notebooks/          executed Kaggle notebooks (stage 1, stage 2 sessions 1–2, stage 3)
src/                genie.py (models + training), evaluate.py (metrics), gen_data.py (CoinRun data)
                    – exact code written by the notebooks' %%writefile cells (identical in all stages)
analysis/           scripts that build the cross-run tables and the summary figure from results/
results/stage1/     tokenizer + IDM test metrics (results.json)
results/stage2/     lam_summary.csv, control_summary.csv, k6_checks.csv
results/stage2/eval per-run evaluation JSONs (19 runs)
results/stage2/logs per-run training logs (.log.jsonl, .stdout)
results/stage3/     exploration tables
results/analysis/   analysis_by_k.csv, analysis_per_run.csv, analysis_trend_tests.csv
figures/            all figures used above
docs/               project proposal, gap analysis, results analysis
```

## How to reproduce

**Training (stages 1–3).** Run on Kaggle with GPU T4 ×2. Each stage notebook writes the code in `src/` and installs
`procgen==0.10.7` in a separate Python 3.10 environment, because procgen does not install on newer Python versions.
Each later stage uses the previous stage's notebook output as its input.
Approximate run times: stage 1 ≈ 4.4 h; stage 2 ≈ 9 h + 4.6 h; stage 3 runs evaluation only.

**Analysis (no GPU).** From the repository root:

```bash
pip install -r requirements.txt   # analysis only needs numpy, pandas, scipy, statsmodels, matplotlib
python analysis/make_table_by_k.py
python analysis/make_table_per_run.py
python analysis/make_trend_tests.py
python analysis/make_summary_figure.py
```

## Model checkpoints

The trained weights are **not** in this repository. Each checkpoint is about 108 MB, and GitHub rejects files
over 100 MB. They are kept in the Kaggle notebook outputs:

- Stage 1 (tok.pt, idm.pt): `<add Kaggle link>`
- Stage 2 (lam_k*_s*.pt, dyn_k*_p0.pt, co_k6_s0.pt): `<add Kaggle link>`
- Stage 3: `<add Kaggle link>`

## Reference

Bruce, J., et al. (2024). *Genie: Generative Interactive Environments.* ICML 2024. arXiv:2402.15391.
