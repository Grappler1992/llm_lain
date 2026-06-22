# LAIN 3-Branch: A Text-Richness Study for Zero-Shot HOI Detection (Unseen-Verb)

This repository studies **how the textual description of a verb class affects
zero-shot Human–Object Interaction (HOI) detection**, built on top of
[LAIN (CVPR 2025)](https://arxiv.org/abs/2505.19503).

Instead of changing the trainable architecture, we change **only the class-name
text** fed to the CLIP text encoder, and ask: *does injecting structured
descriptions (pose / contact / spatial) of a verb — and especially
**differentiating** them into separate branches — improve generalization to
**unseen verbs**?*

> Setting throughout: **HICO-DET, zero-shot `unseen_verb` (UV)**, verb-level
> 117-way classifier, ResNet-50 + CLIP ViT-B/16, 20 epochs.

---

## 1. What this project adds over LAIN

We define **three text variants** of the verb class-name. The trainable
structure stays identical to LAIN, so any performance difference is attributable
to the **text content itself**.

| Variant | Idea | Class-name for `ride` | Branches |
|---|---|---|---|
| **T1** — *baseline* | Original LAIN verb sentence, **byte-identical** | `a photo of a person is riding the object` | 1 |
| **T2** — *all-appended* | T1 **+ all attributes in one sentence** | `…riding the object. Pose: seated astride, upright. Contact: legs grip, hands hold the object. Spatial: person mounted on top of the object.` | 1 |
| **T3** — *differentiated* | The 3 attributes as **separate per-aspect prompts**, combined per class | pose / contact / spatial encoded separately → combined | 3 |

**Comparison logic**
- **T1 → T2**: does simply adding LLM-written descriptions help unseen verbs? *(pure text effect)*
- **T2 → T3**: with the **same** descriptions, does **differentiating** them (encode separately, then combine) beat **merging** them into one string? *(core hypothesis)*

Because the CLIP text encoder is non-linear,
`mean(enc(pose), enc(contact), enc(spatial)) ≠ enc(pose + contact + spatial)` —
so T2 and T3 are genuinely different representations of identical information.

### Default combination = parameter-free `mean`
The main runs use `--branch_combine mean` (a param-free average across the 3
aspect embeddings). This adds **zero trainable parameters**, keeping the trainable
structure byte-identical to LAIN so the effect is **purely the text**. A learnable
`gate` combiner is available as a side ablation (`--branch_combine gate`) but is
*not* the headline setting (it adds capacity → confounds the attribution).

### Text assets
- `data/text_assets/verb_attributes.json` — 117 verbs × `{pose, contact, spatial}`.
- Generated **offline from verb semantics only** — no access to test images or
  annotations, so there is **no test-set leakage**.
- Objects kept non-specific (`"the object"`) to match the verb-level 117-way head.
- Trimmed to fit the token budget (`77 − N_CTX(36) − 2 = 39`); **0 truncation**
  (T2 max 38 tokens, T3 max 21).

---

## 2. Code changes vs. original LAIN (additive & guarded)

All changes are **additive and guarded** — nothing in the original mechanism is
modified or removed. **Running T1 makes every guard a no-op**, so T1's training
trajectory is **byte-identical to the original LAIN** (verified: ctx Δ = 0).

| File | Change | Effect on T1 |
|---|---|---|
| `utils/args.py` | New flags: `--text_variant {T1,T2,T3}`, `--text_assets_dir`, `--branch_combine {mean,gate}`, `--text_encode {step,once}` | none (defaults preserve original behavior) |
| `models/LAIN.py` | `build_detector` swaps class-names only when variant ≠ T1, sets `n_aspect`, builds optional gate; `compute_sim_scores` calls `_combine_aspects()` (no-op when `n_aspect == 1`) | no-op |
| `main.py` | `wandb.init` reads `WANDB_PROJECT` / `WANDB_RUN_GROUP` env vars (logging only) | training-irrelevant |
| `engine.py`, `CLIP/`, `datasets/`, `models/adapters.py`, `utils/hico_list.py` | **unchanged (byte-identical)** | — |
| **New files** | `utils/text_assets.py` (class-name builder), `data/text_assets/verb_attributes.json`, `scripts/verify_variants.py`, `scripts/check_design.py`, `scripts/training/run_one.sh`, `scripts/training/UV_T123_sweep.sh` | — |

> Full design rationale and decision log are in
> [DESIGN_T123.md](DESIGN_T123.md) and [T123_DECISIONS.md](T123_DECISIONS.md) (Korean).

---

## 3. Installation

```shell
conda create -n lain python=3.8.18
conda activate lain
conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install matplotlib tqdm scipy regex ftfy wandb gdown

cd pocket
pip install -e .
```

## 4. Data & pretrained weights

This repo ships **code only** — the HICO-DET images, pretrained DETR/CLIP
weights, and checkpoints are **not** included (see `.gitignore`). Place them as:

```
LAIN_3branch_4
├── hicodet
│   └── hico_20160224_det          # HICO-DET images (download separately)
└── checkpoints
    ├── pretrained_clip            # ViT-B-16.pt
    └── pretrained_detr            # detr-r50-hicodet.pth
```

Pretrained models (from the original LAIN release):
[download link](https://postechackr-my.sharepoint.com/:u:/g/personal/sosfd_postech_ac_kr/ESOQa6xOkgNJpIuP_QSlth0BcdTtCYrIy0tAqdIsf422rg?e=C80ooS).

---

## 5. Verify the design (before training)

```shell
# ctx byte-identity (T1 == original LAIN) + token budget + gate sanity (~40s)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/verify_variants.py --baseline_ctx /tmp/ctx_orig.pt
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/check_design.py
```

## 6. Training & evaluation

```shell
# single run:  run_one.sh <T1|T2|T3> <seed> <gpu>
bash scripts/training/run_one.sh T3 0 0

# full sweep: T1/T2/T3 × seeds {0,42,66} on GPU lanes 0/1/3 (nohup)
nohup bash scripts/training/UV_T123_sweep.sh > UV_T123_sweep_$(date +%Y%m%d).log 2>&1 &
```

- Outputs: `checkpoints/UV_{T1,T2,T3}_seed{0,42,66}/`
- Logs: `logs/UV_T123_sweep_<date>/`
- Per-epoch metric: `grep "full mAP" logs/UV_T123_sweep_*/T3_seed0_gpu3.log | tail`
- Final judgment uses **mean ± std over seeds 0 / 42 / 66** (unseen mAP has ±1–2 variance, so a single seed is not conclusive).

### `text_encode`: step vs once
`--text_encode step` (default) re-encodes prompts every iteration (LAIN-faithful;
the learnable CoOp ctx changes each step). `--text_encode once` encodes prompts
once with frozen CLIP and caches them (drops the learnable ctx) — this makes T3
run at ≈T1 speed. For a fair comparison, compare **within the same mode**.

---

## 7. Preliminary results — seed 0 (HICO-DET, UV)

Final epoch (epoch 20), mAP %. **Preliminary**: single seed; the paper number is
the mean over seeds 0/42/66 (runs in progress).

| Variant | full mAP | unseen | seen |
|---|:---:|:---:|:---:|
| Original LAIN (reference) | 31.90 | 26.89 | 32.72 |
| **T1** (baseline reproduction) | 31.89 | 26.06 | 32.84 |
| **T2** (all-appended) | 32.47 | 27.21 | 33.32 |
| **T3** (differentiated) | **33.07** | **27.94** | **33.90** |

- **T1 ≈ original LAIN** → the refactor does not perturb training (sanity check passes).
- Adding descriptions helps (T2 > T1); **differentiating helps most (T3 best on all three metrics)** at epoch 20.

---

## 8. Speed (measured)

| Variant | s/iter | vs T1 | per epoch |
|---|:---:|:---:|:---:|
| T1 | 1.26 | — | ~93 min |
| T2 | 1.28 | +1.9% | ~95 min |
| T3 (step + mean) | 1.56 | **+24%** | ~116 min |

T3's overhead is the **3× text encoding per step** (117 → 351 prompts), not the
visual path. Lanes run in parallel (one variant per GPU), so only the T3 lane is
slower; T1/T2 are unaffected.

---

## 9. Future direction

In T3 the 3 aspect features exist as `[3, 117, D]` right before pooling. Mean-pool
is a scaffold: a natural next step is to **fuse each aspect with the visual / HO
features** (e.g. cross-attention) instead of averaging, while keeping the
differentiated structure.

---

## Acknowledgement

This work is built directly on **[LAIN (CVPR 2025)](https://github.com/OreoChocolate/LAIN)**
— *"Locality-Aware Zero-Shot Human-Object Interaction Detection"*. LAIN itself
builds upon [ADA-CM](https://github.com/ltttpku/ADA-CM) and
[UPT](https://github.com/fredzzhang/upt). We thank the authors for releasing their code.
