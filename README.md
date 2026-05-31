# Learned Sparsity for Representation Fine-Tuning (L0-Gated DiReFT)

Parameter-efficient fine-tuning of GPT-2 that learns **which representation
interventions are worth keeping**. This project extends
[DiReFT](https://arxiv.org/abs/2404.03592) (Direct Representation Fine-Tuning)
with differentiable **L0 regularization** via
[Hard Concrete gates](https://arxiv.org/abs/1712.01312), so the model prunes
unhelpful interventions during training instead of fixing their number by hand.

Across sonnet generation and paraphrase detection, the gated model matches
ungated DiReFT within seed noise while learning to switch off **53–55%** of the
interventions — and beats a parameter-matched baseline at the same budget.

📄 **[Full writeup (PDF)](paper/sparse_reft.pdf)**

> Built on the Stanford CS 224N default final project scaffolding (a from-scratch
> GPT-2 implementation). The representation-tuning method, sparsity gating,
> experiments, and analysis in this repo are my own work.

## Motivation

DiReFT learns low-rank edits to a frozen model's hidden states at a *fixed* set
of token positions and layers. Choosing how many interventions to apply, and
where, is a manual hyperparameter — too few underfits, too many wastes
parameters and risks overfitting on small datasets.

Instead, this project attaches a learnable **stochastic gate** to every
intervention and adds an L0 penalty (expected number of active gates) to the
loss. Training then jointly optimizes the task objective and the gate budget,
producing a sparse subset of interventions automatically. Sweeping the λ penalty
traces out a Pareto frontier between task accuracy and sparsity, and the gap to
the ungated baseline measures the *cost of sparsity*.

## Method

A low-rank intervention edits the residual stream at selected positions:

```
h' = h + g · W2 (W1 h + b1)          W1 ∈ R^{r×d},  W2 ∈ R^{d×r},  W2 init 0
```

- **DiReFT** (`direft.py`): the edit is always applied (`g = 1`) at a fixed set
  of prefix and prompt-relative suffix positions.
- **L0-gated DiReFT** (`hard_concrete_direft.py`): each intervention gets a
  Hard Concrete gate `g ∈ [0, 1]`. The expected L0 norm `Σ P(g > 0)` is
  differentiable and added to the loss; at eval, gates are deterministic and
  near-zero gates contribute nothing.

Implementation details that mattered:

- **Separate gate learning rate** (`gate_lr_mult`). Sharing the base LR leaves
  `log_alpha` too slow to move within the available steps; the convergence bound
  is `min steps ≈ 3 / (base_lr × mult)`, so short runs (sonnets, ~500 steps)
  need a large multiplier and long runs (paraphrase, ~9k steps) don't.
- **Normalized L0 penalty.** Summed over all gates the penalty dwarfs the
  cross-entropy loss; dividing by the gate count keeps λ interpretable and
  comparable across configs.
- **Warmup before gating.** `W2` is zero-initialized (so the intervention starts
  as a no-op); applying the L0 pressure before the task gradient has shaped the
  interventions collapses every gate to zero. A short warmup avoids the
  cold-start.
- **Prompt-relative suffix positions** so interventions land at consistent
  offsets from the generated continuation rather than absolute sequence indices.

## Results

GPT-2 small, rank-4 interventions, mean ± std over seeds 11711–11713.

### Sonnet generation (ChrF)

| Model                | ChrF          | Sparsity | Learned params |
|----------------------|---------------|----------|----------------|
| Frozen GPT-2         | 39.50 ± 0.6   | —        | 0              |
| Small DiReFT         | 40.96 ± 0.2   | —        | 150K           |
| DiReFT               | 41.28 ± 0.2   | —        | 295K           |
| **L0-DiReFT (λ=1.5)**| **41.23 ± 0.57** | **53.5%** | **98K**     |
| Full fine-tune       | 41.70 ± 0.3   | —        | 124M           |

L0-DiReFT matches ungated DiReFT within seed noise (41.23 vs 41.28) using ~1/3
of the parameters, and beats the parameter-matched Small DiReFT baseline by
+0.57 ChrF. Full fine-tuning scores marginally higher but trains 124M
parameters — three orders of magnitude more. Scaling to GPT-2 large lifts
L0-DiReFT to ChrF 42.11.

Sweeping λ shows the accuracy/sparsity tradeoff is smooth and stable — quality
holds nearly flat as sparsity climbs:

<p align="center">
  <img src="paper/figures/sonnet_pareto.png" width="60%" alt="Sonnet ChrF vs. sparsity Pareto frontier over lambda">
</p>

The learned gates are also interpretable. The heatmap below shows which
(layer, position) interventions stay active after training — early prefix
positions and deeper-layer suffix positions carry the load, while most others
switch off:

<p align="center">
  <img src="paper/figures/heat/sonnet/l0_reft-s11711-lam1.5-gate_heatmap.png" width="60%" alt="Active interventions by layer and position after training">
</p>

### Paraphrase detection (Quora, dev accuracy)

| Model                | Accuracy        | Sparsity | Learned params |
|----------------------|-----------------|----------|----------------|
| Frozen               | 0.666 ± 0.003   | —        | 1.5K           |
| Small DiReFT         | 0.844 ± 0.001   | —        | 150K           |
| DiReFT               | 0.856 ± 0.003   | —        | 295K           |
| **L0-DiReFT (λ=0.3)**| **0.852 ± 0.003** | **55%** | **130K**       |
| Full fine-tune       | 0.898 ± 0.001   | —        | 124M           |

Same pattern: L0 gating removes 55% of interventions at a 0.004 accuracy cost
relative to ungated DiReFT. λ sweeps trace a stable accuracy/sparsity Pareto
frontier on both tasks (`run_sonnet.sh`, `run_paraphrase.sh`, `plot_results.py`).

## Repository layout

| File | Purpose |
|------|---------|
| `direft.py` | Ungated low-rank representation intervention |
| `hard_concrete_direft.py` | L0-gated intervention + Hard Concrete gates |
| `reft.py` | `ReftCfg`: method registry, freezing, L0 penalty, gate optimizer groups |
| `reft_analysis.py` | Sparsity reporting, gate heatmaps, intervention-scale plots |
| `sonnet_generation.py` | Sonnet generation experiment (autoregressive LM) |
| `paraphrase_detection.py` | Paraphrase detection experiment (cloze classification) |
| `plot_results.py`, `generate_tables.py` | Figures and result tables |
| `run_sonnet.sh`, `run_paraphrase.sh` | Full experiment + Pareto sweeps |
| `models/`, `modules/`, `optimizer.py` | From-scratch GPT-2 (attention, layers, AdamW) |

## Setup

```bash
conda env create -f env.yml
conda activate cs224n_dfp
```

## Running

Each task supports five methods via `--method`: `frozen`, `small_reft`,
`full_ft`, `reft` (ungated DiReFT), `l0_reft` (L0-gated DiReFT). Sensible
hyperparameters per method are set automatically; `--l0_lambda` overrides the
sparsity penalty for Pareto sweeps.

```bash
# Sonnet generation, L0-gated DiReFT
python sonnet_generation.py --use_gpu --method l0_reft --seed 11711

# Paraphrase detection, ungated DiReFT baseline
python paraphrase_detection.py --use_gpu --method reft --seed 11711

# Full experiment grid + Pareto sweep over lambda
./run_sonnet.sh
./run_paraphrase.sh
```

### Reproducing the paper

The reported results use a few settings that differ from the current code
defaults — pass these flags explicitly to match the paper:

- **Epochs:** the paper trains for 10 epochs; the default is 30. Add `--epochs 10`.
- **Sonnet λ:** the headline sonnet result uses `--l0_lambda 1.5` (the default is 2.5).
- **Small DiReFT positions:** the paper's `small_reft` uses prefix `[0,1]` /
  suffix `[-2,-1]` (4 interventions, 150K params); `reft.py` currently configures
  `[0]` / `[-1]` (2 interventions). Adjust `reft.py` to reproduce the Small DiReFT row.
- Common: GPT-2 small, rank 4, batch size 8, seeds 11711/11712/11713.

## Data

The Shakespeare sonnet corpus (`data/sonnets*.txt`) is included. The larger
classification datasets (Quora paraphrase, SST, CFIMDB) are distributed through
CS 224N and are not redistributed here — drop the corresponding CSVs into
`data/` to reproduce those experiments.

## Acknowledgement

The GPT-2 scaffolding is adapted from the Stanford CS 224N default final project,
itself derived from the [`transformers`](https://github.com/huggingface/transformers)
library ([Apache License 2.0](./LICENSE)).
