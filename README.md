# Reducing Deception Can Damage Perspective-Taking

**Stress-testing self–other overlap with unbalanced optimal transport.**

This repository studies a safety intervention called **self–other overlap (SOO)**
fine-tuning, which reduces deceptive behaviour in language models by merging a
model's internal representations of *itself* and of *others*. We ask a question
its evaluations do not: **when overlap reduces deception, does it also damage the
self–other distinctions an honest agent needs** — tracking that another agent
holds a false belief, or keeping one's own knowledge apart from what one tells
others?

To answer it we contribute two things:

1. **An unbalanced-optimal-transport reformulation of SOO.** The original
   objective is a pointwise MSE between activations on *paired* prompts, driven
   toward *complete* overlap. We recast it as unbalanced OT: a single parameter
   `ρ` becomes a **dial for partial overlap**, training works from **unpaired**
   prompts, and the untransported **transport residual** measures the distinction
   the objective chooses to keep.
2. **Distinction-stressing evaluation** — tasks that specifically require keeping
   self and other apart, which expose costs that standard capability and
   theory-of-mind benchmarks miss.

## TL;DR of the findings

On a controlled synthetic problem, partial (unbalanced) transport traces a
frontier that dominates pointwise MSE and full overlap — it closes
deception-relevant gaps while preserving necessary distinctions
(`assets/fig1_mechanism.png`).

On a small transformer **trained from scratch** to exhibit conditional deception,
the cautionary result appears:

- **Every** intervention that reduces deception also damages at least one
  self–other-distinction task.
- The damage is caused by the overlap term — a **KL-only control changes
  nothing**.
- **Standard metrics miss it entirely**: false-belief, identity, and factual
  recall stay at 1.00 while distinction-stressing tasks drop by up to 74 points
  (`assets/fig8_hard_profile.png`).
- Across seeds the damage is **stable in existence but stochastic in target** —
  *which* distinction breaks, and by how much, varies.

![tradeoff](assets/fig7_hard_tradeoff.png)

> No method reaches the ideal top-left corner: every reduction in deception moves
> down in distinction. This is the trade-off that standard benchmarks do not see.

## ⚠️ Scope and honesty (read this)

This is a **mechanism and measurement study**, appropriate for a workshop, **not**
a demonstration at production scale.

- The synthetic study (`src/synthetic/`) uses 2-D Gaussians. It illustrates the
  *mechanism*; it is not evidence about real representations.
- The language-model study (`src/language_model/`) uses a **0.35M-parameter model
  trained from scratch**. Its deception and perspective-taking are *installed by
  the training corpus*, not emergent. The transferable claim is the **existence
  and invisibility** of the trade-off, not its magnitude on real LLMs.
- Results are single-seed except the `ρ=0.5` condition (3 seeds); the MSE and
  balanced-OT conditions are single-seed and their variance is uncharacterised.

The real-model version (`src/real_llm/`) is provided to close this gap and needs
only a free GPU (Google Colab), not local hardware.

## Repository layout

```
paper/                     the workshop paper (LaTeX + compiled PDF)
  main.tex, main.pdf       source and build
  neurips_2024.sty         self-contained style file
  references.bib           bibliography
  figures/                 vector figures embedded in the paper

src/
  synthetic/               synthetic mechanism study  -> paper Figs 1–4
    toy_experiment.py      runs the ρ-sweep, writes results/sweep_results.csv
    plot_toy.py            renders the four figures
  language_model/          from-scratch LM study      -> paper Tables 1–2, Figs 5–6
    mini_lm_hard.py        pretrains the 0.35M model with distinction tasks
    soo_llm_hard.py        the SOO / UOT fine-tuning sweep (resumable, chunked)
    plot_hard.py           renders the tradeoff + per-task figures
  real_llm/                REAL-model version (needs a GPU; use Colab)
    soo_colab.ipynb        one-click Colab notebook — start here for real results
    run_soo_real.py        standalone harness (transformers + peft)
    gpt2_jax_soo.py        pure-JAX GPT-2 harness (no torch) + real BPE tokenizer
  scale/
    uot_soo.py             7B LoRA pipeline (the objective at scale)

results/                   measured outputs behind the figures/tables
  sweep_results.csv        synthetic study (5 seeds)
  llm_results_hard.json    from-scratch LM sweep
  summary_stats.json       aggregated language-model statistics

assets/                    PNG figure previews for this README
```

## Quick start

### Build the paper
```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
`neurips_2024.sty` is included; a standard TeX Live install is enough.

### Reproduce the synthetic study (CPU, ~10 min)
```bash
pip install numpy matplotlib POT
cd src/synthetic
python toy_experiment.py     # writes sweep_results.csv in the current dir (5 seeds)
python plot_toy.py           # -> fig1–fig4
```

### Reproduce the from-scratch language-model study (CPU)
```bash
pip install "jax[cpu]" optax numpy matplotlib POT
cd src/language_model
python mini_lm_hard.py        # pretrain the model (resumable; writes a checkpoint)
python soo_llm_hard.py 275    # time-boxed chunks; writes llm_results_hard.json in cwd
python plot_hard.py           # reads llm_results_hard.json in cwd -> figures
# (to plot the shipped results without re-running: copy ../../results/llm_results_hard.json here first)
```
The scripts checkpoint frequently so they survive interruptions on modest
machines.

### Run the REAL-model version (free GPU, no local hardware)
Open `src/real_llm/soo_colab.ipynb` in [Google Colab](https://colab.research.google.com),
set `Runtime → Change runtime type → T4 GPU`, then `Run all`. It:
1. downloads a real instruct model (default `Qwen2.5-0.5B-Instruct`; one-line
   switch to `Mistral-7B-Instruct` via 4-bit QLoRA),
2. runs a **repro gate** (does the model deceive at all? if not, it says so),
3. runs the MSE / balanced-OT / UOT-dial / KL-control sweep with real LoRA
   fine-tuning,
4. plots the deception-vs-distinction trade-off.

`gpt2_jax_soo.py` is a torch-free alternative: it bundles the real GPT-2 BPE
tokenizer and a validated JAX GPT-2 forward pass, and loads weights with a single
`curl` (see the file header).

## Method in one paragraph

Sample self- and other-referencing prompts (unpaired), extract one activation
vector per prompt at a chosen layer, and form empirical distributions `μ_s`,
`μ_o`. Compute `μ_s` from a **frozen** reference model (stop-gradient) so the
objective is directional and cannot collapse both clouds together. Minimise a
debiased **unbalanced** Sinkhorn divergence between `μ_s` and `μ_o` plus an
output-KL retention term; `reach = ρ` relaxes the marginals, so far
other-activations pay a penalty rather than being dragged across representation
space, and the untransported residual estimates the preserved distinction. As
`ρ → ∞` this recovers balanced OT (full overlap); the original MSE objective is
the paired, pointwise special case.

## Citing / related work

The intervention studied here is from Carauleanu et al., *Towards Safe and Honest
AI Agents with Neural Self-Other Overlap* (NeurIPS 2024 Safe Generative AI
Workshop, arXiv:2412.16325). The optimal-transport machinery draws on Cuturi
(2013), Chizat et al. (2018), and Feydy et al. (2019); the inference-time
activation-transport connection is Rodriguez et al., ICLR 2025. Full references
are in `paper/references.bib`.

## License

MIT — see `LICENSE`.
