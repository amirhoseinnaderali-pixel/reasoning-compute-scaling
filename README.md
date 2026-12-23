# How Should Small Language Models Think?

## Reasoning Strategies Under Constrained Compute

This notebook studies how a **frozen Qwen2.5-3B-Instruct model** uses additional inference-time computation to solve mathematical problems. It compares 20 reasoning strategies and five controls under explicit token and compute budgets.

The focus is the trade-off between answer quality and the resources required to produce it—not model training. The experiment uses no training labels, reward model, external judge, or external generation service.

## Research questions

- Which strategies improve answer accuracy for a fixed compute budget?
- Does search outperform independent sampling, and when do revisions help or hurt?
- Can memory or adaptive allocation improve results without disproportionate cost?
- Do strategy rankings persist across budgets, difficulty levels, and robustness checks?

## Notebook and setup

Open [`reasoning_compute_scaling.ipynb`](./reasoning_compute_scaling.ipynb) in a GPU-enabled Jupyter environment. The notebook bootstraps the Python modules and tests embedded in its cells, installs the listed dependencies, downloads the model and datasets, and stores experiment artifacts in `reasoning-compute-results`.

The notebook is configured for Kaggle. Enable Internet and use two T4 GPUs for the intended setup. The default `PRESET = 'smoke'` is a small pipeline check; choose a larger preset for a research run. Keep the preset's default schedules and overrides consistent when comparing methods.

Key settings near the top of the notebook include `PRESET`, `METHODS`, `SEEDS`, `BUDGET`, `NUM_GPUS`, and `BATCH_SIZE`. Results can be resumed from an existing output directory.

## Benchmarks and methods

The default experiment uses MATH-500 and a development split from MATH-lighteval. Extended presets also support GSM8K, GSM-Symbolic, AIME 2024, and AIME 2025.

The 20 methods (`M01`–`M20`) cover direct solving, sampling and voting, answer verification, iterative revision, tree search, Monte Carlo Tree Search, memory, and adaptive strategies. Five controls (`C01`–`C05`) support comparisons and analyses. The model remains frozen throughout.

## Understanding the results

Each completed trial records the selected answer, correctness, validity, method, dataset, seed, budget, token usage, model calls, GPU time, peak memory, and other run metadata. The analysis produces CSV summaries and plots, including:

- `summary.csv` — aggregate performance and resource use.
- `paired.csv` — paired method comparisons, with uncertainty estimates and multiple-comparison adjustment.
- `matched.csv` — comparisons matched on realized compute cost.
- `selectors.csv`, `robustness.csv`, and `transitions.csv` — selection behavior, robustness checks, and answer changes during reasoning.

These are meant to be read together: accuracy describes answer quality, while token usage, GPU time, and memory show the cost of achieving it. The paired and matched analyses help distinguish a genuinely better strategy from one that simply spends more compute.

**The outputs currently saved in the notebook are only a smoke-test snapshot:** three development questions, 20 methods, and a 1,024-token budget. This is useful for checking that the pipeline runs, but it is far too small to support reliable rankings or research conclusions. The embedded research report is still pending a full run; no final benchmark findings are claimed here.

## Data and model

The notebook loads datasets from Hugging Face and uses `Qwen/Qwen2.5-3B-Instruct`. Check the current dataset terms and model license before use. The project does not redistribute those datasets or model weights.
