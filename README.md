# Second-Order Actor-Critic Methods for Discounted MDPs

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.28+-0275d8.svg)](https://gymnasium.farama.org/)

This repository contains the implementation of Second-Order Actor-Critic methods (SOT-TAC) and other advanced RL optimizers for Discounted Markov Decision Processes (MDPs). The framework focuses on **Policy Hessian Decomposition** to improve sample and computational efficiency in both discrete and continuous control tasks.

---

## 📂 Repository Structure

```bash
.
├── ascent_optimizers/      # Optimization algorithms (VGA, NGA, GN1, GN2, Policy Hessian)
├── models/                 # Neural network architectures (Actor, Critic, Gaussian, etc.)
├── results/                # Directory for training data (pickles/JSON) and plots
│   ├── pickles/
│   └── plots/
├── config.yaml             # Central configuration file for environments and parameters
├── train.py                # Basic training script for single-method runs
├── sottac_train.py         # Two-timescale actor-critic training script
├── sottac_benchmark.py     # Parallel benchmarking pipeline across multiple seeds
├── flb_benchmark.py        # Benchmark script for FLB methods
├── training_plotter.py     # Utility for live plotting during training
├── sottac_plot_official_results.py  # Publication-quality result plotting
├── appendix_implementation_runtime.tex # LaTeX section for implementation details
└── README.md               # This file
```

---

## 🚀 Getting Started

### 1. Installation
Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install gymnasium torch numpy pandas pyyaml matplotlib seaborn
```

### 2. Configuration
All hyperparameters, environment settings, and optimizer selections are managed in `config.yaml`. 

Example configuration for **Humanoid-v5**:
```yaml
environment:
  name: "Humanoid-v5"
  action_space: "continuous"

optimizer:
  method: "Policy Hessian"
  # Support for Vanilla GA, Natural GA, GN1, GN2, etc.

training:
  episodes: 10000
  batch_size: 128
  model: "LinearGaussian"
```

### 3. Running Training
To train a single agent based on the current `config.yaml`:

```bash
python sottac_train.py
```

### 4. Running Benchmarks
To compare multiple methods across 5 random seeds using **parallel CPU execution**:

```bash
python sottac_benchmark.py
```
This script uses `ProcessPoolExecutor` to run independent seeds concurrently, maximizing computational throughput.

### 5. Plotting Results
Once benchmarks are complete, generate publication-ready plots:

```bash
python sottac_plot_official_results.py
```
Plots will be saved to `results/plots/`.

---

## 🧠 Optimizers Supported

The `ascent_optimizers/` module implements:
- **Vanilla GA (VGA)**: Standard First-Order Policy Gradient.
- **Natural GA (NGA)**: Natural Policy Gradient utilizing the Fisher Information Matrix.
- **GN1 / GN2**: Gauss-Newton approximations for policy optimization.
- **Policy Hessian**: Advanced second-order decomposition for stable convergence.

---

## 📊 Implementation & Runtime
For detailed information regarding the hardware setup and computational analysis used in the experiments, refer to the generated LaTeX section:
- [appendix_implementation_runtime.tex](appendix_implementation_runtime.tex)

The benchmarking pipeline is optimized for **CPU multiprocessing**, ensuring that complex second-order calculations are efficiently distributed across available cores.

---

## 📜 References
- **SOT-TAC**: Second Order Actor Critic Methods for Discounted MDPs via Policy Hessian Decomposition.
- [Full Paper PDF](Second_Order_Actor_Critic_Methods_for_Discounted_MDPs_via_Policy_Hessian_Decomposition.pdf)
