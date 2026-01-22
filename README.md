# Reinforcement Learning: Actor–Critic Variants and REINFORCE

This repository contains the implementation and experimental evaluation of **policy-gradient-based reinforcement learning algorithms**, developed as part of a Reinforcement Learning assignment. The project focuses on **REINFORCE** and multiple **Actor–Critic** variants, including ablation studies and a bonus architecture using a shared Actor–Critic network.

The codebase supports systematic experimentation, comparison, and visualization of learning performance across different algorithmic configurations.

---

## Algorithms Implemented

### 1. REINFORCE (Policy Gradient)

* Monte Carlo policy gradient method
* Uses episodic returns for gradient estimation
* Optional entropy regularization for exploration

### 2. Actor–Critic Variants

The following Actor–Critic configurations are implemented and compared:

* **Actor–Critic with Baseline**
  Uses a learned value function as a baseline to reduce variance.

* **Actor–Critic with Bootstrapping**
  Uses n-step bootstrapped targets for value estimation.

* **Actor–Critic with Baseline + Bootstrapping**
  Combines both variance reduction (baseline) and bootstrapped value targets.

### 3. Bonus: Shared Actor–Critic Network

* Actor and Critic share common hidden layers
* Separate output heads for policy logits and value prediction
* Evaluated independently using a dedicated experiment script

---

## Repository Structure

```
.
├── ActorCriticBootBase.py          # Actor–Critic with baseline + bootstrapping
├── ActorCriticOnlyBoot.py          # Actor–Critic with only bootstrapping
├── ActorCriticWithtBase.py         # Actor–Critic with only baseline
├── Pol_Grad_Reinforce.py           # REINFORCE implementation
│
├── ActorCriticBonus.py             # Bonus: shared Actor–Critic network
├── AgenActorCriticBonus.py         # Bonus Actor–Critic network definition
│
├── Experiment_mod.py               # Runs all standard experiments
├── Experiment_mod_Bonus.py         # Runs bonus experiment
│
├── Helper.py                       # Plotting, smoothing, utilities
├── Reinforcement Learning Assignment 3 Report.pdf
└── README.md
```

---

## Experimental Pipeline

### Standard Experiments

The script `Experiment_mod.py`:

* Runs all standard algorithms under identical conditions
* Supports ablation studies
* Handles:

  * Evaluation intervals
  * Averaging over repetitions
  * Learning curve smoothing
* Produces comparative learning curve plots

Algorithms compared:

* REINFORCE
* Actor–Critic (Baseline)
* Actor–Critic (Bootstrapping)
* Actor–Critic (Baseline + Bootstrapping)

### Bonus Experiment

The script `Experiment_mod_Bonus.py`:

* Evaluates the **shared-network Actor–Critic** architecture
* Uses the same evaluation and plotting framework
* Generates a dedicated performance plot

---

## How to Run

The default parameters present in the Experiment_mod.py and Experiment_mod_bonus.py files are:-
1) Episodes = 1000
2) max_episode_length = 10000
3) Smoothing window = 7

The default parameters present in the remaining code files are:-
1) no. of episodes for evaluation = 30
2) max_episode_length = 10000


When running the Experiment_mod.py and Experiment_mod_bonus.py file, please keep the remaining code files in the same directory.

Running the Experiment_mod.py file will give the results obtained in the Ablation study.

Running the Experiment_mod_bonus.py file will give the results obtained in the additional experiment.

### 1. Install Dependencies

```bash
pip install gymnasium numpy torch matplotlib scipy pygame
```

### 2. Run Standard Experiments

```bash
python Experiment_mod.py
```

This will:

* Train all standard algorithms
* Plot and save learning curves

### 3. Run Bonus Experiment

```bash
python Experiment_mod_Bonus.py
```

---

## Key Hyperparameters

* **Discount factor (γ):** 1.0
* **Learning rate:** 0.001
* **Entropy regularization:** 0.01
* **Evaluation interval:** 100 episodes
* **Maximum episode length:** 10,000 steps

These can be modified directly in the experiment scripts.

---

## Visualization

All learning curves are generated using the `Helper.py` module, which provides:

* Learning curve plotting
* Savitzky–Golay smoothing
* Axis scaling and figure export

Plots are saved automatically as `.png` files.

---

## Report

The accompanying PDF report:

* Explains algorithmic design choices
* Discusses variance reduction techniques
* Analyzes experimental results
* Compares learning stability and convergence

---

## Notes

* The code is designed for clarity and experimentation rather than maximum performance
* Plotting can be slow; disable plotting when running many repetitions
* Random seeds are not fixed by default

---

## Author

Manasvi Kumar

---

## License

This project is intended for academic use only.
