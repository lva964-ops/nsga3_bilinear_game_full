# NSGA‑III with Bilinear Game for Cybersecurity Selection in University DCN

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository contains the complete implementation of the multi‑criteria optimization model described in the paper:

> **"Multi-criteria optimization for selecting an information security system for a university’s distributed computing network based on NSGA-III"**  


The code integrates **NSGA‑III** with a **bilinear quality game** to balance three conflicting objectives:
- Minimize **cost** of security mechanisms (incorporating game‑theoretic equilibrium)
- Maximize **performance** of the distributed computing network (DCN)
- Minimize **residual risk** after deploying countermeasures

A key novelty is the explicit solution of the **bilevel game** between the Defender (university) and the Attacker (cyber threat), with visualisation of the **saddle point** as the intersection of hyperplanes.

## ✨ Features
- ✅ **Full bilinear game solver** using linear programming (`scipy.optimize.linprog`) – finds mixed strategies for both players and the game value.
- ✅ **Intersection of hyperplanes** – 3D surface plot of the payoff function and contour lines with the marked saddle point (Nash equilibrium).
- ✅ **NSGA‑III implementation** (non‑dominated sorting, reference‑point‑based selection) tailored for three objectives.
- ✅ **Game‑aware data generation** – synthetic dataset with cost and risk adjusted by the equilibrium value.
- ✅ **Comprehensive metrics** – Hypervolume (HV), Inverted Generational Distance (IGD), Wilcoxon statistical test.
- ✅ **All figures from the paper** – 3D Pareto front, HV evolution, density histograms, correlation heatmap, scatter matrix, convergence plots, cost‑vs‑risk diagram, and algorithm comparison table.
- ✅ **Reproducible** – fixed random seed and synthetic surrogate data (real university data can be substituted).

## 📦 Requirements
- Python 3.9 or higher
- Required packages:
  - `numpy`
  - `matplotlib`
  - `seaborn`
  - `pandas`
  - `scipy`

Install all dependencies with:

```bash
pip install numpy matplotlib seaborn pandas scipy
