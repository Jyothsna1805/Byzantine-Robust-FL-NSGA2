# Byzantine-Robust Federated Learning for Mobile Human Activity Recognition using NSGA-II

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![IIT Bhubaneswar](https://img.shields.io/badge/IIT%20Bhubaneswar-SECS%20CSE-green.svg)](https://www.iitbbs.ac.in/)

## BTP Final Year Project

* **Student**: **RAJAVATH JYOTHSNA** (Roll No: **23CS01055**)
* **Supervisor**: **Dr. Padmalochan Bera**
* **Department**: Department of Computer Science and Engineering, School of Electrical and Computer Sciences (SECS)
* **Institution**: Indian Institute of Technology (IIT) Bhubaneswar

---

## 1. Project Overview & CSE Domain
* **Domain**: **Mobile Edge AI & Distributed Systems (Mobile Human Activity Recognition)**
* **Dataset**: **UCI HAR (Human Activity Recognition Using Smartphones)**
  - 30 human subjects, partitioned by subject: **20 local training clients**, **2 subjects held out as the server validation set**, and **8 subjects as the global test set**.
  - 561-dimensional inertial sensor features (accelerometer & gyroscope).
  - 6 physical activity classes: `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`.
* **The Core Problem**:
  - In Mobile Federated Learning, smartphones collaboratively train an on-device Human Activity Recognition model without uploading personal raw sensor data.
  - However, compromised or faulty edge devices (**Byzantine clients**) inject malicious updates (data poisoning / label flipping, gradient reversal / sign inversion), corrupting the global model.
  - Traditional single-metric defenses (Euclidean distance, Trimmed Mean, Krum) break down under natural Non-IID mobile heterogeneity.

---

## 2. The Three Tri-Objective Functions

Our proposed defense evaluates candidate client updates across three complementary objectives:

1. **Objective 1 ($\mathcal{O}_1$): Descent-Direction Misalignment**
   $$\mathcal{O}_1(i) = \|\mathbf{d}^*\|_2^2 - \langle \Delta_i, \mathbf{d}^* \rangle$$
   * **Reference**: Yang et al., *Federated Multi-Objective Learning* (NeurIPS 2023), Step 6 of Alg. 1 and Lemma 2.
   * **Mechanism**: Solves a Minimum-Norm Quadratic Program (QP) on coordinate-wise trimmed-mean updates to extract the common Pareto descent vector $\mathbf{d}^*$. Updates aligned with $\mathbf{d}^*$ minimize $\mathcal{O}_1$.

2. **Objective 2 ($\mathcal{O}_2$): Cosine Dissimilarity with Top-$R$ Filtering**
   $$\mathcal{O}_2(i) = 1 - \frac{1}{L} \sum_{l=1}^L \cos\left( \text{topR}(\Delta_i^{(l)}), \, \text{topR}(\bar{\Delta}^{(l)}) \right)$$
   * **Reference**: Hartmann et al., *FedPref* (ACM TOMPECS 2025), Eq. 3.
   * **Mechanism**: Isolates the Top-$30\%$ highest magnitude weights layer-by-layer to eliminate high-dimensional coordinate noise, measuring true directional consensus across layers.

3. **Objective 3 ($\mathcal{O}_3$): Server-Side Validation Loss**
   $$\mathcal{O}_3(i) = \mathcal{L}_{\text{val}}(\theta^{(t)} - \eta_{\text{server}} \Delta_i; \, \mathcal{D}_{\text{val}})$$
   * **Reference**: Hartmann et al., *MOFL/D* (FL@FM-NeurIPS 2023), Sec. 3.2.
   * **Mechanism**: Empirical safety verification evaluating candidate updates on a small clean server validation benchmark $\mathcal{D}_{\text{val}}$.

---

## 3. NSGA-II Constrained Domination Engine
* Uses **Fast Non-Dominated Sorting** and **Crowding Distance Assignment** (Deb et al., IEEE TEC 2002).
* **Deb's Constrained Domination Principle**: Validation loss acts as a dynamic safety barrier $\tau_{\text{safe}} = 2.0 \times \text{median}(\mathcal{O}_3)$. Any update with loss explosion incurs positive constraint violation and is permanently relegated to dominated fronts, achieving **100% Byzantine detection** in the reported experiments.

---

## 4. Benchmark Results

**Setup:** 20 local clients (14 benign, 6 Byzantine), 10 clients sampled per round (3 Byzantine), 15 communication rounds, seed 42, MLP (561-128-64-6).
**Baseline configuration:** Trimmed Mean uses trim ratio 0.3 (at least the Byzantine fraction, `baseline_trim_ratio` in `config.py`); Multi-Krum is given the true number of Byzantine clients per round. The proposed method uses its own `o1_trim_ratio = 0.2`.

### 4.1 Sign-Inversion attack (30% Byzantine)

| Aggregation Method | Final Acc (%) | Macro-F1 (%) | Final Test Loss | Byzantine Detection (%) | Time (s) |
|---|:---:|:---:|:---:|:---:|:---:|
| **FedAvg (No Defense)** | 17.97 *(diverged)* | 5.08 | 4881.18 | 0.0 | 26.4 |
| **Coordinate Trimmed Mean** | 50.07 | 46.67 | 1.80 | 0.0* | 25.5 |
| **Multi-Krum** | 71.69 | 65.59 | 1.04 | 100.0 | 23.4 |
| **Proposed NSGA-II ($\mathcal{O}_1 + \mathcal{O}_2 + \mathcal{O}_3$)** | **80.61** | **78.98** | **0.43** | **100.0** | 29.7 |

### 4.2 Label-Flipping attack (30% Byzantine)

| Aggregation Method | Final Acc (%) | Macro-F1 (%) | Byzantine Detection (%) | Time (s) |
|---|:---:|:---:|:---:|:---:|
| **FedAvg (No Defense)** | 44.41 | 33.07 | 0.0 | 32.8 |
| **Coordinate Trimmed Mean** | 31.30 | 21.28 | 0.0* | 23.9 |
| **Multi-Krum** | 71.69 | 65.59 | 100.0 | 24.4 |
| **Proposed NSGA-II ($\mathcal{O}_1 + \mathcal{O}_2 + \mathcal{O}_3$)** | **78.16** | **75.27** | **100.0** | 29.6 |

\* Trimmed Mean averages coordinate values and never selects or rejects individual clients, so a client-level detection rate is not defined (reported as 0.0).

**Notes**
* Results are from a single seed (42); round-to-round accuracy of the proposed method fluctuates (see `results/convergence_curves_*.png`). Multiple seeds are planned.
* Multi-Krum selects the same benign clients under both attacks, which is why its numbers are identical in 4.1 and 4.2.
* Per-round test loss/accuracy for all four methods (sign-inversion) is saved in `results/history_sign_inversion.json` (generated by `export_loss_history.py`).

---

## 5. Quick Start & Execution Guide

```bash
# 1. Run default experiment (Label Flipping attack, 15 rounds)
python main.py

# 2. Run with Sign Inversion / Gradient Reversal attack
python main.py --rounds 15 --attack sign_inversion --byzantine_ratio 0.3

# 3. Run with Gaussian Noise attack
python main.py --rounds 15 --attack gaussian_noise --byzantine_ratio 0.3

# 4. Run with Scaling attack
python main.py --rounds 15 --attack scaling --byzantine_ratio 0.3

# 5. Save per-round loss/accuracy history (sign-inversion) for the poster figures
python export_loss_history.py
```

All generated comparison graphs, 3D Pareto Front plots, and confusion matrices are saved to the `results/` folder. The `poster/` folder contains the 42" x 21" project poster (`make_poster.py` rebuilds it from `loss_history.json`).

---

## 6. References
* **[1]** Yang et al., *"Federated Multi-Objective Learning"*, NeurIPS 2023.
* **[2]** Hartmann et al., *"FedPref: Collaborative Preference Learning via Multi-Objective Federated Optimization"*, ACM TOMPECS 2025.
* **[3]** Hartmann et al., *"MOFL/D: Multi-Objective Federated Learning with Decomposition"*, FL@FM-NeurIPS 2023.
* **[4]** K. Deb et al., *"A fast and elitist multiobjective genetic algorithm: NSGA-II"*, IEEE TEC 2002.
* **[5]** P. Blanchard et al., *"Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent"*, NeurIPS 2017.
* **[6]** McMahan et al., *"Communication-Efficient Learning of Deep Networks from Decentralized Data"*, AISTATS 2017.
