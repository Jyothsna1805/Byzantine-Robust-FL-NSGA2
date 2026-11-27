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
  - 30 human subjects naturally mapped to **30 decentralized mobile edge clients**.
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
* **Deb's Constrained Domination Principle**: Validation loss acts as a dynamic safety barrier $\tau_{\text{safe}} = 2.0 \times \text{median}(\mathcal{O}_3)$. Any update with loss explosion incurs positive constraint violation and is permanently relegated to dominated fronts, achieving **100% Byzantine detection**.

---

## 4. Benchmark Results

### 30% Byzantine Attacks (15 Communication Rounds)

| Aggregation Method | Label-Flipping Acc (%) | Sign-Inversion Acc (%) | Final Test Loss | Byzantine Detection Rate (%) |
|---|:---:|:---:|:---:|:---:|
| **FedAvg (No Defense)** | 44.41% | 17.97% *(Diverged)* | 4881.18 | 0.0% |
| **Coordinate Trimmed Mean** | 43.32% | 15.78% | 6.15 | 0.0% |
| **Multi-Krum** | 71.69% | 71.69% | 1.04 | 100.0% |
| **Proposed NSGA-II ($\mathcal{O}_1 + \mathcal{O}_2 + \mathcal{O}_3$)** | **78.16%** | **80.61%** | **0.43** | **100.0%** |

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
```

All generated comparison graphs, 3D Pareto Front plots, and confusion matrices are saved to the `results/` folder.

---

## 6. References
* **[1]** Yang et al., *"Federated Multi-Objective Learning"*, NeurIPS 2023.
* **[2]** Hartmann et al., *"FedPref: Collaborative Preference Learning via Multi-Objective Federated Optimization"*, ACM TOMPECS 2025.
* **[3]** Hartmann et al., *"MOFL/D: Multi-Objective Federated Learning with Decomposition"*, FL@FM-NeurIPS 2023.
* **[4]** K. Deb et al., *"A fast and elitist multiobjective genetic algorithm: NSGA-II"*, IEEE TEC 2002.
* **[5]** P. Blanchard et al., *"Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent"*, NeurIPS 2017.
