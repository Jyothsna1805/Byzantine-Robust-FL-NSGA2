"""
Renders a complete, high-resolution preview image of the 42x21 inch Landscape BTP Poster.
"""
# pyright: reportMissingImports=false
# pyright: reportMissingTypeStubs=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportAttributeAccessIssue=false

import os
import matplotlib.pyplot as plt  # type: ignore
import matplotlib.image as mpimg  # type: ignore
import matplotlib.patches as patches  # type: ignore

def render_poster_preview(output_path="results/BTP_Poster_Preview.png"):
    fig = plt.figure(figsize=(42, 21), dpi=100)
    fig.patch.set_facecolor('#F8FAFC')
    ax_main = fig.add_axes([0, 0, 1, 1])
    ax_main.axis('off')

    # Header Background
    header_rect = patches.Rectangle((0, 0.83), 1, 0.17, transform=ax_main.transAxes, facecolor='#0F2537', edgecolor='none')
    ax_main.add_patch(header_rect)

    # Gold Divider Strip
    gold_rect = patches.Rectangle((0, 0.825), 1, 0.005, transform=ax_main.transAxes, facecolor='#DAA520', edgecolor='none')
    ax_main.add_patch(gold_rect)

    # Title & Information
    ax_main.text(0.5, 0.94, 'Byzantine-Robust Multi-Objective Federated Learning for Mobile Human Activity Recognition using NSGA-II',
                 transform=ax_main.transAxes, color='white', fontsize=26, weight='bold', ha='center', va='center')
    ax_main.text(0.5, 0.89, 'RAJAVATH JYOTHSNA   |   Roll Number: 23CS01055   |   Supervisor: Dr. Padmalochan Bera',
                 transform=ax_main.transAxes, color='#DAA520', fontsize=18, weight='bold', ha='center', va='center')
    ax_main.text(0.5, 0.85, 'Department of Computer Science and Engineering, School of Electrical and Computer Sciences (SECS), Indian Institute of Technology Bhubaneswar',
                 transform=ax_main.transAxes, color='#DCE6F2', fontsize=14, ha='center', va='center')

    # Card layout parameters
    # 4 Columns: [0.02 to 0.25], [0.265 to 0.495], [0.51 to 0.74], [0.755 to 0.985]
    cols = [
        (0.02, 0.235),
        (0.265, 0.235),
        (0.51, 0.235),
        (0.755, 0.225)
    ]

    def draw_card(x, y, w, h, title):
        card = patches.FancyBboxPatch((x, y), w, h, transform=ax_main.transAxes,
                                      boxstyle="round,pad=0.008,rounding_size=0.015",
                                      facecolor='white', edgecolor='#CBD5E1', linewidth=1.5)
        ax_main.add_patch(card)
        # Header bar
        hbar = patches.Rectangle((x, y + h - 0.035), w, 0.035, transform=ax_main.transAxes,
                                 facecolor='#1E406E', edgecolor='none')
        ax_main.add_patch(hbar)
        ax_main.text(x + 0.01, y + h - 0.018, title, transform=ax_main.transAxes,
                     color='white', fontsize=13, weight='bold', va='center')

    # Col 1: Motivation & Edge Setup
    draw_card(cols[0][0], 0.43, cols[0][1], 0.38, "1. Motivation & Problem Statement")
    col1_text = (
        "• Mobile Edge Computing & Human Activity Recognition:\n"
        "  Wearable sensors and smartphones track daily mobility profiles\n"
        "  (walking, stairs, sitting) for healthcare, ergonomics, and smart OS.\n\n"
        "• Privacy Constraints (HIPAA / GDPR Compliance):\n"
        "  Raw movement telemetry cannot be centralized. Federated Learning\n"
        "  trains decentralized models on-device, sharing only model weights.\n\n"
        "• The Threat: Byzantine Attacks on Edge Nodes:\n"
        "  Compromised edge devices inject poisoned updates:\n"
        "   - Label-Flipping: Malicious clients invert classes (Walking <-> Sitting).\n"
        "   - Sign-Inversion: Adversaries flip gradient signs causing loss ascent.\n\n"
        "• Limitation of Existing Defenses:\n"
        "  Conventional single-metric defenses (Trimmed Mean, Krum) break down\n"
        "  under non-IID mobile heterogeneity and stealthy gradient manipulation."
    )
    ax_main.text(cols[0][0] + 0.01, 0.77, col1_text, transform=ax_main.transAxes,
                 color='#1E293B', fontsize=10.5, va='top', family='sans-serif')

    draw_card(cols[0][0], 0.03, cols[0][1], 0.38, "2. Dataset & Edge Network Setup")
    col1_b_text = (
        "• UCI HAR Benchmark Dataset:\n"
        "  10,299 instances across 30 human subjects using tri-axial\n"
        "  accelerometer and gyroscope sensors (561 features, 6 activities).\n\n"
        "• Realistic Non-IID Federation Topology:\n"
        "  Each subject represents an independent decentralized mobile client\n"
        "  (20 training clients, 2 validation subjects, 8 unseen test subjects).\n\n"
        "• Model Architecture (On-Device Classifier):\n"
        "  Lightweight PyTorch MLP: 561 -> 128 (BN+Dropout) -> 64 -> 6 classes.\n"
        "  Fast, energy-efficient inference suited for edge smartphones."
    )
    ax_main.text(cols[0][0] + 0.01, 0.37, col1_b_text, transform=ax_main.transAxes,
                 color='#1E293B', fontsize=10.5, va='top', family='sans-serif')

    # Col 2: Methodology (O1, O2, O3 + NSGA-II)
    draw_card(cols[1][0], 0.40, cols[1][1], 0.41, "3. Tri-Objective Pareto Optimization")
    col2_text = (
        "Objective 1 (O1): Descent Misalignment\n"
        "• Formula: ||d*||^2 - <Δ_i, d*>\n"
        "• Reference: Yang et al., NeurIPS 2023 (Step 6 Alg 1, Lemma 2).\n"
        "• Solves Min-Norm QP over trimmed updates to find Pareto descent d*.\n\n"
        "Objective 2 (O2): Cosine Dissimilarity (Top-R)\n"
        "• Formula: 1 - (1/L) sum_l cossim( topR(Δ_i^(l)), topR(Δ_ref^(l)) )\n"
        "• Reference: Hartmann et al., ACM TOMPECS 2025.\n"
        "• Isolates Top-30% parameters layer-wise, removing noise coordinates.\n\n"
        "Objective 3 (O3): Server Validation Loss\n"
        "• Formula: Loss_val(θ - η * Δ_i; D_val)\n"
        "• Reference: Hartmann et al., MOFL/D (NeurIPS-FL 2023).\n"
        "• Empirical safety gate catching data poisoning on clean clinical data."
    )
    ax_main.text(cols[1][0] + 0.01, 0.77, col2_text, transform=ax_main.transAxes,
                 color='#1E293B', fontsize=10.5, va='top', family='sans-serif')

    draw_card(cols[1][0], 0.03, cols[1][1], 0.35, "4. NSGA-II Constrained Engine")
    col2_b_text = (
        "• Fast Non-Dominated Sorting (Deb et al., 2002):\n"
        "  Partitions updates into Pareto Fronts (F_1, F_2, ...).\n\n"
        "• Deb's Constrained Domination Principle:\n"
        "  Safety barrier on validation loss: τ = 2.0 * median(O3).\n"
        "  Constraint violation: CV(i) = max(0, O3(i) - τ).\n"
        "  Feasible solutions (CV=0) strictly dominate infeasible ones,\n"
        "  permanently eliminating poisoned updates from Front F_1!\n\n"
        "• Crowding Distance: Preserves natural client diversity."
    )
    ax_main.text(cols[1][0] + 0.01, 0.34, col2_b_text, transform=ax_main.transAxes,
                 color='#1E293B', fontsize=10.5, va='top', family='sans-serif')

    # Col 3: Results & Benchmarks
    draw_card(cols[2][0], 0.03, cols[2][1], 0.78, "5. Experimental Results & Benchmarks")
    ax_main.text(cols[2][0] + 0.01, 0.77, "Benchmark Table: 30% Byzantine Attacks (15 Rounds)",
                 transform=ax_main.transAxes, color='#0F2537', fontsize=11, weight='bold')

    t_text = (
        "+-----------------------------+--------------+--------------+-------------+\n"
        "| Aggregation Method          | Label-Flip   | Sign-Inv     | Byz Filter  |\n"
        "+-----------------------------+--------------+--------------+-------------+\n"
        "| FedAvg (No Defense)         | 44.41%       | 17.97% (Fail)| 0.0%        |\n"
        "| Coordinate Trimmed Mean     | 43.32%       | 15.78%       | 0.0%        |\n"
        "| Multi-Krum (Distance)       | 71.69%       | 71.69%       | 100.0%      |\n"
        "| Proposed NSGA-II (O1+O2+O3) | 78.16%       | 80.61%       | 100.0%      |\n"
        "+-----------------------------+--------------+--------------+-------------+"
    )
    ax_main.text(cols[2][0] + 0.005, 0.74, t_text, transform=ax_main.transAxes,
                 color='#0F2537', fontsize=7.2, family='monospace', weight='bold')

    if os.path.exists("results/convergence_curves_sign_inversion.png"):
        img_curve = mpimg.imread("results/convergence_curves_sign_inversion.png")
        ax_curve = fig.add_axes([cols[2][0] + 0.005, 0.36, cols[2][1] - 0.01, 0.22])
        ax_curve.imshow(img_curve)
        ax_curve.axis('off')

    if os.path.exists("results/pareto_front_3d_sign_inversion.png"):
        img_pareto = mpimg.imread("results/pareto_front_3d_sign_inversion.png")
        ax_pareto = fig.add_axes([cols[2][0] + 0.005, 0.12, cols[2][1] - 0.01, 0.23])
        ax_pareto.imshow(img_pareto)
        ax_pareto.axis('off')

    ax_main.text(cols[2][0] + 0.01, 0.10, "Key Takeaway: NSGA-II achieved 80.61% accuracy (+62.6% over FedAvg)\nand cleanly isolated 100% of malicious clients (Red X's in 3D plot).",
                 transform=ax_main.transAxes, color='#15803D', fontsize=9.5, weight='bold')

    # Col 4: Confusion Matrix, Next Phase, References & QR Code
    draw_card(cols[3][0], 0.52, cols[3][1], 0.29, "6. Activity Classification")
    if os.path.exists("results/confusion_matrix_sign_inversion.png"):
        img_cm = mpimg.imread("results/confusion_matrix_sign_inversion.png")
        ax_cm = fig.add_axes([cols[3][0] + 0.02, 0.53, cols[3][1] - 0.04, 0.22])
        ax_cm.imshow(img_cm)
        ax_cm.axis('off')

    draw_card(cols[3][0], 0.23, cols[3][1], 0.27, "7. Plans for Next Phase in BTP")
    col4_next_text = (
        "• Adaptive Knee-Point Aggregation:\n"
        "  Replace uniform averaging with dynamic compromise weighting on F_1.\n\n"
        "• Multi-Modal Sensor Fusion:\n"
        "  Incorporate heart rate (PPG) and barometer sensor streams.\n\n"
        "• Differential Privacy & Edge Deployment:\n"
        "  Integrate (ε, δ)-DP with ONNX Runtime on real Android smartphones."
    )
    ax_main.text(cols[3][0] + 0.01, 0.46, col4_next_text, transform=ax_main.transAxes,
                 color='#1E293B', fontsize=9.5, va='top', family='sans-serif')

    draw_card(cols[3][0], 0.03, cols[3][1], 0.18, "8. References & GitHub Repo")
    ref_text = (
        "[1] Yang et al., 'Federated Multi-Objective Learning', NeurIPS 2023.\n"
        "[2] Hartmann et al., 'FedPref', ACM TOMPECS 2025.\n"
        "[3] Hartmann et al., 'MOFL/D', FL@FM-NeurIPS 2023.\n"
        "[4] Deb et al., 'NSGA-II', IEEE TEC 2002.\n"
        "[5] Blanchard et al., 'Multi-Krum', NeurIPS 2017."
    )
    ax_main.text(cols[3][0] + 0.008, 0.17, ref_text, transform=ax_main.transAxes,
                 color='#475569', fontsize=7.5, va='top', family='sans-serif')

    if os.path.exists("results/github_qr.png"):
        img_qr = mpimg.imread("results/github_qr.png")
        ax_qr = fig.add_axes([cols[3][0] + cols[3][1] - 0.065, 0.04, 0.055, 0.09])
        ax_qr.imshow(img_qr)
        ax_qr.axis('off')
        ax_main.text(cols[3][0] + cols[3][1] - 0.038, 0.035, "Scan for Code", transform=ax_main.transAxes,
                     color='#0F2537', fontsize=8, weight='bold', ha='center')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=100, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"High-resolution poster preview saved to {output_path}")

if __name__ == "__main__":
    render_poster_preview()
