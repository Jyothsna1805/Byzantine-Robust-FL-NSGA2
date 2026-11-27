"""
Script to generate the BTP Poster for RAJAVATH JYOTHSNA (23CS01055).
Dimensions: Exactly 42 inches x 21 inches (Landscape).
Format: PowerPoint .pptx (Standard for workshop/conference poster printing).
"""
# pyright: reportMissingImports=false
# pyright: reportMissingTypeStubs=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportAttributeAccessIssue=false

import os
import pptx  # type: ignore
from pptx.util import Inches, Pt  # type: ignore
from pptx.dml.color import RGBColor  # type: ignore
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR  # type: ignore
from pptx.enum.shapes import MSO_SHAPE  # type: ignore

def create_poster():
    prs = pptx.Presentation()
    prs.slide_width = Inches(42)
    prs.slide_height = Inches(21)

    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout

    # Colors
    NAVY = RGBColor(15, 37, 55)
    GOLD = RGBColor(218, 165, 32)
    DARK_BLUE = RGBColor(26, 54, 93)
    SLATE_HEADER = RGBColor(30, 64, 110)
    CARD_BG = RGBColor(255, 255, 255)
    CARD_BORDER = RGBColor(210, 220, 230)
    TEXT_DARK = RGBColor(30, 41, 59)
    TEXT_MUTED = RGBColor(71, 85, 105)
    ACCENT_GREEN = RGBColor(16, 120, 60)
    ACCENT_RED = RGBColor(180, 30, 30)
    LIGHT_BG = RGBColor(245, 247, 250)

    # 1. Background fill
    bg_shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(42), Inches(21))
    bg_shape.fill.solid()
    bg_shape.fill.fore_color.rgb = LIGHT_BG
    bg_shape.line.fill.background()

    # 2. Header Banner
    header_box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(42), Inches(3.6))
    header_box.fill.solid()
    header_box.fill.fore_color.rgb = NAVY
    header_box.line.fill.background()

    # Header Gold Accent Strip
    gold_strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(3.5), Inches(42), Inches(0.1))
    gold_strip.fill.solid()
    gold_strip.fill.fore_color.rgb = GOLD
    gold_strip.line.fill.background()

    # Title & Metadata Text in Header
    title_box = slide.shapes.add_textbox(Inches(1.0), Inches(0.2), Inches(40.0), Inches(3.2))
    tf = title_box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE

    # Main Project Title
    p0 = tf.paragraphs[0]
    p0.text = "Byzantine-Robust Multi-Objective Federated Learning for Mobile Human Activity Recognition using NSGA-II"
    p0.font.bold = True
    p0.font.size = Pt(36)
    p0.font.color.rgb = RGBColor(255, 255, 255)
    p0.font.name = "Calibri"
    p0.alignment = PP_ALIGN.CENTER

    # Student & Supervisor Details
    p1 = tf.add_paragraph()
    p1.text = "RAJAVATH JYOTHSNA   |   Roll Number: 23CS01055   |   Supervisor: Dr. Padmalochan Bera"
    p1.font.bold = True
    p1.font.size = Pt(22)
    p1.font.color.rgb = GOLD
    p1.font.name = "Calibri"
    p1.alignment = PP_ALIGN.CENTER
    p1.space_before = Pt(8)

    # Department & Institute
    p2 = tf.add_paragraph()
    p2.text = "Department of Computer Science and Engineering, School of Electrical and Computer Sciences (SECS)\nIndian Institute of Technology Bhubaneswar"
    p2.font.size = Pt(17)
    p2.font.color.rgb = RGBColor(220, 230, 242)
    p2.font.name = "Calibri"
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(4)

    # 3. Four Column Geometry
    col_width = Inches(9.8)
    col_gap = Inches(0.4)
    left_margin = Inches(0.8)
    top_margin = Inches(3.8)
    content_height = Inches(16.8)

    col1_left = left_margin
    col2_left = col1_left + col_width + col_gap
    col3_left = col2_left + col_width + col_gap
    col4_left = col3_left + col_width + col_gap

    # Helper function to create clean bordered cards
    def create_card(left, top, width, height, title):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = CARD_BG
        card.line.color.rgb = CARD_BORDER
        card.line.width = Pt(1.5)

        # Header bar for card
        hbar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, Inches(0.7))
        hbar.fill.solid()
        hbar.fill.fore_color.rgb = SLATE_HEADER
        hbar.line.fill.background()

        htext = slide.shapes.add_textbox(left + Inches(0.2), top, width - Inches(0.4), Inches(0.7))
        htf = htext.text_frame
        htf.vertical_anchor = MSO_ANCHOR.MIDDLE
        hp = htf.paragraphs[0]
        hp.text = title
        hp.font.bold = True
        hp.font.size = Pt(18)
        hp.font.color.rgb = RGBColor(255, 255, 255)
        hp.font.name = "Calibri"

        # Content box
        cbox = slide.shapes.add_textbox(left + Inches(0.25), top + Inches(0.75), width - Inches(0.5), height - Inches(0.85))
        ctf = cbox.text_frame
        ctf.word_wrap = True
        ctf.vertical_anchor = MSO_ANCHOR.TOP
        return ctf

    # =========================================================================
    # COLUMN 1: Motivation, Problem Statement & System Architecture
    # =========================================================================
    c1_h1 = Inches(8.2)
    tf1 = create_card(col1_left, top_margin, col_width, c1_h1, "1. Motivation & Problem Statement")

    p = tf1.paragraphs[0]
    p.text = "• Mobile Edge AI & Human Activity Recognition (HAR):"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_BLUE

    p = tf1.add_paragraph()
    p.text = "Smartphones continuously track user motion (walking, climbing stairs, sitting) for wellness, fall prevention, and OS optimization."
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(6)

    p = tf1.add_paragraph()
    p.text = "• Privacy & Compliance (HIPAA / GDPR):"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_BLUE

    p = tf1.add_paragraph()
    p.text = "Raw user sensory biometrics cannot be centralized. Federated Learning (FL) trains models locally on-device, sharing only model updates."
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(6)

    p = tf1.add_paragraph()
    p.text = "• The Threat: Byzantine Attacks on Edge Devices:"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = ACCENT_RED

    p = tf1.add_paragraph()
    p.text = "Decentralized smartphones are exposed to sensor degradation, malware, or adversarial poisoning:\n" \
             "  1. Label-Flipping: Malicious clients flip labels (Walking <-> Sitting).\n" \
             "  2. Sign-Inversion: Adversaries reverse updates (-gamma * Delta_i) causing catastrophic gradient ascent."
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(6)

    p = tf1.add_paragraph()
    p.text = "• Limitation of Existing Defenses:"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_BLUE

    p = tf1.add_paragraph()
    p.text = "Conventional single-metric spatial defenses (Krum, Trimmed Mean) fail under non-IID mobile heterogeneity and stealthy gradient manipulation."
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK

    # Column 1 - Bottom Card: Dataset & Network Topology
    c1_h2 = content_height - c1_h1 - Inches(0.4)
    tf1_b = create_card(col1_left, top_margin + c1_h1 + Inches(0.4), col_width, c1_h2, "2. Dataset & Edge Setup")

    p = tf1_b.paragraphs[0]
    p.text = "• UCI HAR Benchmark Dataset:"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_BLUE

    p = tf1_b.add_paragraph()
    p.text = "10,299 samples across 30 subjects using 3-axial accelerometer & gyroscope sensors (561 feature variables, 6 physical activity classes)."
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(6)

    p = tf1_b.add_paragraph()
    p.text = "• Realistic Non-IID Federation:"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_BLUE

    p = tf1_b.add_paragraph()
    p.text = "30 human subjects naturally map to 30 distinct mobile edge clients. Server maintains a clean validation benchmark (697 samples) and unseen global test subjects (2,738 samples)."
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK

    # =========================================================================
    # COLUMN 2: Algorithms & Methodology (O1, O2, O3 + NSGA-II)
    # =========================================================================
    c2_h1 = Inches(9.8)
    tf2 = create_card(col2_left, top_margin, col_width, c2_h1, "3. Proposed Tri-Objective Defense")

    p = tf2.paragraphs[0]
    p.text = "Objective 1 (O1): Descent Misalignment"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_BLUE

    p = tf2.add_paragraph()
    p.text = "Formula: ||d*||^2 - <Delta_i, d*>\n" \
             "• Solves Minimum-Norm QP on trimmed-mean filtered updates:\n" \
             "  min_{lambda in Simplex} || sum_j lambda_j Delta_j ||^2\n" \
             "• Paper: Yang et al., NeurIPS 2023 (Step 6 Alg 1, Lemma 2).\n" \
             "• Measures how closely an update projects along the common Pareto descent vector d*."
    p.font.size = Pt(11.5)
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(6)

    p = tf2.add_paragraph()
    p.text = "Objective 2 (O2): Cosine Dissimilarity (Top-R)"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_BLUE

    p = tf2.add_paragraph()
    p.text = "Formula: 1 - (1/L) sum_l cossim( topR(Delta_i^(l)), topR(Delta_ref^(l)) )\n" \
             "• Paper: Hartmann et al., FedPref (ACM TOMPECS 2025).\n" \
             "• Isolates Top-30% highest-magnitude weights per layer, stripping away noise coordinates to capture true directional consensus."
    p.font.size = Pt(11.5)
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(6)

    p = tf2.add_paragraph()
    p.text = "Objective 3 (O3): Server Validation Loss"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_BLUE

    p = tf2.add_paragraph()
    p.text = "Formula: Loss_val(theta - eta*Delta_i; D_val)\n" \
             "• Paper: Hartmann et al., MOFL/D (NeurIPS-FL 2023).\n" \
             "• Empirical safety gate catching data poisoning that evades angle checks."
    p.font.size = Pt(11.5)
    p.font.color.rgb = TEXT_DARK

    # Column 2 - Bottom Card: NSGA-II Constrained Domination
    c2_h2 = content_height - c2_h1 - Inches(0.4)
    tf2_b = create_card(col2_left, top_margin + c2_h1 + Inches(0.4), col_width, c2_h2, "4. NSGA-II Constrained Engine")

    p = tf2_b.paragraphs[0]
    p.text = "• Fast Non-Dominated Sorting (Deb et al., 2002):"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_BLUE

    p = tf2_b.add_paragraph()
    p.text = "Partitions candidate updates into Pareto Fronts (F_1, F_2, ...). Benign updates achieve multi-objective Pareto trade-offs."
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(4)

    p = tf2_b.add_paragraph()
    p.text = "• Deb's Constrained Domination Principle:"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = ACCENT_GREEN

    p = tf2_b.add_paragraph()
    p.text = "Safety barrier on validation loss: tau = 2.0 * median(O3).\n" \
             "Constraint violation CV(i) = max(0, O3(i) - tau). Feasible clients (CV=0) strictly dominate infeasible ones, permanently eliminating poisoned updates from Front F_1!"
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK

    # =========================================================================
    # COLUMN 3: Experimental Results & Comparative Graphs
    # =========================================================================
    tf3 = create_card(col3_left, top_margin, col_width, content_height, "5. Experimental Results & Benchmarks")

    p = tf3.paragraphs[0]
    p.text = "Benchmark: 30% Byzantine Attacks (15 Communication Rounds)"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = DARK_BLUE
    p.space_after = Pt(4)

    # Insert Table of Results
    table_shape = slide.shapes.add_table(5, 4, col3_left + Inches(0.3), top_margin + Inches(1.2), col_width - Inches(0.6), Inches(2.2))
    table = table_shape.table
    table.columns[0].width = Inches(3.6)
    table.columns[1].width = Inches(1.8)
    table.columns[2].width = Inches(1.8)
    table.columns[3].width = Inches(2.0)

    headers = ["Method", "Label-Flip Acc", "Sign-Inv Acc", "Byz Detection"]
    for idx, h in enumerate(headers):
        cell = table.cell(0, idx)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = SLATE_HEADER
        for cp in cell.text_frame.paragraphs:
            cp.font.bold = True
            cp.font.size = Pt(11)
            cp.font.color.rgb = RGBColor(255, 255, 255)

    data = [
        ["FedAvg (No Defense)", "44.41%", "17.97% (Crash)", "0.0%"],
        ["Trimmed Mean", "43.32%", "15.78%", "0.0%"],
        ["Multi-Krum", "71.69%", "71.69%", "100.0%"],
        ["Proposed NSGA-II", "78.16%", "80.61%", "100.0%"]
    ]
    for row_idx, row in enumerate(data):
        for col_idx, val in enumerate(row):
            cell = table.cell(row_idx + 1, col_idx)
            cell.text = val
            cell.fill.solid()
            if row_idx == 3:  # Highlight proposed
                cell.fill.fore_color.rgb = RGBColor(230, 245, 230)
            else:
                cell.fill.fore_color.rgb = RGBColor(255, 255, 255) if row_idx % 2 == 0 else RGBColor(245, 247, 250)
            for cp in cell.text_frame.paragraphs:
                cp.font.size = Pt(11)
                cp.font.bold = (row_idx == 3 or col_idx == 0)
                if row_idx == 3 and col_idx > 0:
                    cp.font.color.rgb = ACCENT_GREEN

    # Add Images to Column 3
    curve_img_path = "results/convergence_curves_sign_inversion.png"
    if os.path.exists(curve_img_path):
        slide.shapes.add_picture(curve_img_path, col3_left + Inches(0.4), top_margin + Inches(3.7), width=col_width - Inches(0.8), height=Inches(4.5))

    pareto_img_path = "results/pareto_front_3d_sign_inversion.png"
    if os.path.exists(pareto_img_path):
        slide.shapes.add_picture(pareto_img_path, col3_left + Inches(0.4), top_margin + Inches(8.4), width=col_width - Inches(0.8), height=Inches(4.8))

    tf3_callout = slide.shapes.add_textbox(col3_left + Inches(0.4), top_margin + Inches(13.4), col_width - Inches(0.8), Inches(3.0))
    ctf3 = tf3_callout.text_frame
    ctf3.word_wrap = True
    p = ctf3.paragraphs[0]
    p.text = "Key Experimental Observations:"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = DARK_BLUE

    p = ctf3.add_paragraph()
    p.text = "1. Catastrophic Divergence in FedAvg: Under Sign Inversion, FedAvg loss exploded to 4881.18 (17.97% acc).\n" \
             "2. NSGA-II Superiority: Achieved 80.61% accuracy (+62.6% over FedAvg) with lowest test loss (0.4320).\n" \
             "3. Exact Byzantine Isolation: Cleanly separated 100% of malicious clients (Red X's in 3D plot)."
    p.font.size = Pt(11.5)
    p.font.color.rgb = TEXT_DARK

    # =========================================================================
    # COLUMN 4: Confusion Matrix, Next Phase & References
    # =========================================================================
    c4_h1 = Inches(6.8)
    tf4 = create_card(col4_left, top_margin, col_width, c4_h1, "6. Activity Classification Performance")

    cm_img_path = "results/confusion_matrix_sign_inversion.png"
    if os.path.exists(cm_img_path):
        slide.shapes.add_picture(cm_img_path, col4_left + Inches(0.9), top_margin + Inches(0.85), width=col_width - Inches(1.8), height=Inches(4.4))

    cm_desc = slide.shapes.add_textbox(col4_left + Inches(0.4), top_margin + Inches(5.35), col_width - Inches(0.8), Inches(1.3))
    cm_tf = cm_desc.text_frame
    cm_tf.word_wrap = True
    p = cm_tf.paragraphs[0]
    p.text = "Robust Confusion Matrix: High true-positive diagonal confirms accurate recognition across all 6 classes (Walking, Upstairs, Downstairs, Sitting, Standing, Laying) despite 30% poisoned nodes."
    p.font.size = Pt(11)
    p.font.color.rgb = TEXT_MUTED

    c4_h2 = Inches(5.0)
    tf4_m = create_card(col4_left, top_margin + c4_h1 + Inches(0.3), col_width, c4_h2, "7. Plans for Next Phase in BTP")

    p = tf4_m.paragraphs[0]
    p.text = "• Adaptive Pareto Frontier Aggregation:"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = DARK_BLUE

    p = tf4_m.add_paragraph()
    p.text = "Dynamic weighting of Pareto front F_1 solutions using knee-point selection rather than uniform averaging."
    p.font.size = Pt(11.5)
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(4)

    p = tf4_m.add_paragraph()
    p.text = "• Multi-Modal Wearable Sensor Fusion:"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = DARK_BLUE

    p = tf4_m.add_paragraph()
    p.text = "Incorporate real-time PPG heart rate and altitude sensors alongside accelerometer/gyroscope streams."
    p.font.size = Pt(11.5)
    p.font.color.rgb = TEXT_DARK
    p.space_after = Pt(4)

    p = tf4_m.add_paragraph()
    p.text = "• Formal Privacy & Edge Deployment:"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = DARK_BLUE

    p = tf4_m.add_paragraph()
    p.text = "Integrate Differential Privacy (epsilon, delta-DP) with ONNX Runtime on physical Android smartphones."
    p.font.size = Pt(11.5)
    p.font.color.rgb = TEXT_DARK

    c4_h3 = content_height - c4_h1 - c4_h2 - Inches(0.6)
    tf4_b = create_card(col4_left, top_margin + c4_h1 + c4_h2 + Inches(0.6), col_width, c4_h3, "8. References & GitHub Repo")

    ref_box = slide.shapes.add_textbox(col4_left + Inches(0.3), top_margin + c4_h1 + c4_h2 + Inches(1.3), col_width - Inches(3.2), c4_h3 - Inches(0.8))
    rtf = ref_box.text_frame
    rtf.word_wrap = True
    p = rtf.paragraphs[0]
    p.text = "[1] Yang et al., 'Federated Multi-Objective Learning', NeurIPS 2023.\n" \
             "[2] Hartmann et al., 'FedPref', ACM TOMPECS 2025.\n" \
             "[3] Hartmann et al., 'MOFL/D', FL@FM-NeurIPS 2023.\n" \
             "[4] Deb et al., 'A fast elitist multiobjective GA: NSGA-II', IEEE TEC 2002.\n" \
             "[5] Blanchard et al., 'Machine Learning with Adversaries: Byzantine Tolerant SGD', NeurIPS 2017."
    p.font.size = Pt(9.5)
    p.font.color.rgb = TEXT_MUTED

    qr_img_path = "results/github_qr.png"
    if os.path.exists(qr_img_path):
        slide.shapes.add_picture(qr_img_path, col4_left + col_width - Inches(2.7), top_margin + c4_h1 + c4_h2 + Inches(1.4), width=Inches(2.3), height=Inches(2.3))

        qr_label = slide.shapes.add_textbox(col4_left + col_width - Inches(2.8), top_margin + c4_h1 + c4_h2 + Inches(3.7), Inches(2.5), Inches(0.8))
        qtf = qr_label.text_frame
        qp = qtf.paragraphs[0]
        qp.text = "Scan for GitHub Repo\n& Simulation Code"
        qp.alignment = PP_ALIGN.CENTER
        qp.font.size = Pt(9)
        qp.font.bold = True
        qp.font.color.rgb = DARK_BLUE

    output_pptx = "BTP_Poster_42x21_Jyothsna.pptx"
    prs.save(output_pptx)
    print(f"BTP Workshop Poster successfully generated: '{output_pptx}' (Size: 42x21 inches landscape)")

if __name__ == "__main__":
    create_poster()
