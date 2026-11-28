# BTP Poster generator -- 42in x 21in landscape.  Run: python3 make_poster.py
# Needs conv.png / par.png (plots from results/) in the same folder as this script.
import os
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.platypus import Paragraph, Frame, KeepInFrame
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.graphics.barcode import qr
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPDF

HERE = os.path.dirname(os.path.abspath(__file__))
TITLE = "Byzantine-Robust Federated Learning for Mobile<br/>Human Activity Recognition using Multi-Objective NSGA-II"
NAME, ROLL = "RAJAVATH JYOTHSNA", "23CS01055"
SUPERVISOR = "Supervisor: Dr. Padmalochan Bera"
GITHUB = "https://github.com/Jyothsna1805/Byzantine-Robust-FL-NSGA2"
# (method, accuracy %, macro-F1 %, final test loss, Byzantine detection %)   sign-inversion attack, 30% Byzantine, 15 rounds
RESULTS = [("FedAvg (no defense)", "17.97", "5.08", "4881.18", "0.0"),
           ("Trimmed Mean", "15.78", "12.08", "6.15", "0.0"),
           ("Multi-Krum", "71.69", "65.59", "1.04", "100.0"),
           ("Proposed NSGA-II (O1+O2+O3)", "80.61", "78.98", "0.43", "100.0")]

IN = 72; W, H = 42*IN, 21*IN
NAVY, TEAL, AMBER, RED = HexColor("#0B2545"), HexColor("#0E9AA7"), HexColor("#F2A900"), HexColor("#D1495B")
INK, PAPER, PANEL, GREY = HexColor("#1B2430"), HexColor("#F4F7FA"), white, HexColor("#8A97A6")

# ---- Build tables + Figs 1 & 2 from real per-round history (put loss_history.json next to this script) ----
HIST = os.path.join(HERE, "loss_history.json")
COST = "<b>Cost:</b> 42.0 s per 15-round run for NSGA-II vs. 39.2 s for Multi-Krum and 34.4 s for FedAvg."
if os.path.exists(HIST):
    import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from PIL import Image as _Im
    hist = json.load(open(HIST)); rr = list(range(1, len(hist["fedavg"]["test_loss"])+1))
    spec = [("fedavg", "FedAvg (No Defense)", "#d9534f", "--", "o", 2.4), ("trimmed_mean", "Trimmed Mean", "#f0ad4e", "-.", "^", 2.4),
            ("krum", "Multi-Krum", "#5bc0de", ":", "s", 2.6), ("nsga2", "Proposed NSGA-II (O1+O2+O3)", "#2e6da4", "-", "D", 2.6)]
    def _plot(key, fname, title, ylabel, log, scale=1.0, loc="upper left"):
        fig, ax = plt.subplots(figsize=(7, 5))
        for k, lab, col, ls, mk, lw in spec:
            ax.plot(rr, [v*scale for v in hist[k][key]], color=col, ls=ls, marker=mk, lw=lw, ms=6, label=lab)
        if log: ax.set_yscale("log")
        ax.set_title(title, fontsize=14); ax.set_xlabel("Communication Round", fontsize=13); ax.set_ylabel(ylabel, fontsize=13)
        ax.grid(True, which="both", ls="--", alpha=0.5); ax.tick_params(labelsize=11)
        if log: ax.legend(loc=loc, fontsize=11)
        else: ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=11, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(HERE, fname), dpi=300, facecolor="white", bbox_inches="tight"); plt.close(fig)
        im = _Im.open(os.path.join(HERE, fname)).convert("RGB"); im.resize((1500, int(1500*im.height/im.width)), _Im.LANCZOS).save(os.path.join(HERE, fname))
    _plot("test_acc", "acc.png", "Global Test Accuracy vs. Communication Rounds", "Test Accuracy (%)", False, 100.0, "lower right")
    _plot("test_loss", "loss.png", "Global Test Loss vs. Communication Rounds", "Cross-Entropy Loss (log scale)", True)
    if all("summary" in hist[k] for k, *_ in spec):
        names = ["FedAvg (no defense)", "Trimmed Mean", "Multi-Krum", "Proposed NSGA-II (O1+O2+O3)"]
        RESULTS = [(n, "%.2f" % hist[k]["summary"]["acc"], "%.2f" % hist[k]["summary"]["f1"], "%.2f" % hist[k]["summary"]["loss"],
                    "%.1f" % hist[k]["summary"]["det"]) for n, (k, *_r) in zip(names, spec)]
        t = [hist[k]["summary"]["time"] for k in ("nsga2", "krum", "fedavg")]
        COST = "<b>Cost:</b> %.1f s per 15-round run for NSGA-II vs. %.1f s for Multi-Krum and %.1f s for FedAvg." % tuple(t)

# ---- result-dependent wording (always matches the table) ----
_fa, _tm, _mk, _ns = [float(r[1]) for r in RESULTS]; _det = RESULTS[3][4]; _loss = RESULTS[3][3]
_bn, _bv = max([("Trimmed Mean", _tm), ("Multi-Krum", _mk), ("FedAvg", _fa)], key=lambda t: t[1])
_d = _ns - _bv
OBS1 = "<b>NSGA-II: %.2f%%</b>, %s, loss %s." % (_ns, ("+%.1f pts over best baseline (%s)" % (_d, _bn)) if _d > 0 else ("%.1f pts below %s" % (-_d, _bn)), _loss)
OBS2 = "<b>FedAvg collapses</b> to %.2f%% (loss %s); Trimmed Mean %.2f%%, Multi-Krum %.2f%%." % (_fa, RESULTS[0][3], _tm, _mk)
OBS3 = "<b>%s%% of attackers</b> detected by NSGA-II." % _det
CONC = ("Tri-objective NSGA-II aggregation <b>isolates Byzantine clients (%s%% detection)</b> and reaches <b>%.2f%% accuracy</b> under sign-inversion "
        "(30%% Byzantine), versus %.2f%% (Multi-Krum), %.2f%% (Trimmed Mean) and %.2f%% (FedAvg).") % (_det, _ns, _mk, _tm, _fa)
CONTRIB = "<b>%.2f%% accuracy and %s%% attacker detection</b> under sign-inversion (30%% Byzantine)." % (_ns, _det)

c = canvas.Canvas(os.path.join(HERE, "BTP_Poster_Jyothsna.pdf"), pagesize=(W, H))
c.setTitle("BTP Poster - " + NAME); c.setAuthor(NAME)

def P(size, lead=None, color=INK, bold=False, **kw):
    return ParagraphStyle("s", fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=size, leading=lead or size*1.28, textColor=color, **kw)
BODY = P(26, 34, spaceAfter=9)
BUL = P(26, 34, leftIndent=30, bulletIndent=0, spaceAfter=9, bulletFontSize=21, bulletColor=TEAL)

def text(x, ytop, w, h, items, shrink=True, size=26):
    fr = Frame(x, ytop-h, w, h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    B1 = P(size, size*1.31, spaceAfter=size*0.36); B2 = P(size, size*1.31, leftIndent=30, bulletIndent=0, spaceAfter=size*0.36, bulletFontSize=size*0.8, bulletColor=TEAL)
    st = [Paragraph(s, B1) if k == "p" else Paragraph(s, B2, bulletText="\u25A0") for k, s in items]
    fr.addFromList([KeepInFrame(w, h, st, mode="shrink")], c)

def section(x, ytop, w, h, badge, title):
    c.setFillColor(PANEL); c.setStrokeColor(HexColor("#D5DDE6")); c.setLineWidth(2); c.roundRect(x, ytop-h, w, h, 14, fill=1, stroke=1)
    c.setFillColor(NAVY); c.roundRect(x, ytop-56, w, 56, 14, fill=1, stroke=0); c.rect(x, ytop-56, w, 28, fill=1, stroke=0)
    c.setFillColor(AMBER); c.circle(x+40, ytop-28, 20, fill=1, stroke=0)
    c.setFillColor(NAVY); c.setFont("Helvetica-Bold", 26); c.drawCentredString(x+40, ytop-37, str(badge))
    c.setFillColor(white); c.setFont("Helvetica-Bold", 32); c.drawString(x+74, ytop-39, title)
    return x+30, ytop-56-18, w-60, h-56-18-22

def box(x, y, w, h, label, fill, fg=white, size=20, sub=None):
    c.setFillColor(fill); c.roundRect(x, y, w, h, 10, fill=1, stroke=0); c.setFillColor(fg); c.setFont("Helvetica-Bold", size)
    if sub:
        c.drawCentredString(x+w/2, y+h/2+5, label); c.setFont("Helvetica", size-5); c.drawCentredString(x+w/2, y+h/2-19, sub)
    else: c.drawCentredString(x+w/2, y+h/2-size*0.33, label)

def arrow(x1, y1, x2, y2, color=NAVY, lw=4):
    import math
    c.setStrokeColor(color); c.setFillColor(color); c.setLineWidth(lw); c.line(x1, y1, x2, y2)
    a = math.atan2(y2-y1, x2-x1); s = 15; p = c.beginPath(); p.moveTo(x2, y2)
    p.lineTo(x2-s*math.cos(a-0.4), y2-s*math.sin(a-0.4)); p.lineTo(x2-s*math.cos(a+0.4), y2-s*math.sin(a+0.4)); p.close(); c.drawPath(p, fill=1, stroke=0)

# ---------- header ----------
c.setFillColor(PAPER); c.rect(0, 0, W, H, fill=1, stroke=0)
HH = 3.4*IN
c.setFillColor(NAVY); c.rect(0, H-HH, W, HH, fill=1, stroke=0)
c.setFillColor(TEAL); c.rect(0, H-HH-14, W, 14, fill=1, stroke=0); c.setFillColor(AMBER); c.rect(0, H-HH-14, 420, 14, fill=1, stroke=0)
fr = Frame(0.7*IN, H-HH+0.3*IN, 25.4*IN, HH-0.6*IN, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
fr.addFromList([KeepInFrame(25.4*IN, HH-0.6*IN, [Paragraph(TITLE, P(56, 66, color=white, bold=True)), Paragraph("BTP &nbsp;|&nbsp; Mobile Edge AI &amp; Distributed Systems", P(30, 44, color=AMBER, bold=True))], mode="shrink")], c)
bx = 30.3*IN
qsz = 1.7*IN; qbx = 26.9*IN; y0 = H-HH+0.2*IN; bh = HH-0.4*IN
c.setFillColor(white); c.roundRect(qbx-36, y0, qsz+72, bh, 10, fill=1, stroke=0)
qw = qr.QrCodeWidget(GITHUB, barLevel="M"); qw.barBorder = 0; bb = qw.getBounds(); bw_, bh_ = bb[2]-bb[0], bb[3]-bb[1]
dq = Drawing(qsz, qsz, transform=[qsz/bw_, 0, 0, qsz/bh_, 0, 0]); dq.add(qw)
renderPDF.draw(dq, c, qbx, y0+58)
c.setFillColor(NAVY); c.setFont("Helvetica-Bold", 19); c.drawCentredString(qbx+qsz/2, y0+34, "Scan for GitHub")
c.setFont("Helvetica", 14); c.drawCentredString(qbx+qsz/2, y0+14, "code repository")
c.setStrokeColor(AMBER); c.setLineWidth(4); c.line(bx-30, H-HH+0.4*IN, bx-30, H-0.4*IN)
c.setFillColor(white); c.setFont("Helvetica-Bold", 44); c.drawString(bx, H-0.95*IN, NAME)
c.setFillColor(AMBER); c.setFont("Helvetica-Bold", 32); c.drawString(bx, H-0.95*IN-54, "Roll No: " + ROLL)
c.setFillColor(white); c.setFont("Helvetica", 25); c.drawString(bx, H-2.15*IN, "Department of Computer Science and Engineering,"); c.drawString(bx, H-2.15*IN-33, "SECS, IIT Bhubaneswar")
c.setFont("Helvetica-Bold", 29); c.setFillColor(AMBER); c.drawString(bx, H-2.15*IN-82, SUPERVISOR)

# ---------- layout ----------
M, G = 0.6*IN, 0.5*IN
top = H-HH-14-0.35*IN; bottom = 0.45*IN; BH = top-bottom
cw = [11.4*IN, 13.0*IN, 15.4*IN]
x1 = M; x2 = x1+cw[0]+G; x3 = x2+cw[1]+G

# 1. Motivation
h1 = 5.9*IN
x, yt, w, h = section(x1, top, cw[0], h1, 1, "Motivation")
text(x, yt, w, h, [
 ("p", "<b>Federated Learning (FL)</b> lets smartphones train a shared <b>Human Activity Recognition (HAR)</b> model <b>without uploading raw sensor data</b>, preserving user privacy."),
 ("p", "<b>The threat:</b> compromised or faulty phones (<b><font color='#D1495B'>Byzantine clients</font></b>) can send poisoned updates (label flipping, gradient reversal) and corrupt the global model."),
 ("b", "<b>FedAvg</b> has no defence: one reversed update can make the model diverge."),
 ("b", "Single-metric defences (<b>Trimmed Mean, Krum</b>) rely on distance alone and break down under <b>Non-IID</b> data, where honest users also look different."),
 ("b", "Robustness needs <b>several complementary signals</b>, not one score."),
])
# Problem statement
h2 = 4.9*IN; y2 = top-h1-0.4*IN
x, yt, w, h = section(x1, y2, cw[0], h2, "!", "Problem Statement")
text(x, yt, w, h, [
 ("p", "<b>Given</b> 30 mobile clients (UCI HAR subjects) with Non-IID data, of which <b>30% are Byzantine</b>, design a server-side defence that <b>filters malicious updates</b> while keeping honest-but-different clients."),
 ("p", "<b>Our idea:</b> score every client update on <b>three objectives</b> and rank them with <b>NSGA-II</b> (multi-objective optimisation) instead of one distance metric."),
 ("p", "<b>Dataset:</b> UCI HAR, 561 sensor features, 6 activities. <b>Model:</b> MLP (561-128-64-6)."),
])

# Key contributions
y6 = y2-h2-0.4*IN; h6 = y6-bottom
x, yt, w, h = section(x1, y6, cw[0], h6, "+", "Key Contributions")
text(x, yt, w, h, [
 ("b", "<b>Tri-objective scoring</b> of every client update (descent alignment, directional consensus, server-side loss)."),
 ("b", "<b>NSGA-II with constrained domination</b> as a safety barrier against exploding updates."),
 ("b", "End-to-end <b>PyTorch simulation</b> on UCI HAR with 30 Non-IID mobile clients and four attack types."),
 ("b", CONTRIB),
])

# 2. Method
x, yt, w, h = section(x2, top, cw[1], BH, 2, "Proposed Algorithm")
dy = yt-8; dh = 6.6*IN
c.setFillColor(HexColor("#EEF3F8")); c.roundRect(x, dy-dh, w, dh, 12, fill=1, stroke=0)
c.setFillColor(INK); c.setFont("Helvetica-Bold", 22); c.drawString(x+28, dy-36, "Clients (mobile phones)")
cx, cwid = x+28, 3.0*IN
for i, (a, col) in enumerate([("Client 1", TEAL), ("Client 2", TEAL), ("Client 3", TEAL), ("Client k", RED)]):
    yy = dy-60-(i+1)*80-i*34+14
    box(cx, yy, cwid, 80, a, col, size=24, sub="update (poisoned)" if col == RED else "update (clean)")
    arrow(cx+cwid, yy+40, x+4.15*IN, dy-dh/2+(1.5-i)*45, color=col, lw=3)
sx, sw = x+4.15*IN, w-4.15*IN-22; sy = dy-dh+22; sh = dh-60
c.setFillColor(white); c.setStrokeColor(NAVY); c.setLineWidth(4); c.roundRect(sx, sy, sw, sh, 12, fill=1, stroke=1)
c.setFillColor(NAVY); c.setFont("Helvetica-Bold", 23); c.drawCentredString(sx+sw/2, sy+sh-36, "Server: tri-objective NSGA-II defence")
bw = sw-50; bx0 = sx+25; cy = sy+sh-62
# row of 3 objective chips
cwid3 = (bw-40)/3
for i, (t, s) in enumerate([("O1", "descent misalign."), ("O2", "cosine dissim."), ("O3", "server val. loss")]):
    box(bx0+i*(cwid3+20), cy-70, cwid3, 70, t, TEAL, size=24, sub=s)
arrow(bx0+bw/2, cy-70, bx0+bw/2, cy-92, lw=3)
rows = [("Safety constraint: O3 > 2 x median(O3) = violation", RED),
        ("Fast non-dominated sort + crowding distance", NAVY),
        ("Keep best fronts, discard dominated updates", NAVY),
        ("Aggregate selected updates -> new global model", AMBER)]
yy = cy-92
for i, (t, col) in enumerate(rows):
    yy -= 54; box(bx0, yy, bw, 54, t, col, fg=NAVY if col == AMBER else white, size=19)
    if i < len(rows)-1: arrow(bx0+bw/2, yy, bx0+bw/2, yy-17, lw=3); yy -= 17
text(x, dy-dh-18, w, h-(yt-(dy-dh-18)), [
 ("p", "<font size='27' color='#0B2545'><b>Three objectives per client update</b></font>"),
 ("b", "<b>O1 Descent-direction misalignment:</b> distance from a common Pareto descent vector found by a min-norm QP on trimmed-mean updates (Yang et al., 2023)."),
 ("b", "<b>O2 Top-R cosine dissimilarity:</b> layer-wise cosine of the top-30% magnitude weights vs. the mean update (FedPref)."),
 ("b", "<b>O3 Server validation loss:</b> loss of the model after applying the update, on a small clean server set."),
 ("b", "<b>NSGA-II with Deb's constrained domination:</b> updates with exploding validation loss are pushed to dominated fronts; only the best fronts are aggregated."),
 ("b", "<b>Setup:</b> 10 clients per round, 30% Byzantine, 15 rounds; baselines FedAvg, Trimmed Mean, Multi-Krum."),
 ("b", COST),
], size=29)

# 3. Results
GP = 0.25*IN
h3, hc, h4 = 7.4*IN, 2.1*IN, 2.5*IN
h5 = BH-h3-hc-h4-3*GP
x, yt, w, h = section(x3, top, cw[2], h3, 3, "Experimental Observations")
ch = 3.0*IN
ims = [("acc.png", "Fig. 1  Test accuracy vs. rounds"), ("loss.png", "Fig. 2  Test loss vs. rounds (log scale)"), ("par.png", "Fig. 3  Byzantine isolation (O1 x O2 x O3)")]
loaded = [ImageReader(os.path.join(HERE, f)) for f, _ in ims]
wds = [ch*i.getSize()[0]/i.getSize()[1] for i in loaded]
gap = (w-sum(wds))/(len(wds)-1); cxp = x
for im, wd, (f, cap) in zip(loaded, wds, ims):
    c.drawImage(im, cxp, yt-ch, wd, ch)
    c.setFillColor(GREY); c.setFont("Helvetica-Oblique", 15); c.drawString(cxp, yt-ch-22, cap)
    cxp += wd+gap
c.setFillColor(INK); c.setFont("Helvetica-Bold", 20)
ty = yt-ch-52
c.drawString(x, ty, "Sign-inversion attack | 30% Byzantine clients | 15 rounds"); ty -= 14
rh = 34; tw = 9.9*IN
cols = [x, x+3.7*IN, x+5.1*IN, x+6.8*IN, x+8.2*IN]
hdr = ["Method", "Acc. (%)", "Macro-F1 (%)", "Test loss", "Detected (%)"]
c.setFillColor(NAVY); c.rect(x, ty-rh, tw, rh, fill=1, stroke=0); c.setFillColor(white); c.setFont("Helvetica-Bold", 17)
for i, t in enumerate(hdr): c.drawString(cols[i]+8, ty-25, t)
for r, row in enumerate(RESULTS):
    yy = ty-rh*(r+2); last = r == len(RESULTS)-1
    c.setFillColor(HexColor("#E3F4F5") if last else (PAPER if r % 2 else PANEL)); c.rect(x, yy, tw, rh, fill=1, stroke=0)
    c.setFillColor(INK); c.setFont("Helvetica-Bold" if last else "Helvetica", 17)
    for i, t in enumerate(row): c.drawString(cols[i]+8, yy+12, t)
ox = x+tw+30
text(ox, ty+14, x+w-ox, rh*5+14, [
 ("b", OBS1),
 ("b", OBS2),
 ("b", OBS3),
])

# Conclusion
x, yt, w, h = section(x3, top-h3-GP, cw[2], hc, "C", "Conclusion")
text(x, yt, w, h, [("p", CONC)], size=25)

# 4. Plan for future
x, yt, w, h = section(x3, top-h3-hc-2*GP, cw[2], h4, 4, "Plan for Future")
text(x, yt, w, h, [
 ("b", "Full 15-round benchmarks for <b>label-flipping, Gaussian-noise and scaling</b> attacks."),
 ("b", "Multiple random seeds; vary Byzantine ratio and Non-IID level."),
 ("b", "Stabilise round-to-round accuracy fluctuations and study NSGA-II overhead."),
], size=25)

# 5. References + QR
x, yt, w, h = section(x3, top-h3-hc-h4-3*GP, cw[2], h5, 5, "References")
refs = ("[1] McMahan, Brendan, et al. \"Communication-efficient learning of deep networks from decentralized data.\" <i>Artificial intelligence and statistics</i>. Pmlr, 2017.<br/>"
 "[2] Blanchard, Peva, et al. \"Machine learning with adversaries: Byzantine tolerant gradient descent.\" <i>Advances in neural information processing systems</i> 30 (2017).<br/>"
 "[3] Deb, Kalyanmoy, et al. \"A fast and elitist multiobjective genetic algorithm: NSGA-II.\" <i>IEEE transactions on evolutionary computation</i> 6.2 (2002): 182-197.<br/>"
 "[4] Yang, Haibo, et al. \"Federated multi-objective learning.\" <i>Advances in Neural Information Processing Systems</i> 36 (2023).<br/>"
 "[5] Hartmann, Maria, et al. \"FedPref: Collaborative preference learning via multi-objective federated optimization.\" <i>ACM Transactions on Modeling and Performance Evaluation of Computing Systems</i> (2025).<br/>"
 "[6] Anguita, Davide, et al. \"A public domain dataset for human activity recognition using smartphones.\" <i>Esann</i>. Vol. 3. 2013.")
fr = Frame(x, yt-h, w, h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
fr.addFromList([KeepInFrame(w, h, [Paragraph(refs, P(20, 25, spaceAfter=5))], mode="shrink")], c)
c.showPage(); c.save()
