"""Figures 3--6 from the replay CSVs and recorded paired order ablations."""
import csv
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import shutil

from src.replay import PAPER as DATA

EXTRA = DATA.parents[1] / 'artifacts/supplement'
OUT = DATA / 'rendered/figures/experiments'

PREAMBLE = [
    r"\documentclass[border=0pt]{standalone}",
    r"\usepackage{times,mathptmx,xcolor,tikz}",
    r"\usepackage[T1]{fontenc}",
    r"\definecolor{cInk}{HTML}{1A1A1A}",
    r"\definecolor{cMuted}{HTML}{555555}",
    r"\definecolor{cGrid}{HTML}{E5E8EC}",
    r"\definecolor{cZero}{HTML}{6E7A86}",
    r"\definecolor{cSep}{HTML}{D1D7DE}",
    r"\definecolor{cBlue}{HTML}{3274A1}",
    r"\definecolor{cBlueEdge}{HTML}{1E4B6B}",
    r"\definecolor{cOrange}{HTML}{D9712A}",
    r"\definecolor{cOrangeEdge}{HTML}{994610}",
    r"\definecolor{cSlate}{HTML}{6B7D8F}",
    r"\definecolor{cSlateEdge}{HTML}{3F4D5A}",
    r"\definecolor{cGreen}{HTML}{2E7D5B}",
    r"\definecolor{cCap}{HTML}{B03A2E}",
    r"\definecolor{cSlateL}{HTML}{9BA8B4}",
    r"\definecolor{cSlateLEdge}{HTML}{5F6E7C}",
]


def compile_fig(stem, tikz_lines):
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    with TemporaryDirectory() as tmp:
        tex = Path(tmp) / f"{stem}.tex"
        lines = [*PREAMBLE, r"\begin{document}", *tikz_lines, r"\end{document}"]
        tex.write_text("\n".join(lines), encoding="utf8")
        run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tmp, check=True, stdout=-1)
        shutil.copyfile(tex.with_suffix(".pdf"), pdf)
    print(pdf.name)
    return pdf


def build_risk() -> Path:
    with (DATA / "summary.csv").open(encoding="utf-8", newline="") as f:
        sd = {(r["task"], r["method"]): r for r in csv.DictReader(f)}

    tasks = [
        ("FinQA", "FinQA"),
        ("FinanceBench", "FinB."),
        ("HotpotQA", "HotpotQA"),
        ("SST-2", "SST-2"),
        ("AGNews", "AG News"),
        ("Overall", r"\textbf{Overall}"),
    ]
    # Lighter slate for CLEAR improves contrast against CLEAR-Bal blue (incl. grayscale print)
    methods = [
        ("CLEAR", "cSlateL", "cSlateLEdge"),
        ("CLEAR-Balance", "cBlue", "cBlueEdge"),
        ("CLEAR-Pro", "cOrange", "cOrangeEdge"),
    ]

    # Exact ACL single-column width: 7.70 cm
    W = 7.70
    left_w = 1.32
    gap_l = 0.08
    gap_p = 0.22
    pw = (W - left_w - gap_l - 3 * gap_p) / 4.0  # 1.41 cm per panel

    panels = [
        ("E", 0.0, 11.4, 10.0, [0, 5, 10], r"(a) $E$", r"$\le$10\%"),
        ("A", 0.0, 3.45, 3.0, [0, 1.5, 3], r"(b) $A$", r"$\le$3\%"),
        ("B", 0.0, 3.45, 3.0, [0, 1.5, 3], r"(c) $B$", r"$\le$3\%"),
        ("Any", 0.0, 58.0, None, [0, 25, 50], r"(d) Any", r"(\%)"),
    ]

    row_h = 0.50
    overall_gap = 0.12
    bar_h = 0.112
    bar_step = 0.122

    y_box_bot = 0.0
    body_h = 6 * row_h + overall_gap + 0.06
    y_box_top = body_h

    t = [r"\begin{tikzpicture}[x=1cm, y=1cm]"]

    # Legend matched to Table 2 subheader size (7.2 pt) - single clean line
    y_leg = y_box_top + 0.72
    t.append(rf"\path (0, {y_leg+0.13:.4f}) -- ({W:.4f}, {y_leg+0.13:.4f});")
    leg_items = [
        (0.02, r"\textcolor{cSlateL}{\raisebox{-0.2pt}{\rule{5.0pt}{5.0pt}}}\;\textsc{Clear}"),
        (1.66, r"\textcolor{cBlue}{\raisebox{-0.2pt}{\rule{5.0pt}{5.0pt}}}\;\textsc{Clear}-Bal"),
        (3.86, r"\textcolor{cOrange}{\raisebox{-0.2pt}{\rule{5.0pt}{5.0pt}}}\;\textsc{Clear}-Pro"),
        (6.14, r"\tikz[baseline=-0.5ex]\draw[cCap,densely dashed,line width=0.8pt](0,0)--(0.30,0);\;Limit"),
    ]
    for lx, lbl in leg_items:
        t.append(
            rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{7.2}}{{7.6}}\selectfont, text=cInk] "
            rf"at ({lx:.2f}, {y_leg:.4f}) {{{lbl}}};"
        )

    # 2-line panel headers: bold 7.4pt title + 6.9pt muted cap subline
    y_hdr_top = y_box_top + 0.39
    y_hdr_sub = y_box_top + 0.15
    t.append(
        rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{7.5}}{{8.0}}\selectfont\bfseries, text=cInk] "
        rf"at (0.01, {0.5*(y_hdr_top+y_hdr_sub):.4f}) {{Task}};"
    )

    p_coords = []
    for pi, (key, vmin, vmax, cap, ticks, title, sub) in enumerate(panels):
        x0 = left_w + gap_l + pi * (pw + gap_p)
        x1 = x0 + pw
        p_coords.append((key, vmin, vmax, cap, ticks, x0, x1))
        t.append(
            rf"\node[anchor=center, inner sep=0pt, font=\fontsize{{7.4}}{{7.8}}\selectfont\bfseries, text=cInk] "
            rf"at ({0.5*(x0+x1):.4f}, {y_hdr_top:.4f}) {{{title}}};"
        )
        t.append(
            rf"\node[anchor=center, inner sep=0pt, font=\fontsize{{6.9}}{{7.3}}\selectfont, text=cMuted] "
            rf"at ({0.5*(x0+x1):.4f}, {y_hdr_sub:.4f}) {{{sub}}};"
        )

    # Task row y centers
    ys = []
    y_cur = y_box_top - 0.03
    y_sep = None
    for ti, (tkey, tdisp) in enumerate(tasks):
        if ti == 5:
            y_sep = y_cur - overall_gap * 0.50
            y_cur -= overall_gap
        ys.append((tkey, tdisp, y_cur - row_h * 0.50))
        y_cur -= row_h

    # Gridlines & outward x ticks at 7.0 pt (matching Table 2 readability)
    for key, vmin, vmax, cap, ticks, x0, x1 in p_coords:
        def mx(v):
            return x0 + (v - vmin) / (vmax - vmin) * pw
        for tk in ticks:
            tx = mx(tk)
            if tk > 0:
                t.append(rf"\draw[cGrid, line width=0.40pt] ({tx:.4f}, {y_box_bot:.4f}) -- ({tx:.4f}, {y_box_top:.4f});")
            t.append(rf"\draw[cInk, line width=0.46pt] ({tx:.4f}, {y_box_bot:.4f}) -- ({tx:.4f}, {y_box_bot - 0.058:.4f});")
            t.append(
                rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{6.9}}{{7.3}}\selectfont, "
                rf"text={'cInk' if tk==0 else 'cMuted'}] at ({tx:.4f}, {y_box_bot - 0.095:.4f}) {{{tk:g}}};"
            )

    # Separator above Overall
    if y_sep is not None:
        t.append(rf"\draw[cSep, line width=0.42pt] (0, {y_sep:.4f}) -- ({left_w:.4f}, {y_sep:.4f});")
        for _, _, _, _, _, x0, x1 in p_coords:
            t.append(rf"\draw[cSep, line width=0.38pt] ({x0:.4f}, {y_sep:.4f}) -- ({x1:.4f}, {y_sep:.4f});")

    # Task labels (7.55 pt, matching Table 2 body ~7.95 pt) & bars
    for tkey, tdisp, ym in ys:
        t.append(
            rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{7.55}}{{8.0}}\selectfont, text=cInk] "
            rf"at (0.01, {ym:.4f}) {{{tdisp}}};"
        )
        for mi, (mkey, fc, ec) in enumerate(methods):
            yb = ym + (1 - mi) * bar_step
            r = sd[(tkey, mkey)]
            for key, vmin, vmax, cap, ticks, x0, x1 in p_coords:
                val = float(r[key])
                assert val <= vmax, (tkey, mkey, key, val, vmax)
                xv = x0 + (val - vmin) / (vmax - vmin) * pw
                if val > 0.004:
                    t.append(
                        rf"\filldraw[fill={fc}, draw={ec}, line width=0.28pt] "
                        rf"({x0:.4f}, {yb - bar_h/2:.4f}) rectangle ({xv:.4f}, {yb + bar_h/2:.4f});"
                    )
                else:
                    t.append(rf"\draw[{ec}, line width=0.60pt] ({x0:.4f}, {yb - bar_h/2:.4f}) -- ({x0:.4f}, {yb + bar_h/2:.4f});")

    # Dashed target cap lines drawn ON TOP of bars so near-cap bars (e.g. HotpotQA B=2.96%) never mask the limit
    for key, vmin, vmax, cap, ticks, x0, x1 in p_coords:
        if cap is not None:
            cx = x0 + (cap - vmin) / (vmax - vmin) * pw
            t.append(rf"\draw[cCap, densely dashed, line width=0.78pt] ({cx:.4f}, {y_box_bot:.4f}) -- ({cx:.4f}, {y_box_top:.4f});")

    # Closed frames
    for _, _, _, _, _, x0, x1 in p_coords:
        t.append(rf"\draw[cInk, line width=0.58pt] ({x0:.4f}, {y_box_bot:.4f}) rectangle ({x1:.4f}, {y_box_top:.4f});")
    t.append(rf"\draw[cInk, line width=0.58pt] (0, {y_box_top:.4f}) -- ({left_w:.4f}, {y_box_top:.4f});")
    t.append(rf"\draw[cInk, line width=0.58pt] (0, {y_box_bot:.4f}) -- ({left_w:.4f}, {y_box_bot:.4f});")
    t.append(r"\end{tikzpicture}")

    return compile_fig("risk_unified_v3_2029", t)


def build_ablation() -> Path:
    paired = {(r["method"], r["control"]): r for r in csv.DictReader((DATA / "paired.csv").open(encoding="utf8"))}
    extra = {(r["method"], r["control"]): r for r in csv.DictReader((EXTRA / "extra_ablations.csv").open(encoding="utf8"))}

    def get(src, m, c):
        return (paired if src == "p" else extra)[(m, c)]

    groups = [
        (
            r"\textsc{Clear}",
            [
                ("p", "CLEAR", "No recovery", "No recovery"),
                ("p", "CLEAR", "Single policy only", "Single policy"),
                ("p", "CLEAR", "Task masks only", "Task masks only"),
                ("e", "CLEAR", "Random Pass-2 order", "Random Pass-2"),
            ],
        ),
        (
            "Local-first",
            [
                ("p", "Local-first", "No early local answer", "No early L0"),
                ("p", "Local-first", "No unanimous late step", "No unanimous M1"),
                ("p", "Local-first", "No call pruning", "No call pruning"),
            ],
        ),
        (
            r"\textsc{Clear}-Bal",
            [
                ("p", "CLEAR-Balance", "Local-first", "Local-first L0"),
                ("p", "CLEAR-Balance", "No vote smoothing", "No smoothing"),
                ("p", "CLEAR-Balance", "No length preference", "No length wt."),
            ],
        ),
        (
            r"\textsc{Clear}-Pro",
            [
                ("p", "CLEAR-Pro", "Call the full queue", "Call full queue"),
                ("e", "Pro", "Random order (tau=0.90)", r"Random ($\tau{=}.9$)"),
                ("e", "Pro", "Cheapest first (tau=0.90)", r"Cheapest ($\tau{=}.9$)"),
            ],
        ),
    ]

    def fmt_val(v: float) -> str:
        if abs(v) < 0.05:
            return "0.0"
        return rf"$-${abs(v):.1f}" if v < 0 else f"+{v:.1f}"

    # Exact ACL single-column width: 7.70 cm
    W = 7.70
    left_w = 2.28
    gap_l = 0.08
    gap_m = 0.16
    pw = (W - left_w - gap_l - gap_m) / 2.0  # 2.59 cm per panel
    xa0, xa1 = left_w + gap_l, left_w + gap_l + pw
    xb0, xb1 = xa1 + gap_m, xa1 + gap_m + pw

    row_h = 0.345
    hdr_h = 0.315
    grp_gap = 0.085
    n_rows = sum(len(items) for _, items in groups)
    body_h = n_rows * row_h + len(groups) * hdr_h + (len(groups) - 1) * grp_gap

    # Generous ranges so enlarged 6.35pt labels (+21.6, -34.1, +24.6) stay comfortably inside frames
    rev_min, rev_max = -15.5, 35.5
    rev_ticks = [-10, 0, 10, 20]
    tok_min, tok_max = -64.0, 56.0
    tok_ticks = [-30, 0, 30]

    def mx(val, vmin, vmax, x0):
        return x0 + (val - vmin) / (vmax - vmin) * pw

    xa_zero = mx(0.0, rev_min, rev_max, xa0)
    xb_zero = mx(0.0, tok_min, tok_max, xb0)

    t = [r"\begin{tikzpicture}[x=1cm, y=1cm]"]
    y_box_bot, y_box_top = 0.0, body_h + 0.05
    y_hdr_main = y_box_top + 0.195
    t.append(rf"\path (0, {y_hdr_main+0.13:.4f}) -- ({W:.4f}, {y_hdr_main+0.13:.4f});")

    t.append(
        rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{7.4}}{{7.9}}\selectfont\bfseries, text=cInk] "
        rf"at (0.01, {y_hdr_main:.4f}) {{Control}};"
    )
    t.append(
        rf"\node[anchor=center, inner sep=0pt, font=\fontsize{{7.2}}{{7.7}}\selectfont\bfseries, text=cInk] "
        rf"at ({0.5*(xa0+xa1):.4f}, {y_hdr_main:.4f}) {{\textcolor{{cBlue}}{{\raisebox{{-0.3pt}}{{\rule{{5.0pt}}{{5.0pt}}}}}}\hspace{{2.5pt}}(a)\;$\Delta$RS (pp)}};"
    )
    t.append(
        rf"\node[anchor=center, inner sep=0pt, font=\fontsize{{7.2}}{{7.7}}\selectfont\bfseries, text=cInk] "
        rf"at ({0.5*(xb0+xb1):.4f}, {y_hdr_main:.4f}) {{\textcolor{{cOrange}}{{\raisebox{{-0.3pt}}{{\rule{{5.0pt}}{{5.0pt}}}}}}\hspace{{2.5pt}}(b)\;$\Delta$TS (pp)}};"
    )

    y_cur = body_h
    group_hdrs, sep_ys, rows = [], [], []
    for gi, (g_disp, items) in enumerate(groups):
        if gi > 0:
            sep_ys.append(y_cur + grp_gap * 0.50)
        group_hdrs.append((g_disp, y_cur - hdr_h * 0.58))
        y_cur -= hdr_h
        for src, m_key, c_key, c_disp in items:
            rows.append((src, m_key, c_key, c_disp, y_cur - row_h * 0.50))
            y_cur -= row_h
        y_cur -= grp_gap

    for tk in rev_ticks:
        if tk != 0:
            tx = mx(tk, rev_min, rev_max, xa0)
            t.append(rf"\draw[cGrid, line width=0.40pt] ({tx:.4f}, {y_box_bot:.4f}) -- ({tx:.4f}, {y_box_top:.4f});")
    for tk in tok_ticks:
        if tk != 0:
            tx = mx(tk, tok_min, tok_max, xb0)
            t.append(rf"\draw[cGrid, line width=0.40pt] ({tx:.4f}, {y_box_bot:.4f}) -- ({tx:.4f}, {y_box_top:.4f});")

    for ys in sep_ys:
        t.append(rf"\draw[cSep, line width=0.40pt] (0, {ys:.4f}) -- ({left_w:.4f}, {ys:.4f});")
        t.append(rf"\draw[cSep, line width=0.38pt] ({xa0:.4f}, {ys:.4f}) -- ({xa1:.4f}, {ys:.4f});")
        t.append(rf"\draw[cSep, line width=0.38pt] ({xb0:.4f}, {ys:.4f}) -- ({xb1:.4f}, {ys:.4f});")

    t.append(rf"\draw[cZero, line width=0.60pt] ({xa_zero:.4f}, {y_box_bot:.4f}) -- ({xa_zero:.4f}, {y_box_top:.4f});")
    t.append(rf"\draw[cZero, line width=0.60pt] ({xb_zero:.4f}, {y_box_bot:.4f}) -- ({xb_zero:.4f}, {y_box_top:.4f});")

    for g_disp, ym in group_hdrs:
        t.append(
            rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{7.1}}{{7.6}}\selectfont\bfseries, text=cInk] "
            rf"at (0.01, {ym:.4f}) {{{g_disp}}};"
        )

    bar_half = 0.106
    cap_half = 0.042
    for src, m_key, c_key, c_disp, ym in rows:
        r = get(src, m_key, c_key)
        t.append(
            rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{6.95}}{{7.4}}\selectfont, text=cInk] "
            rf"at (0.07, {ym:.4f}) {{{c_disp}}};"
        )
        for key, vmin, vmax, x0, xz, fc, ec in [
            ("Rev", rev_min, rev_max, xa0, xa_zero, "cBlue", "cBlueEdge"),
            ("Tok", tok_min, tok_max, xb0, xb_zero, "cOrange", "cOrangeEdge"),
        ]:
            d, lo, hi = float(r[f"d{key}"]), float(r[f"{key}_low"]), float(r[f"{key}_high"])
            xd, xlo, xhi = mx(d, vmin, vmax, x0), mx(lo, vmin, vmax, x0), mx(hi, vmin, vmax, x0)
            if abs(d) > 0:
                xl, xr = (xz, xd) if d >= 0 else (xd, xz)
                t.append(rf"\filldraw[fill={fc}, draw={ec}, line width=0.35pt] ({xl:.4f}, {ym-bar_half:.4f}) rectangle ({xr:.4f}, {ym+bar_half:.4f});")
            else:
                t.append(rf"\draw[{ec}, line width=0.75pt] ({xz:.4f}, {ym-bar_half:.4f}) -- ({xz:.4f}, {ym+bar_half:.4f});")
            if hi - lo > 0:
                t.append(rf"\draw[cInk, line width=0.45pt] ({xlo:.4f}, {ym:.4f}) -- ({xhi:.4f}, {ym:.4f});")
                t.append(rf"\draw[cInk, line width=0.45pt] ({xlo:.4f}, {ym-cap_half:.4f}) -- ({xlo:.4f}, {ym+cap_half:.4f});")
                t.append(rf"\draw[cInk, line width=0.45pt] ({xhi:.4f}, {ym-cap_half:.4f}) -- ({xhi:.4f}, {ym+cap_half:.4f});")
            txt = fmt_val(d)
            if d >= 0:
                t.append(
                    rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{6.35}}{{6.8}}\selectfont, text=cInk] "
                    rf"at ({max(xd,xhi,xz)+0.048:.4f}, {ym:.4f}) {{{txt}}};"
                )
            else:
                t.append(
                    rf"\node[anchor=east, inner sep=0pt, font=\fontsize{{6.35}}{{6.8}}\selectfont, text=cInk] "
                    rf"at ({min(xd,xlo,xz)-0.048:.4f}, {ym:.4f}) {{{txt}}};"
                )

    t.append(rf"\draw[cInk, line width=0.58pt] ({xa0:.4f}, {y_box_bot:.4f}) rectangle ({xa1:.4f}, {y_box_top:.4f});")
    t.append(rf"\draw[cInk, line width=0.58pt] ({xb0:.4f}, {y_box_bot:.4f}) rectangle ({xb1:.4f}, {y_box_top:.4f});")
    t.append(rf"\draw[cInk, line width=0.58pt] (0, {y_box_top:.4f}) -- ({left_w:.4f}, {y_box_top:.4f});")
    t.append(rf"\draw[cInk, line width=0.58pt] (0, {y_box_bot:.4f}) -- ({left_w:.4f}, {y_box_bot:.4f});")

    for tk in rev_ticks:
        tx = mx(tk, rev_min, rev_max, xa0)
        lbl = rf"$-${abs(tk)}" if tk < 0 else str(tk)
        t.append(rf"\draw[cInk, line width=0.45pt] ({tx:.4f}, {y_box_bot:.4f}) -- ({tx:.4f}, {y_box_bot-0.058:.4f});")
        t.append(
            rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{6.8}}{{7.2}}\selectfont, "
            rf"text={'cInk' if tk==0 else 'cMuted'}] at ({tx:.4f}, {y_box_bot-0.095:.4f}) {{{lbl}}};"
        )
    for tk in tok_ticks:
        tx = mx(tk, tok_min, tok_max, xb0)
        lbl = rf"$-${abs(tk)}" if tk < 0 else str(tk)
        t.append(rf"\draw[cInk, line width=0.45pt] ({tx:.4f}, {y_box_bot:.4f}) -- ({tx:.4f}, {y_box_bot-0.058:.4f});")
        t.append(
            rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{6.8}}{{7.2}}\selectfont, "
            rf"text={'cInk' if tk==0 else 'cMuted'}] at ({tx:.4f}, {y_box_bot-0.095:.4f}) {{{lbl}}};"
        )

    t.append(r"\end{tikzpicture}")
    return compile_fig("ablation_unified_v4", t)


def build_tradeoff() -> Path:
    with (DATA / "tradeoff.csv").open(encoding="utf-8", newline="") as f:
        trows = list(csv.DictReader(f))
    with (DATA / "summary.csv").open(encoding="utf-8", newline="") as f:
        sd = {(r["task"], r["method"]): r for r in csv.DictReader(f)}

    pro = sorted(
        [(float(r["tau"]), float(r["Tok"]), float(r["Rev"]), float(r["retention_pct"])) for r in trows if r["method"] == "CLEAR-Pro"],
        key=lambda x: x[0],
    )

    # Exact ACL single-column width: 7.70 cm; slightly taller plot area so enlarged 6.5-7.6 pt labels breathe
    W = 7.70
    left_pad, right_pad, bot_pad = 0.84, 0.14, 0.64
    pw = W - left_pad - right_pad  # 6.72 cm
    ph = 4.20
    xmin, xmax, ymin, ymax = 20.0, 79.0, 33.0, 72.5

    def mx(x):
        return left_pad + (x - xmin) / (xmax - xmin) * pw

    def my(y):
        return bot_pad + (y - ymin) / (ymax - ymin) * ph

    t = [r"\begin{tikzpicture}[x=1cm, y=1cm]"]
    xticks = [25, 35, 45, 55, 65, 75]
    yticks = [35, 45, 55, 65]
    for tk in xticks:
        t.append(rf"\draw[cGrid, line width=0.40pt] ({mx(tk):.4f}, {bot_pad:.4f}) -- ({mx(tk):.4f}, {bot_pad+ph:.4f});")
    for tk in yticks:
        t.append(rf"\draw[cGrid, line width=0.40pt] ({left_pad:.4f}, {my(tk):.4f}) -- ({left_pad+pw:.4f}, {my(tk):.4f});")
    t.append(rf"\draw[cInk, line width=0.60pt] ({left_pad:.4f}, {bot_pad:.4f}) rectangle ({left_pad+pw:.4f}, {bot_pad+ph:.4f});")

    for tk in xticks:
        t.append(rf"\draw[cInk, line width=0.46pt] ({mx(tk):.4f}, {bot_pad:.4f}) -- ({mx(tk):.4f}, {bot_pad-0.068:.4f});")
        t.append(rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{6.9}}{{7.4}}\selectfont, text=cMuted] at ({mx(tk):.4f}, {bot_pad-0.11:.4f}) {{{tk}}};")
    for tk in yticks:
        t.append(rf"\draw[cInk, line width=0.46pt] ({left_pad:.4f}, {my(tk):.4f}) -- ({left_pad-0.068:.4f}, {my(tk):.4f});")
        t.append(rf"\node[anchor=east, inner sep=0pt, font=\fontsize{{6.9}}{{7.4}}\selectfont, text=cMuted] at ({left_pad-0.11:.4f}, {my(tk):.4f}) {{{tk}}};")

    t.append(rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{7.5}}{{8.0}}\selectfont\bfseries, text=cInk] at ({left_pad+pw/2:.4f}, {bot_pad-0.36:.4f}) {{Late-model token saved, TS (\%)}};")
    t.append(rf"\node[anchor=south, rotate=90, inner sep=0pt, font=\fontsize{{7.5}}{{8.0}}\selectfont\bfseries, text=cInk] at ({left_pad-0.55:.4f}, {bot_pad+ph/2:.4f}) {{Human review saved, RS (\%)}};")

    wcl_x = float(sd[("Overall", "Worst-case loss")]["Tok"])
    wcl_y = float(sd[("Overall", "Worst-case loss")]["Rev"])
    p09 = next(p for p in pro if abs(p[0] - 0.90) < 1e-6)
    rs_gap = p09[2] - wcl_y
    t.append(rf"\draw[cMuted, densely dotted, line width=0.58pt] ({mx(wcl_x):.4f}, {my(wcl_y)+0.095:.4f}) -- ({mx(wcl_x):.4f}, {my(p09[2])-0.105:.4f});")
    t.append(rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{6.3}}{{6.8}}\selectfont, text=cMuted] at ({mx(wcl_x)+0.10:.4f}, {my(44.2):.4f}) {{$+{rs_gap:.1f}$\,pp RS}};")

    pts = " -- ".join(f"({mx(tx):.4f}, {my(ry):.4f})" for _, tx, ry, _ in pro)
    t.append(rf"\draw[cOrange, line width=1.18pt] {pts};")
    for tau, tx, ry, _ in pro:
        if abs(tau - 0.90) < 1e-6:
            t.append(rf"\filldraw[fill=cOrange, draw=cOrangeEdge, line width=0.68pt] ({mx(tx):.4f}, {my(ry):.4f}) circle (0.098);")
            t.append(rf"\draw[cOrange, line width=0.46pt] ({mx(tx):.4f}, {my(ry):.4f}) circle (0.148);")
        else:
            t.append(rf"\filldraw[fill=white, draw=cOrangeEdge, line width=0.72pt] ({mx(tx):.4f}, {my(ry):.4f}) circle (0.070);")

    p05, p07, p10 = pro[0], next(p for p in pro if abs(p[0] - 0.70) < 1e-6), pro[-1]
    t.append(rf"\node[anchor=north east, inner sep=0pt, font=\fontsize{{6.3}}{{6.8}}\selectfont, text=cOrangeEdge] at ({mx(p05[1])+0.24:.4f}, {my(p05[2])-0.13:.4f}) {{$\tau{{=}}0.50$}};")
    t.append(rf"\node[anchor=south west, inner sep=0pt, font=\fontsize{{6.3}}{{6.8}}\selectfont, text=cOrangeEdge] at ({mx(p07[1])+0.07:.4f}, {my(p07[2])+0.07:.4f}) {{$\tau{{=}}0.70$}};")
    t.append(rf"\draw[cOrangeEdge, line width=0.48pt] ({mx(p09[1])+0.10:.4f}, {my(p09[2])+0.12:.4f}) -- ({mx(p09[1])+0.40:.4f}, {my(p09[2])+0.46:.4f});")
    t.append(rf"\node[anchor=west, align=left, inner sep=0pt, font=\fontsize{{6.6}}{{7.3}}\selectfont\bfseries, text=cOrangeEdge] at ({mx(p09[1])+0.43:.4f}, {my(p09[2])+0.50:.4f}) {{\textsc{{Clear}}-Pro\\($\tau{{=}}0.90$)}};")
    t.append(rf"\node[anchor=south, inner sep=0pt, font=\fontsize{{6.3}}{{6.8}}\selectfont, text=cOrangeEdge] at ({mx(p10[1])+0.05:.4f}, {my(p10[2])+0.12:.4f}) {{$\tau{{=}}1.00$}};")

    cb = sd[("Overall", "CLEAR-Balance")]
    cl = sd[("Overall", "CLEAR")]
    lf = sd[("Overall", "Local-first")]
    bt = sd[("Overall", "Budget-transfer cascade")]

    x, y, s = mx(float(cb["Tok"])), my(float(cb["Rev"])), 0.088
    t.append(rf"\filldraw[fill=cBlue, draw=cBlueEdge, line width=0.52pt] ({x:.4f},{y+s:.4f}) -- ({x-s*0.92:.4f},{y-s*0.72:.4f}) -- ({x+s*0.92:.4f},{y-s*0.72:.4f}) -- cycle;")
    t.append(rf"\node[anchor=south, inner sep=0pt, font=\fontsize{{6.7}}{{7.2}}\selectfont\bfseries, text=cBlueEdge] at ({x:.4f}, {y+0.125:.4f}) {{\textsc{{Clear}}-Bal}};")

    x, y, s = mx(float(lf["Tok"])), my(float(lf["Rev"])), 0.085
    t.append(rf"\filldraw[fill=cGreen, draw=cInk, line width=0.52pt] ({x:.4f},{y+s:.4f}) -- ({x+s:.4f},{y:.4f}) -- ({x:.4f},{y-s:.4f}) -- ({x-s:.4f},{y:.4f}) -- cycle;")
    t.append(rf"\draw[cGreen, line width=0.48pt] ({x-0.08:.4f}, {y-0.05:.4f}) -- ({x-0.36:.4f}, {y-0.27:.4f});")
    t.append(rf"\node[anchor=east, inner sep=0pt, font=\fontsize{{6.55}}{{7.0}}\selectfont\bfseries, text=cGreen] at ({x-0.40:.4f}, {y-0.29:.4f}) {{Local-first}};")

    x, y, s = mx(float(cl["Tok"])), my(float(cl["Rev"])), 0.072
    t.append(rf"\filldraw[fill=cSlate, draw=cSlateEdge, line width=0.52pt] ({x-s:.4f},{y-s:.4f}) rectangle ({x+s:.4f},{y+s:.4f});")
    t.append(rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{6.7}}{{7.2}}\selectfont\bfseries, text=cSlateEdge] at ({x:.4f}, {y-0.125:.4f}) {{\textsc{{Clear}}}};")

    x, y, s = mx(float(bt["Tok"])), my(float(bt["Rev"])), 0.072
    t.append(rf"\filldraw[fill=white, draw=cMuted, line width=0.52pt] ({x-s:.4f},{y-s:.4f}) rectangle ({x+s:.4f},{y+s:.4f});")
    t.append(rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{6.4}}{{6.9}}\selectfont, text=cMuted] at ({x+0.115:.4f}, {y-0.01:.4f}) {{Budget transfer}};")

    t.append(rf"\filldraw[fill=white, draw=cMuted, line width=0.68pt] ({mx(wcl_x):.4f}, {my(wcl_y):.4f}) circle (0.075);")
    t.append(rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{6.4}}{{6.9}}\selectfont, text=cMuted] at ({mx(wcl_x)+0.115:.4f}, {my(wcl_y):.4f}) {{CRC (envelope)}};")

    # Retention calibration inset with larger readable fonts (5.8-6.1 pt)
    ix0, iy0, iw, ih = left_pad + 0.60, bot_pad + 0.48, 1.94, 1.15
    t.append(rf"\filldraw[fill=white, draw=cSep, line width=0.45pt] ({ix0-0.48:.4f}, {iy0-0.40:.4f}) rectangle ({ix0+iw+0.15:.4f}, {iy0+ih+0.28:.4f});")
    t.append(rf"\node[anchor=south, inner sep=0pt, font=\fontsize{{6.0}}{{6.5}}\selectfont\bfseries, text=cInk] at ({ix0+iw/2:.4f}, {iy0+ih+0.05:.4f}) {{Retention calibration}};")

    def imx(v):
        return ix0 + (v - 0.45) / (1.03 - 0.45) * iw

    def imy(v):
        return iy0 + (v - 45.0) / (103.0 - 45.0) * ih

    t.append(rf"\draw[cInk, line width=0.45pt] ({ix0:.4f}, {iy0:.4f}) rectangle ({ix0+iw:.4f}, {iy0+ih:.4f});")
    t.append(rf"\draw[cMuted, densely dashed, line width=0.46pt] ({imx(0.45):.4f}, {imy(45):.4f}) -- ({imx(1.03):.4f}, {imy(103):.4f});")
    ipts = " -- ".join(f"({imx(tau):.4f}, {imy(ret):.4f})" for tau, _, _, ret in pro)
    t.append(rf"\draw[cOrange, line width=0.84pt] {ipts};")
    for tau, _, _, ret in pro:
        is_def = abs(tau - 0.90) < 1e-6
        t.append(rf"\filldraw[fill={'cOrange' if is_def else 'white'}, draw=cOrangeEdge, line width=0.46pt] ({imx(tau):.4f}, {imy(ret):.4f}) circle ({0.056 if is_def else 0.044});")
    for tv in [0.5, 0.75, 1.0]:
        t.append(rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{5.6}}{{6.0}}\selectfont, text=cMuted] at ({imx(tv):.4f}, {iy0-0.05:.4f}) {{{tv:g}}};")
    for rv in [50, 75, 100]:
        t.append(rf"\node[anchor=east, inner sep=0pt, font=\fontsize{{5.6}}{{6.0}}\selectfont, text=cMuted] at ({ix0-0.05:.4f}, {imy(rv):.4f}) {{{rv}}};")
    t.append(rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{5.8}}{{6.2}}\selectfont, text=cInk] at ({ix0+iw/2:.4f}, {iy0-0.23:.4f}) {{Target $\tau$}};")
    t.append(rf"\node[anchor=south, rotate=90, inner sep=0pt, font=\fontsize{{5.8}}{{6.2}}\selectfont, text=cInk] at ({ix0-0.35:.4f}, {iy0+ih/2:.4f}) {{Ret. (\%)}};")

    t.append(r"\end{tikzpicture}")
    return compile_fig("tradeoff_unified_v3", t)


def build_sensitivity() -> Path:
    """Square 3x3 sensitivity grid (every subplot strictly square pw x pw, overall ~7.70 x 7.55 cm) with enlarged fonts."""
    with (DATA / "sweep.csv").open(encoding="utf-8", newline="") as f:
        srows = list(csv.DictReader(f))

    methods = [
        ("CLEAR", r"\textsc{Clear}"),
        ("CLEAR-Balance", r"\textsc{Clear}-Bal"),
        ("CLEAR-Pro", r"\textsc{Clear}-Pro"),
    ]
    cols = [
        ("audit", 1.0, r"(a) Audit size ($\times$)"),
        ("E", 10.0, r"(b) $E$ limit (\%)"),
        ("B", 3.0, r"(c) $B$ limit (\%)"),
    ]

    # Exact ACL single-column width: 7.70 cm; strictly square panels pw = ph!
    W = 7.70
    left_pad = 1.02
    right_pad = 0.08
    gap_c = 0.24
    pw = (W - left_pad - right_pad - 2 * gap_c) / 3.0  # 2.04 cm exact
    ph = pw  # STRICTLY SQUARE sub-panels!
    gap_r = 0.22
    bot_pad = 0.72

    ymin, ymax = -19.5, 17.5
    yticks = [-15, 0, 15]

    t = [r"\begin{tikzpicture}[x=1cm, y=1cm]"]
    y_leg = bot_pad + 3 * ph + 2 * gap_r + 0.28
    t.append(rf"\path (0, {y_leg+0.14:.4f}) -- ({W:.4f}, {y_leg+0.14:.4f});")
    cx_leg = left_pad + 1.5 * pw + gap_c

    t.append(rf"\draw[cBlue, line width=1.10pt] ({cx_leg-3.25:.4f}, {y_leg:.4f}) -- ({cx_leg-2.80:.4f}, {y_leg:.4f});")
    t.append(rf"\filldraw[fill=cBlue, draw=cBlueEdge, line width=0.52pt] ({cx_leg-3.025:.4f}, {y_leg:.4f}) circle (0.064);")
    t.append(rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{7.0}}{{7.5}}\selectfont\bfseries, text=cInk] at ({cx_leg-2.72:.4f}, {y_leg:.4f}) {{$\Delta$RS (pp)}};")

    t.append(rf"\draw[cOrange, densely dashed, line width=1.05pt] ({cx_leg-0.92:.4f}, {y_leg:.4f}) -- ({cx_leg-0.47:.4f}, {y_leg:.4f});")
    t.append(rf"\filldraw[fill=white, draw=cOrangeEdge, line width=0.64pt] ({cx_leg-0.695:.4f}, {y_leg:.4f}) circle (0.064);")
    t.append(rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{7.0}}{{7.5}}\selectfont\bfseries, text=cInk] at ({cx_leg-0.39:.4f}, {y_leg:.4f}) {{$\Delta$TS (pp)}};")

    t.append(rf"\filldraw[fill=white, draw=cInk, line width=0.68pt] ({cx_leg+1.52:.4f}, {y_leg:.4f}) circle (0.072);")
    t.append(rf"\node[anchor=west, inner sep=0pt, font=\fontsize{{6.9}}{{7.4}}\selectfont, text=cMuted] at ({cx_leg+1.65:.4f}, {y_leg:.4f}) {{Default ($0$)}};")

    for ri, (mkey, mdisp) in enumerate(methods):
        y0 = bot_pad + (2 - ri) * (ph + gap_r)

        def py(v):
            return y0 + (v - ymin) / (ymax - ymin) * ph

        t.append(
            rf"\node[anchor=south, rotate=90, inner sep=0pt, font=\fontsize{{7.1}}{{7.6}}\selectfont\bfseries, text=cInk] "
            rf"at (0.34, {y0+ph/2:.4f}) {{{mdisp}}};"
        )

        for ci, (factor, base_val, ctitle) in enumerate(cols):
            x0 = left_pad + ci * (pw + gap_c)
            pts_f = sorted(
                [(float(r["scale"]) * base_val, float(r["dRev"]), float(r["dTok"]))
                 for r in srows if r["method"] == mkey and r["factor"] == factor],
                key=lambda x: x[0],
            )
            assert len(pts_f) == 5
            xs = [p[0] for p in pts_f]
            rs_map = {p[0]: p[1] for p in pts_f}
            ts_map = {p[0]: p[2] for p in pts_f}
            xmin, xmax = xs[0], xs[-1]

            def px(v):
                return x0 + 0.17 + (v - xmin) / (xmax - xmin) * (pw - 0.34)

            for tk in yticks:
                if tk == 0:
                    t.append(rf"\draw[cZero, line width=0.46pt] ({x0:.4f}, {py(0):.4f}) -- ({x0+pw:.4f}, {py(0):.4f});")
                else:
                    t.append(rf"\draw[cGrid, line width=0.40pt] ({x0:.4f}, {py(tk):.4f}) -- ({x0+pw:.4f}, {py(tk):.4f});")

            for xv in xs:
                t.append(rf"\draw[cGrid, line width=0.34pt] ({px(xv):.4f}, {y0:.4f}) -- ({px(xv):.4f}, {y0+ph:.4f});")

            if ci == 0:
                for tk in yticks:
                    lbl = rf"$-${abs(tk)}" if tk < 0 else str(tk)
                    t.append(rf"\draw[cInk, line width=0.44pt] ({x0:.4f}, {py(tk):.4f}) -- ({x0-0.055:.4f}, {py(tk):.4f});")
                    t.append(
                        rf"\node[anchor=east, inner sep=0pt, font=\fontsize{{6.4}}{{6.8}}\selectfont, "
                        rf"text={'cInk' if tk==0 else 'cMuted'}] at ({x0-0.095:.4f}, {py(tk):.4f}) {{{lbl}}};"
                    )

            if ri == 2:
                # Show 3 clean ticks (or 5 where short) so enlarged 6.1pt ticks never collide
                tick_xs = xs if factor == "E" else [xs[0], xs[1], xs[2], xs[3], xs[4]]
                for xv in tick_xs:
                    tl = f"{xv:g}"
                    t.append(rf"\draw[cInk, line width=0.44pt] ({px(xv):.4f}, {y0:.4f}) -- ({px(xv):.4f}, {y0-0.055:.4f});")
                    # Slightly smaller font for 4-char decimals like 2.25 / 3.75 / 0.75 so zero collision!
                    fsz = 5.65 if len(tl) >= 4 else 6.2
                    t.append(
                        rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{{fsz}}}{{{fsz+0.4}}}\selectfont, "
                        rf"text={'cInk' if abs(xv-base_val)<1e-9 else 'cMuted'}] at ({px(xv):.4f}, {y0-0.092:.4f}) {{{tl}}};"
                    )
                t.append(
                    rf"\node[anchor=north, inner sep=0pt, font=\fontsize{{6.9}}{{7.4}}\selectfont\bfseries, text=cInk] "
                    rf"at ({x0+pw/2:.4f}, {y0-0.37:.4f}) {{{ctitle}}};"
                )

            ts_pts = " -- ".join(f"({px(xv):.4f}, {py(ts_map[xv]):.4f})" for xv in xs)
            rs_pts = " -- ".join(f"({px(xv):.4f}, {py(rs_map[xv]):.4f})" for xv in xs)
            t.append(rf"\draw[cOrange, densely dashed, line width=0.98pt] {ts_pts};")
            t.append(rf"\draw[cBlue, line width=1.08pt] {rs_pts};")

            for xv in xs:
                if abs(xv - base_val) < 1e-9:
                    continue
                t.append(rf"\filldraw[fill=white, draw=cOrangeEdge, line width=0.60pt] ({px(xv):.4f}, {py(ts_map[xv]):.4f}) circle (0.054);")
                t.append(rf"\filldraw[fill=cBlue, draw=cBlueEdge, line width=0.48pt] ({px(xv):.4f}, {py(rs_map[xv]):.4f}) circle (0.054);")

            t.append(rf"\filldraw[fill=white, draw=cInk, line width=0.68pt] ({px(base_val):.4f}, {py(0):.4f}) circle (0.072);")
            t.append(rf"\draw[cInk, line width=0.58pt] ({x0:.4f}, {y0:.4f}) rectangle ({x0+pw:.4f}, {y0+ph:.4f});")

    t.append(r"\end{tikzpicture}")
    return compile_fig("sensitivity_unified_v3", t)


def render_main():
    build_risk()
    build_ablation()
    build_tradeoff()
    build_sensitivity()
