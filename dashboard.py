"""
Explainable AI for Diabetic Retinopathy Grading with Uncertainty-Aware Referral and Resource-Constrained Prioritization
Screening dashboard (research prototype)
Run:  streamlit run dashboard.py
"""
import base64, time, datetime
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st, torch
from PIL import Image
import plotly.graph_objects as go

from core.engine import (CFG, GRADES, SHORT, preprocess, quality_check, load_models, find_weights, grade, decide,
                         explain, roi_boxes, overlay, draw_boxes)
from core.report import build_pdf

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Explainable AI for DR Grading", page_icon=str(ROOT / "assets" / "eye_logo.png"), layout="wide", initial_sidebar_state="expanded")

NAVY, TEAL, INK, MUTED, LINE = "#13315C", "#0B7A75", "#1B2A3A", "#5B6B7F", "#E2E8F0"
GCOL = ["#2E7D32", "#7CB342", "#E0A100", "#EF6C00", "#C62828"]           # grade colours (0–4)
LCOL = {"urgent": "#C62828", "refer": "#EF6C00", "review": "#C99100", "routine": "#2E7D32"}
LTXT = {"urgent": "Urgent", "refer": "Refer", "review": "Human review", "routine": "Routine"}
PHASES = ["Patient & image", "AI grading", "Reliability", "Explainability", "Referral & priority", "Final report"]
PDESC = ["Patient details, fundus photograph and an automatic image-quality check",
         "Five independently trained models grade the image from 0 to 4",
         "Uncertainty and a conformal set of plausible grades",
         "<b>Grad-CAM</b>: a heat map of the parts of the image the AI relied on (red = most important). "
         "<b>ROI</b>: boxes drawn around the most important regions, usually lesions, that drove the grade",
         "Referral rule fixed in advance and a priority score for the queue",
         "One-page report for the patient record"]

SUBT = {4: '<div style="font-size:.82rem;font-weight:700;color:#0B7A75;margin:-2px 0 4px 0">(Grad-CAM &amp; ROI)</div>'}

def b64(path):
    try: return base64.b64encode(Path(path).read_bytes()).decode()
    except Exception: return ""
LOGO = b64(ROOT / "assets" / "college_logo.png")
EYE = b64(ROOT / "assets" / "eye_logo.png")

# ------------------------------------------------------------------ style
st.markdown(f"""
<style>
.block-container {{padding-top: 1.4rem; padding-bottom: 1.6rem; max-width: 1380px;}}
[data-testid="stHeader"] {{background: transparent;}}
h1, h2, h3, h4 {{color: {NAVY};}}
/* sidebar */
section[data-testid="stSidebar"] {{background: linear-gradient(180deg, #0E2747 0%, #13315C 100%);}}
section[data-testid="stSidebar"] * {{color: #E6EDF6;}}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{padding-top: 1rem;}}
section[data-testid="stSidebar"] [data-testid="stRadio"], section[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{gap: 4px; width: 100% !important;}}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {{width: 100%;}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] {{display: flex; box-sizing: border-box; padding: 10px 14px; border-radius: 10px; width: 100%; min-width: 236px; margin: 0; transition: background .15s; cursor: pointer;}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{background: rgba(255,255,255,.08);}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{display: none;}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{background: {TEAL}; box-shadow: 0 2px 8px rgba(0,0,0,.25);}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{font-size: .98rem; font-weight: 600;}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p span[role="img"] {{margin-right: 8px;}}
section[data-testid="stSidebar"] hr {{border-color: rgba(255,255,255,.15); margin: 14px 0;}}
.sb-brand {{display: flex; align-items: center; gap: 12px; margin-bottom: 6px;}}
.sb-brand img {{width: 58px; height: 58px; background: #fff; border-radius: 14px; padding: 3px; flex-shrink: 0; box-shadow: 0 2px 8px rgba(0,0,0,.25);}}
.sb-t {{font-size: 1.22rem; font-weight: 800; color: #fff; line-height: 1.1;}}
.sb-s {{font-size: .78rem; color: #A9BCD6 !important; line-height: 1.3;}}
.sb-status {{background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14); border-radius: 12px; padding: 10px 12px; font-size: .84rem; line-height: 1.5;}}
.dot {{display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px;}}
.sb-foot {{font-size: .74rem; color: #A9BCD6 !important; line-height: 1.45;}}
/* cards */
[class*="st-key-card"] {{background: #FFFFFF; border-radius: 14px; box-shadow: 0 1px 3px rgba(19,49,92,.06), 0 4px 14px rgba(19,49,92,.05);}}
.ct {{font-size: .80rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: {TEAL}; margin-bottom: 8px;}}
.appbar {{display: flex; justify-content: space-between; align-items: center; gap: 16px; background: #fff; border: 1px solid {LINE};
          border-left: 6px solid {TEAL}; border-radius: 14px; padding: 14px 22px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(19,49,92,.05);}}
.ab-t {{font-size: 1.55rem; font-weight: 800; color: {NAVY}; line-height: 1.15;}}
.ab-s {{font-size: .92rem; color: {MUTED}; margin-top: 2px;}}
.ab-r {{display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end;}}
.tag {{background: #EEF4FA; color: {NAVY}; border: 1px solid #D5E2F0; border-radius: 20px; padding: 5px 12px; font-size: .8rem; font-weight: 600; white-space: nowrap;}}
/* hero */
.hero {{display: flex; align-items: center; gap: 26px; background: linear-gradient(115deg, {NAVY} 0%, #12507A 55%, {TEAL} 100%);
        color: #fff; padding: 26px 32px; border-radius: 18px; margin-bottom: 16px;}}
.hero img {{width: 104px; height: 104px; object-fit: contain; background: #fff; border-radius: 18px; padding: 6px; flex-shrink: 0; box-shadow: 0 4px 14px rgba(0,0,0,.25);}}
.hero > div {{flex: 1;}}
.hero h1 {{color: #fff; margin: 0; font-size: 1.85rem; font-weight: 800; padding: 0; line-height: 1.22;}}
.hero .h2 {{color: #E3F2FD; font-size: 1.05rem; margin-top: 4px;}}
.hero .h3 {{color: #B8D4EC; font-size: .86rem; margin-top: 8px;}}
/* KPI grid */
.kgrid {{display: grid; gap: 14px; margin-bottom: 16px;}}
.kcard {{background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px; border-top: 4px solid {TEAL};
         box-shadow: 0 1px 3px rgba(19,49,92,.05);}}
.kv {{font-size: 1.75rem; font-weight: 800; color: {NAVY}; line-height: 1.1;}}
.kl {{font-size: .84rem; color: {MUTED}; margin-top: 4px; line-height: 1.35;}}
/* workflow */
.wgrid {{display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin-bottom: 16px;}}
.wcard {{background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 16px; box-shadow: 0 1px 3px rgba(19,49,92,.05);}}
.wn {{width: 30px; height: 30px; border-radius: 50%; background: {NAVY}; color: #fff; font-weight: 800; display: flex; align-items: center;
      justify-content: center; font-size: .95rem; margin-bottom: 8px;}}
.wt {{font-weight: 700; color: {NAVY}; font-size: .98rem;}}
.wd {{font-size: .82rem; color: {MUTED}; line-height: 1.4; margin-top: 3px;}}
.sec {{font-size: 1.15rem; font-weight: 800; color: {NAVY}; margin: 6px 0 10px 0;}}
/* stepper */
.step {{display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 14px;}}
.step > div {{display: flex; align-items: center; gap: 9px; padding: 9px 12px; border-radius: 12px; font-size: .86rem; font-weight: 600;}}
.step .n {{flex: 0 0 26px; height: 26px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: .85rem;}}
.s-done {{background: #E6F4F2; color: {TEAL}; border: 1px solid #A7D8D2;}} .s-done .n {{background: {TEAL}; color: #fff;}}
.s-now {{background: {NAVY}; color: #fff; box-shadow: 0 3px 10px rgba(19,49,92,.25);}} .s-now .n {{background: #fff; color: {NAVY};}}
.s-lock {{background: #F1F4F8; color: #97A3B3; border: 1px dashed #CBD3DE;}} .s-lock .n {{background: #DDE3EA; color: #8592A3;}}
/* grade card, chips, banner */
.gcard {{border-radius: 14px; padding: 16px 20px; color: #fff;}}
.gc1 {{font-size: .74rem; letter-spacing: .08em; text-transform: uppercase; opacity: .9; font-weight: 700;}}
.gc2 {{font-size: 1.65rem; font-weight: 800; line-height: 1.2; margin: 4px 0 8px 0;}}
.gc3 {{display: flex; gap: 18px; font-size: .9rem;}}
.chip {{display: inline-block; padding: 3px 9px; border-radius: 14px; margin: 2px 2px 2px 0; font-weight: 700; font-size: .74rem; color: #fff;}}
.chip-off {{background: #EEF1F5 !important; color: #A3AEBC !important;}}
.banner {{display: flex; justify-content: space-between; align-items: center; gap: 12px; border-radius: 14px; padding: 14px 22px; color: #fff; margin-bottom: 14px;}}
.bn1 {{font-size: 1.3rem; font-weight: 800;}} .bn2 {{font-size: .92rem; opacity: .95;}}
.verdict {{border-radius: 12px; padding: 12px 16px; color: #fff; font-weight: 800; font-size: 1.05rem; margin-bottom: 10px;}}
.note {{background: #F4F8FB; border-left: 4px solid {TEAL}; padding: 10px 14px; border-radius: 8px; color: #33475B; font-size: .9rem; line-height: 1.5;}}
.small {{font-size: .82rem; color: {MUTED}; line-height: 1.45;}}
/* mini metrics */
.mrow {{display: grid; gap: 10px;}}
.mm {{background: #F7F9FC; border: 1px solid {LINE}; border-radius: 12px; padding: 10px 14px;}}
.mm .l {{font-size: .78rem; color: {MUTED}; font-weight: 600;}}
.mm .v {{font-size: 1.35rem; font-weight: 800; color: {NAVY}; line-height: 1.2;}}
.bar {{height: 6px; background: #E3E9F1; border-radius: 3px; margin-top: 6px;}} .bar > div {{height: 6px; border-radius: 3px;}}
.votes {{display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px;}}
.vote {{border: 1px solid {LINE}; border-radius: 10px; padding: 8px 6px; text-align: center; background: #FAFBFD;}}
.vote .m {{font-size: .74rem; color: {MUTED}; font-weight: 600;}}
/* key-value report table */
.kv-t {{width: 100%; border-collapse: collapse; font-size: .9rem;}}
.kv-t td {{padding: 8px 4px; border-bottom: 1px solid #EEF2F6; vertical-align: middle;}}
.kv-t td:first-child {{color: {MUTED}; font-weight: 600; width: 40%;}}
.kv-t td:last-child {{color: {INK}; font-weight: 600;}}
.roi {{width: 100%; border-collapse: collapse; font-size: .86rem; margin-top: 4px;}}
.roi th {{text-align: left; color: {MUTED}; font-weight: 600; border-bottom: 1px solid {LINE}; padding: 5px 4px;}}
.roi td {{padding: 5px 4px; border-bottom: 1px solid #F0F3F7;}}
div[data-testid="stImageCaption"], [data-testid="caption"] {{color: {MUTED};}}
.stTabs [data-baseweb="tab-list"] {{gap: 6px;}}
.stTabs [data-baseweb="tab"] {{font-weight: 600; padding: 8px 14px;}}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner=False)
def get_models(folder: str):
    import os
    if len(find_weights(Path(folder))) < 5 and os.environ.get("WEIGHTS_REPO"):      # e.g. "username/retinaguard-weights"
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=os.environ["WEIGHTS_REPO"], allow_patterns=["*.pth"], local_dir=folder,
                          token=os.environ.get("HF_TOKEN"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, paths = load_models(Path(folder), dev)
    return models, paths, dev

ss = st.session_state
for k, v in dict(phase=1, done=0, patient={}, raw=None, img=None, q=None, g=None, d=None, cams=None, boxes=None, queue=[],
                 t_grade=None, t_cam=None).items():
    ss.setdefault(k, v)

def reset_case():
    for k in ["raw", "raw_prev", "raw_shape", "img", "q", "g", "d", "cams", "boxes", "t_grade", "t_cam"]: ss[k] = None
    ss.logged = False
    ss.phase, ss.done, ss.patient = 1, 0, {}

# ------------------------------------------------------------------ sidebar
PAGES = {":material/home: Home": "home", ":material/stethoscope: New screening": "screen", ":material/format_list_numbered: Screening queue": "queue",
         ":material/insights: Model evidence": "evidence", ":material/verified_user: About & safety": "about"}
PAGE_KEYS = list(PAGES)
with st.sidebar:
    st.markdown(f'<div class="sb-brand"><img src="data:image/png;base64,{EYE}"><div><div class="sb-t">DR Screening System</div>'
                f'<div class="sb-s">Explainable and Uncertainty-Aware AI · B.Tech Major Project</div></div></div>', unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)
    ss.setdefault("nav", PAGE_KEYS[0])
    page = PAGES[st.radio("Navigate", PAGE_KEYS, key="nav", label_visibility="collapsed")]
    st.markdown("<hr>", unsafe_allow_html=True)
    MODELS = None
    try:
        with st.spinner("Loading the five MaxViT-Tiny fold models…"):
            MODELS, PATHS, DEV = get_models(str(ROOT / "weights"))
        st.markdown(f'<div class="sb-status"><span class="dot" style="background:#4ADE80"></span><b>System ready</b><br>'
                    f'MaxViT-Tiny · 5-fold ensemble<br>Running on {DEV.type.upper()}</div>', unsafe_allow_html=True)
    except Exception as e:
        st.markdown('<div class="sb-status"><span class="dot" style="background:#F87171"></span><b>Model weights not found</b><br>'
                    'Put the five <code>…fold0…4_best.pth</code> files in the <code>weights</code> folder.</div>', unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="sb-foot">Government Hydro Engineering College Bandla<br>Dept. of CSE (AI &amp; DS) · Bilaspur (H.P.)<br><br>'
                'Research prototype – not a certified medical device.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ helpers
def appbar(title, sub, tags=()):
    t = "".join(f'<span class="tag">{x}</span>' for x in tags)
    st.markdown(f'<div class="appbar"><div><div class="ab-t">{title}</div><div class="ab-s">{sub}</div></div><div class="ab-r">{t}</div></div>',
                unsafe_allow_html=True)

def ctitle(t): st.markdown(f'<div class="ct">{t}</div>', unsafe_allow_html=True)

def card(key, height="content"):
    return st.container(border=True, key=f"card_{key}", height=height)

def stepper():
    html = '<div class="step">'
    for i, p in enumerate(PHASES, start=1):
        cls = "s-now" if i == ss.phase else ("s-done" if i <= ss.done else "s-lock")
        n = "✓" if (i <= ss.done and i != ss.phase) else str(i)
        html += f'<div class="{cls}"><span class="n">{n}</span><span>{p}</span></div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)

def nav(next_label=None, can_next=True):
    c1, _, c3 = st.columns([1, 3, 1.3])
    if ss.phase > 1 and c1.button("Back", icon=":material/arrow_back:", width="stretch"): ss.phase -= 1; st.rerun()
    if next_label and c3.button(next_label, icon=":material/arrow_forward:", type="primary", width="stretch", disabled=not can_next):
        ss.phase += 1; st.rerun()

RISK = {0: "Low risk", 1: "Low risk", 2: "Moderate risk", 3: "High risk", 4: "High risk"}
RISK_COL = {"Low risk": "#1B7F3B", "Moderate risk": "#B45309", "High risk": "#C62828"}

def risk_badge(k):
    r = RISK[k]; c = RISK_COL[r]
    return (f'<span style="display:inline-flex;align-items:center;gap:7px;background:#FFFFFF;color:{c};border:1.5px solid {c};'
            f'border-radius:999px;padding:3px 12px 3px 9px;font-size:.82rem;font-weight:800;letter-spacing:.04em;'
            f'text-transform:uppercase;box-shadow:0 1px 3px rgba(0,0,0,.18)">'
            f'<span style="width:9px;height:9px;border-radius:50%;background:{c};display:inline-block"></span>{r}</span>')

def grade_card(g):
    st.markdown(f"""<div class="gcard" style="background:{GCOL[g['pred']]}"><div class="gc1">AI grade · 5-model ensemble</div>
    <div class="gc2">{GRADES[g['pred']]}</div>
    <div style="margin:2px 0 10px 0">{risk_badge(g['pred'])}</div><div class="gc3"><span>Confidence <b>{g['confidence']*100:.0f}%</b></span>
    <span>P(referable) <b>{g['p_referable']*100:.0f}%</b></span></div></div>""", unsafe_allow_html=True)

def chips(grades_in):
    return "".join(f'<span class="chip {"" if k in grades_in else "chip-off"}" style="background:{GCOL[k]}">{SHORT[k]}</span>' for k in range(5))

def mini(label, value, frac=None, color=TEAL):
    bar = f'<div class="bar"><div style="width:{max(2, min(100, frac*100)):.0f}%;background:{color}"></div></div>' if frac is not None else ""
    return f'<div class="mm"><div class="l">{label}</div><div class="v">{value}</div>{bar}</div>'

def quality_label(q):
    """Quality grade from the sharpness/contrast percentiles of the development set."""
    if q["retina_fraction"] <= 0.05:
        return "Poor", "No retina detected – please upload a colour fundus photograph.", "#C62828"
    low = min(q["sharp_pct"], q["contrast_pct"])
    if not q["ok"]:
        return "Poor", ("Poor — below the usual quality range. The image is blurrier or darker than 95% of development images; "
                        "please re-capture if possible."), "#C62828"
    if low >= 0.5:
        return "Good", ("Good — above-average quality. Image quality is within the range seen during development."), "#2E7D32"
    return "Acceptable", ("Acceptable — below-average quality. Image quality is within the range seen during development."), "#C99100"

def unc_level(u):
    """Low / Moderate / High, using the two thresholds fixed on out-of-fold data."""
    if u <= CFG["auto_report_uncertainty"]: return "Low", "#2E7D32"
    if u < CFG["second_look_uncertainty"]: return "Moderate", "#C99100"
    return "High", "#C62828"

def norm_entropy(g): return float(g["total_entropy"] / np.log(5))

ACTION = {"urgent": "URGENT REFERRAL", "refer": "REFER — review soon", "review": "HUMAN REVIEW — uncertain", "routine": "ROUTINE FOLLOW-UP"}

def grade_set_text(gs):
    names = [GRADES[k] for k in gs]
    return f"<b>{names[0]}</b>" if len(names) == 1 else "one of " + ", ".join(f"<b>{n}</b>" for n in names[:-1]) + f" or <b>{names[-1]}</b>"

PLOT_FONT = dict(family="Source Sans Pro, Arial, sans-serif", color=INK, size=13)

def prob_chart(probs, height=250):
    fig = go.Figure(go.Bar(x=[p * 100 for p in probs], y=GRADES, orientation="h", marker_color=GCOL, marker_line_width=0,
                           text=[f"{p*100:.1f}%" for p in probs], textposition="outside", cliponaxis=False))
    fig.update_layout(height=height, margin=dict(l=8, r=40, t=4, b=34), font=PLOT_FONT, bargap=.35,
                      xaxis=dict(range=[0, 100], title="Probability (%)", gridcolor="#EEF2F6", zeroline=False),
                      yaxis=dict(autorange="reversed"), plot_bgcolor="white", paper_bgcolor="white")
    return fig

def vote_chart(fold_probs, votes, height=270):
    fig = go.Figure()
    names = [f"Fold {i+1}" for i in range(len(fold_probs))]
    for k in range(5):
        fig.add_trace(go.Bar(y=names, x=[p[k] * 100 for p in fold_probs], orientation="h", name=GRADES[k], marker_color=GCOL[k],
                             marker_line_width=0, hovertemplate="%{y}: " + GRADES[k] + " %{x:.1f}%<extra></extra>"))
    for i, v in enumerate(votes):
        fig.add_annotation(x=1.01, xref="paper", y=names[i], yref="y", text=f"<b>Vote: {SHORT[v]}</b>", showarrow=False,
                           xanchor="left", font=dict(size=13, color=GCOL[v]))
    fig.update_layout(barmode="stack", height=height, margin=dict(l=8, r=120, t=6, b=46), font=PLOT_FONT, bargap=.3,
                      xaxis=dict(range=[0, 100], title="Probability given to each grade (%)", gridcolor="#EEF2F6", zeroline=False),
                      yaxis=dict(autorange="reversed"), plot_bgcolor="white", paper_bgcolor="white",
                      showlegend=False)
    return fig

def entropy_bar(v, height=120):
    fig = go.Figure()
    for lo, hi, col in [(0, .33, "#D7EFD9"), (.33, .66, "#FFF1C9"), (.66, 1, "#FDE3C3")]:
        fig.add_shape(type="rect", x0=lo, x1=hi, y0=0, y1=1, fillcolor=col, line_width=0, layer="below")
    fig.add_trace(go.Bar(x=[v], y=[0.5], width=[0.42], orientation="h", marker_color=NAVY, text=[f"{v:.3f}"], textposition="outside",
                         cliponaxis=False, hoverinfo="skip"))
    fig.update_layout(height=height, margin=dict(l=8, r=40, t=4, b=36), font=PLOT_FONT, showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
                      xaxis=dict(range=[0, 1], tickvals=[0, .25, .5, .75, 1], title="0 = one grade only · 1 = evenly spread",
                                 title_font=dict(size=11, color=MUTED), gridcolor="#EEF2F6", zeroline=False),
                      yaxis=dict(range=[0, 1], visible=False))
    return fig

def gauge(value, title, steps, maxv=1.0, suffix="", color=NAVY, height=230, fmt=None):
    num = dict(suffix=suffix, font=dict(size=34, color=color))
    if fmt: num["valueformat"] = fmt
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value, number=num, title=dict(text=title, font=dict(size=14, color=MUTED)),
                                 gauge=dict(axis=dict(range=[0, maxv], tickfont=dict(size=11, color=MUTED)), bar=dict(color=color, thickness=.32),
                                            borderwidth=0, steps=steps)))
    fig.update_layout(height=height, margin=dict(l=30, r=30, t=46, b=6), font=PLOT_FONT, paper_bgcolor="white")
    return fig

def queue_row(pid, name, g, d):
    return {"ID": pid, "Name": name or "", "Grade": g["pred"], "Grade name": GRADES[g["pred"]],
            "Confidence %": round(g["confidence"] * 100, 1), "P(referable) %": round(g["p_referable"] * 100, 1),
            "Refer": "Yes" if d["refer"] else "No", "Uncertainty": f'{unc_level(g["uncertainty"])[0]} ({g["uncertainty"]:.3f})',
            "Level": LTXT[d["level"]], "Action": ACTION[d["level"]], "Priority": round(d["priority"], 1), "level": d["level"]}

def need_models():
    if MODELS is None:
        st.warning("The model weights are not loaded yet – see the status panel in the sidebar.", icon=":material/warning:"); st.stop()

# =================================================================== HOME
if page == "home":
    st.markdown(f"""<div class="hero"><img src="data:image/png;base64,{EYE}" alt="Eye logo"><div><h1>Explainable AI for Diabetic Retinopathy Grading with Uncertainty-Aware Referral and Resource-Constrained Prioritization</h1>
    <div class="h2">B.Tech Major Project · Session 2026–27</div>
    <div class="h3">Government Hydro Engineering College Bandla · Department of CSE (AI &amp; DS) · Mentor: Dr. Ravi Kumar ·
    Team: <b>Team Leader – Ashutosh Sharma</b> · Priya, Abhishek Kumar, Pulkita Sharma</div></div><img src="data:image/png;base64,{LOGO}" alt="College logo"></div>""", unsafe_allow_html=True)
    k = [("0.926", "Test QWK – agreement with expert grades"), ("87.0%", "Test accuracy on 539 unseen images"), ("96.7%", "Referral sensitivity (threshold fixed in advance)"),
         ("96.0%", "Accuracy on the 70% most confident cases"), ("97%", "Urgent cases reached with 30% review capacity"),
         ("20", "Deep-learning models compared on one protocol")]
    st.markdown('<div class="kgrid" style="grid-template-columns:repeat(6,1fr)">' +
                "".join(f'<div class="kcard"><div class="kv">{v}</div><div class="kl">{l}</div></div>' for v, l in k) + "</div>", unsafe_allow_html=True)
    st.markdown('<div class="sec">How a screening works</div>', unsafe_allow_html=True)
    st.markdown('<div class="wgrid">' + "".join(f'<div class="wcard"><div class="wn">{i}</div><div class="wt">{p}</div>{SUBT.get(i, "")}<div class="wd">{t}</div></div>'
                                                for i, (p, t) in enumerate(zip(PHASES, PDESC), start=1)) + "</div>", unsafe_allow_html=True)
    a, b = st.columns([1, 3.2], vertical_alignment="center")
    def _start():
        reset_case(); st.session_state.nav = PAGE_KEYS[1]
    a.button("Start a new screening", icon=":material/play_arrow:", type="primary", on_click=_start, width="stretch")
    b.markdown('<div class="note"><b>Why it is different:</b> the AI does not stop at a grade. It reports how reliable the grade is, shows the '
               'evidence on the image, and ranks patients so that urgent cases are seen first when specialist time is limited.</div>',
               unsafe_allow_html=True)

# =================================================================== NEW SCREENING
elif page == "screen":
    p = ss.patient
    tags = ([f"Patient {p.get('id')}"] + ([f"{p['age']} y"] if p.get("age") else []) + ([p["sex"]] if p.get("sex") else [])
            + ([p["eye"]] if p.get("eye") else [])) if p else ["No patient yet"]
    appbar("New screening", f"Phase {ss.phase} of 6 · {PHASES[ss.phase-1]}", tags)
    stepper()
    need_models()

    # ---------------- Phase 1
    if ss.phase == 1:
        a, b = st.columns([1, 1.25])
        with a, card("intake"):
            ctitle("Fundus photograph")
            with st.form("intake", border=False):
                up = st.file_uploader("Colour fundus photograph *", type=["png", "jpg", "jpeg", "tif", "tiff"])
                samples = sorted(x for x in (ROOT / "samples").glob("*") if x.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
                pick = st.selectbox("…or choose a demo image", ["—"] + [x.name for x in samples]) if samples else "—"
                SEXES, EYES = ["Female", "Male", "Other"], ["Right (OD)", "Left (OS)"]
                with st.expander("Patient details (optional)", expanded=False, icon=":material/person:"):
                    c1, c2 = st.columns(2)
                    pid = c1.text_input("Patient ID", p.get("id", ""), placeholder="auto-generated if empty")
                    name = c2.text_input("Name", p.get("name", ""), placeholder="optional")
                    c3, c4 = st.columns(2)
                    c5, c6 = st.columns(2)
                    age = c3.number_input("Age", 1, 110, value=p.get("age"), placeholder="—")
                    sex = c4.selectbox("Sex", SEXES, index=SEXES.index(p["sex"]) if p.get("sex") in SEXES else None, placeholder="Not given")
                    eye = c5.selectbox("Eye", EYES, index=EYES.index(p["eye"]) if p.get("eye") in EYES else None, placeholder="Not given")
                    dur = c6.number_input("Years diabetic", 0, 80, value=p.get("duration"), placeholder="—")
                go_ = st.form_submit_button("Check image", icon=":material/fact_check:", type="primary", width="stretch")
            if go_ and up is None and pick == "—" and ss.raw is None:
                st.error("Please upload a fundus photograph or choose a demo image.")
        with b, card("quality"):
            ctitle("Image & quality check")
            if go_ and (up is not None or pick != "—" or ss.raw is not None):
                with st.spinner("Standardising the image and checking quality…"):
                    if up is not None: ss.raw = np.array(Image.open(up).convert("RGB"))
                    elif pick != "—": ss.raw = np.array(Image.open(ROOT / "samples" / pick).convert("RGB"))
                    ss.img = preprocess(ss.raw); ss.q = quality_check(ss.img)
                    ss.raw_shape = ss.raw.shape
                    _pv = Image.fromarray(ss.raw); _pv.thumbnail((720, 720), Image.Resampling.LANCZOS)
                    ss.raw_prev = np.array(_pv)   # light preview for display only; the model uses the full image
                    ss.g = ss.d = ss.cams = ss.boxes = None
                    ss.patient = dict(id=(pid or "").strip() or f"P-{datetime.datetime.now():%y%m%d-%H%M%S}", name=name, age=age, sex=sex, eye=eye, duration=dur)
                ss.done = max(ss.done, 1)   # no extra page reload: results are drawn in this same pass
            if ss.img is not None:
                i1, i2 = st.columns(2)
                rs = ss.get("raw_shape") or ss.raw.shape
                prev = ss.get("raw_prev") if ss.get("raw_prev") is not None else ss.raw
                i1.image(prev, caption=f"Original photograph · {rs[1]} × {rs[0]} px", width="stretch", output_format="JPEG")
                i2.image(ss.img, caption="Standardised model input · 384 × 384 px", width="stretch", output_format="JPEG")
                q = ss.q
                st.markdown('<div class="mrow" style="grid-template-columns:repeat(3,1fr)">' +
                            mini("Sharpness (percentile)", f"{q['sharp_pct']*100:.0f}", q["sharp_pct"]) +
                            mini("Contrast (percentile)", f"{q['contrast_pct']*100:.0f}", q["contrast_pct"]) +
                            mini("Retina in frame", f"{q['retina_fraction']*100:.0f}%", q["retina_fraction"]) + "</div>", unsafe_allow_html=True)
                st.write("")
                ql, qm, qc = quality_label(q)
                {"Good": st.success, "Acceptable": st.info, "Poor": st.warning}[ql](
                    f"**Image quality: {qm.split('. ', 1)[0]}**  \n{qm.split('. ', 1)[1] if '. ' in qm else ''}",
                    icon=":material/check_circle:" if ql != "Poor" else ":material/warning:")
            else:
                st.info("Upload a fundus photograph (or choose a demo image) and press **Check image**. Patient details are optional: open the panel to add them. The image is cropped, padded and "
                        "resized exactly as during model training.", icon=":material/info:")
        nav("Next: AI grading", can_next=ss.done >= 1 and ss.q is not None and ss.q["retina_fraction"] > 0.05)

    # ---------------- Phase 2
    elif ss.phase == 2:
        if ss.g is None:
            ph = st.empty()
            with ph.container():
                bar = st.progress(0.0, text="Five independent models are grading the image – model 1 of 5…")
                t0 = time.time()
                ss.g = grade(MODELS, ss.img, DEV, progress=lambda k: bar.progress(k / 5, text=f"Model {k} of 5 finished"))
                ss.d = decide(ss.g); ss.t_grade = time.time() - t0
            ph.empty(); ss.done = max(ss.done, 2)
        g = ss.g
        a, b = st.columns([1, 1.55])
        with a, card("grade"):
            grade_card(g); st.write("")
            st.image(ss.img, width="stretch")
        with b:
            with card("probs"):
                ctitle("Probability of each grade · calibrated five-model average")
                st.plotly_chart(prob_chart(g["probs"]), width="stretch", config={"displayModeBar": False})
            with card("votes"):
                ctitle("Vote of each fold model (5-fold ensemble)")
                st.plotly_chart(vote_chart(g["fold_probs"], g["fold_votes"]), width="stretch", config={"displayModeBar": False})
                st.markdown('<div class="small" style="margin:-4px 0 8px 0">Colour of each grade: ' + chips(range(5)) +
                            ' · Each bar shows how one fold model split its probability; the label on the right is that fold\'s vote.</div>',
                            unsafe_allow_html=True)
                st.markdown(f'<div class="note"><b>{int(round(g["fold_agreement"]*5))} of 5</b> fold models agree with the final grade'
                            f'{f" · graded in {ss.t_grade:.1f} s" if ss.t_grade else ""}. Grades: 0 no DR · 1 mild · 2 moderate · '
                            f'3 severe non-proliferative · 4 proliferative.</div>', unsafe_allow_html=True)
        nav("Next: reliability")

    # ---------------- Phase 3
    elif ss.phase == 3:
        ss.done = max(ss.done, 3)
        g, d = ss.g, ss.d
        t1, t2 = CFG["auto_report_uncertainty"], CFG["second_look_uncertainty"]
        lvl, lcol = unc_level(g["uncertainty"]); ne = norm_entropy(g)
        H = 800
        a, b, c = st.columns(3)
        with a, card("unc", H):
            ctitle("Uncertainty level")
            st.markdown(f'<div class="verdict" style="background:{lcol};text-align:center">{lvl} uncertainty</div>', unsafe_allow_html=True)
            st.plotly_chart(gauge(g["uncertainty"], "Uncertainty = 1 − top probability",
                                  [dict(range=[0, t1], color="#D7EFD9"), dict(range=[t1, t2], color="#FFF1C9"), dict(range=[t2, 1], color="#FDE3C3")],
                                  maxv=1.0, fmt=".3f", color=NAVY, height=200), width="stretch", config={"displayModeBar": False})
            st.markdown(f'<div class="small">Low ≤ {t1:.3f} · Moderate {t1:.3f}–{t2:.3f} · High &gt; {t2:.3f} '
                        '(limits fixed on development data).</div>', unsafe_allow_html=True)
            ctitle("Normalised entropy")
            st.plotly_chart(entropy_bar(ne), width="stretch", config={"displayModeBar": False})
            st.markdown('<div class="small">Entropy of the averaged prediction divided by its maximum (ln 5), so it lies between 0 and 1. '
                        'It shows how widely the probability is spread across the five grades.</div>', unsafe_allow_html=True)
        with b, card("conf", H):
            ctitle("Plausible grades · conformal prediction")
            st.markdown(f'<div style="font-size:.95rem;margin-bottom:6px">With <b>90% certainty</b>, the grade is {grade_set_text(d["set90"])}.</div>'
                        f'{chips(d["set90"])}', unsafe_allow_html=True)
            st.markdown(f'<div style="font-size:.95rem;margin:14px 0 6px 0">If we ask for more certainty (<b>95%</b>), the grade would be '
                        f'{grade_set_text(d["set95"])}.</div>{chips(d["set95"])}', unsafe_allow_html=True)
            st.markdown('<div class="small" style="margin-top:8px">On the 539-image test set these sets contained the true grade for 90.2% '
                        '(90% level) and 95.7% (95% level) of patients.</div>', unsafe_allow_html=True)
            st.write("")
            ctitle("How the uncertainty is measured")
            st.markdown('<table class="kv-t">'
                        '<tr><td>Deep ensemble</td><td>5 MaxViT-Tiny models, each trained on a different fold of the data</td></tr>'
                        '<tr><td>Monte-Carlo dropout</td><td>20 passes per model with dropout (p = 0.3) kept on at test time</td></tr>'
                        '<tr><td>Predictions averaged</td><td>5 × 20 = 100 per image</td></tr>'
                        f'<tr><td>Model agreement</td><td>{int(round(g["fold_agreement"]*5))} of 5 models vote for the final grade</td></tr></table>',
                        unsafe_allow_html=True)
        with c, card("verdict", H):
            ctitle("Reliability verdict")
            if d["auto_ok"]:
                st.markdown('<div class="verdict" style="background:#2E7D32">Confident – eligible for auto-report</div>', unsafe_allow_html=True)
                st.markdown('<div class="note">Uncertainty is in the low zone, so the grade can be reported without a second grader. '
                            'A clinician still signs off the final report.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="verdict" style="background:#EF6C00">Uncertain – grader review recommended</div>', unsafe_allow_html=True)
                st.markdown('<div class="note">Uncertainty is not in the low zone, so a human grader should confirm this grade '
                            'before it is reported.</div>', unsafe_allow_html=True)
            st.write("")
            st.markdown('<table class="kv-t">'
                        f'<tr><td>Uncertainty</td><td>{g["uncertainty"]:.3f} · {lvl}</td></tr>'
                        f'<tr><td>Normalised entropy</td><td>{ne:.3f}</td></tr>'
                        f'<tr><td>Confidence</td><td>{g["confidence"]*100:.1f}%</td></tr>'
                        f'<tr><td>90% plausible set</td><td>{len(d["set90"])} grade{"s" if len(d["set90"]) > 1 else ""}</td></tr></table>',
                        unsafe_allow_html=True)
            st.write("")
            st.markdown('<div class="small">On the test set this uncertainty score separated wrong grades from correct ones with an AUROC of 0.863.</div>',
                        unsafe_allow_html=True)
        nav("Next: explainability")

    # ---------------- Phase 4
    elif ss.phase == 4:
        if ss.cams is None:
            n = 5
            ph = st.empty()
            with ph.container():
                bar = st.progress(0.0, text=f"Computing Grad-CAM and LayerCAM from {n} model{'s' if n > 1 else ''}…"); t0 = time.time()
                ss.cams = explain(MODELS, ss.img, ss.g["pred"], DEV, n_models=n, progress=lambda k: bar.progress(k / n, text=f"Model {k} of {n} finished"))
                ss.boxes = roi_boxes(ss.cams["gradcam"], ss.img); ss.t_cam = time.time() - t0
            ph.empty(); ss.done = max(ss.done, 4)
        a, b = st.columns([3, 1.05])
        with b, card("camctl"):
            ctitle("Display")
            method = st.radio("Explanation method", ["Grad-CAM (validated)", "LayerCAM (finer detail)"])
            alpha = st.slider("Heat-map colour strength", 0.1, 0.9, 0.45, 0.05,
                              help="Move left to see more of the eye photo, move right to see the heat-map colours more strongly.")
            st.markdown('<div class="small" style="margin-top:-6px">Left = more of the eye photo · Right = stronger heat-map colours</div>',
                        unsafe_allow_html=True)
            show_box = st.checkbox("Show lesion ROI boxes", True)
            if ss.boxes:
                st.markdown('<table class="roi"><tr><th>ROI</th><th>Share of retina</th><th>Saliency</th></tr>' +
                            "".join(f"<tr><td><b>{i+1}</b></td><td>{b_['area']*100:.1f}%</td><td>{b_['saliency']:.2f}</td></tr>"
                                    for i, b_ in enumerate(ss.boxes)) + "</table>", unsafe_allow_html=True)
                st.markdown('<div class="small" style="margin-top:8px;line-height:1.5"><b>Share of retina</b> – the area of the retina '
                            'occupied by the ROI region.<br><b>Saliency</b> – how important the region is for the prediction, '
                            'according to the heat map (0 to 1):<ul style="margin:2px 0 0 0;padding-left:16px">'
                            '<li>0 – very low or no saliency</li><li>near 0.5 – moderate saliency</li><li>near 1 – very high saliency</li></ul></div>',
                            unsafe_allow_html=True)
        cam = ss.cams["gradcam" if method.startswith("Grad") else "layercam"]
        with a, card("cams"):
            ctitle(f"What the AI looked at · {GRADES[ss.g['pred']]}" + (f" · computed in {ss.t_cam:.1f} s" if ss.t_cam else ""))
            i1, i2, i3 = st.columns(3)
            i1.image(ss.img, caption="Fundus image", width="stretch")
            i2.image(overlay(ss.img, cam, alpha, ss.boxes if show_box else None), caption=f"{method.split(' (')[0]} heat map", width="stretch")
            i3.image(draw_boxes(ss.img, ss.boxes), caption="Regions of interest (top 20% of saliency)", width="stretch")
            st.markdown('<div class="note">Checked on IDRiD images with expert lesion masks: the heat-map peak fell on a marked lesion in '
                        '<b>70%</b> of images (30% expected by chance), and every image had a lesion inside an ROI box.</div>', unsafe_allow_html=True)
        nav("Next: referral & priority")

    # ---------------- Phase 5
    elif ss.phase == 5:
        ss.done = max(ss.done, 5)
        g, d = ss.g, ss.d
        st.markdown(f'<div class="banner" style="background:{LCOL[d["level"]]}"><div class="bn1">{d["action"]}</div>'
                    f'<div class="bn2">Priority {d["priority"]:.0f} / 100</div></div>', unsafe_allow_html=True)
        H = 380
        a, b, c = st.columns([1, 1, 1.15])
        with a, card("pref", H):
            ctitle("Referable DR (grade ≥ 2)")
            st.plotly_chart(gauge(g["p_referable"] * 100, "Probability of referable DR",
                                  [dict(range=[0, d["tau"] * 100], color="#D7EFD9"), dict(range=[d["tau"] * 100, 100], color="#F9D3D3")],
                                  maxv=100, suffix="%", fmt=".1f", color=NAVY, height=240), width="stretch", config={"displayModeBar": False})
            st.markdown(f'<div class="small">Referral threshold <b>{d["tau"]*100:.1f}%</b>, fixed before testing to reach 95% sensitivity '
                        f'(test set: 96.7% sensitivity, 94.4% specificity).</div>', unsafe_allow_html=True)
        with b, card("prio", H):
            ctitle("Priority in the queue")
            st.plotly_chart(gauge(d["priority"], "Priority score (0–100)",
                                  [dict(range=[0, 50], color="#E8F5E9"), dict(range=[50, 80], color="#FFF1DC"), dict(range=[80, 100], color="#FDE0E0")],
                                  maxv=100, fmt=".0f", color=LCOL[d["level"]], height=240), width="stretch", config={"displayModeBar": False})
            st.markdown('<div class="small">0.7 × severity percentile + 0.3 × uncertainty percentile, with weights tuned on development data. '
                        'Reviewing the top 30% reached 97% of urgent cases.</div>', unsafe_allow_html=True)
        with c, card("why", H):
            ctitle("Why this decision")
            st.markdown('<table class="kv-t">'
                        f'<tr><td>AI grade</td><td><span class="chip" style="background:{GCOL[g["pred"]]}">{GRADES[g["pred"]]}</span></td></tr>'
                        f'<tr><td>Confidence</td><td>{g["confidence"]*100:.0f}%</td></tr>'
                        f'<tr><td>P(referable)</td><td>{g["p_referable"]*100:.1f}% {"≥" if d["refer"] else "<"} {d["tau"]*100:.1f}%</td></tr>'
                        f'<tr><td>Uncertainty</td><td>{g["uncertainty"]:.3f} · {unc_level(g["uncertainty"])[0]}</td></tr>'
                        f'<tr><td>Second look</td><td>{"Yes – uncertain, not referred" if d["second_look"] else "Not needed"}</td></tr></table>',
                        unsafe_allow_html=True)
            st.write("")
            st.markdown(f'<div class="note"><b>Suggested follow-up:</b> {d["follow_up"]}</div>', unsafe_allow_html=True)
        nav("Next: final report")

    # ---------------- Phase 6
    elif ss.phase == 6:
        ss.done = 6
        g, d, p = ss.g, ss.d, ss.patient
        if not ss.get("logged"):                       # audit trail: one line per completed screening (no images stored)
            log = ROOT / "logs" / "screening_log.csv"; log.parent.mkdir(exist_ok=True)
            row = pd.DataFrame([dict(time=datetime.datetime.now().isoformat(timespec="seconds"), patient_id=p.get("id"), eye=p.get("eye"),
                                     grade=g["pred"], p_referable=round(g["p_referable"], 4), uncertainty=round(g["uncertainty"], 4),
                                     decision=d["action"], priority=round(d["priority"], 1), model="MaxViT-T 5-fold v1")])
            row.to_csv(log, mode="a", header=not log.exists(), index=False); ss.logged = True
        st.markdown(f'<div class="banner" style="background:{LCOL[d["level"]]}"><div class="bn1">{d["action"]}</div>'
                    f'<div class="bn2">Priority {d["priority"]:.0f} / 100 · {datetime.datetime.now():%d %b %Y, %H:%M}</div></div>', unsafe_allow_html=True)
        a, b = st.columns([1.35, 1])
        with a, card("rep_img"):
            ctitle("Images")
            i1, i2 = st.columns(2)
            i1.image(ss.img, caption="Fundus image (standardised)", width="stretch")
            if ss.cams is not None:
                i2.image(overlay(ss.img, ss.cams["gradcam"], 0.45, ss.boxes), caption=f"Grad-CAM with {len(ss.boxes or [])} ROI box(es)", width="stretch")
            ctitle("Grade probabilities")
            st.plotly_chart(prob_chart(g["probs"], height=210), width="stretch", config={"displayModeBar": False})
        with b, card("rep_sum"):
            ctitle("Screening summary")
            st.markdown('<table class="kv-t">'
                        f'<tr><td>Patient</td><td>{p.get("id")} · {p.get("name") or "—"}</td></tr>'
                        f'<tr><td>Age · sex · eye</td><td>{(str(p["age"]) + " y") if p.get("age") else "—"} · {p.get("sex") or "—"} · {p.get("eye") or "—"}</td></tr>'
                        f'<tr><td>Years with diabetes</td><td>{p.get("duration") if p.get("duration") is not None else "—"}</td></tr>'
                        f'<tr><td>Image quality</td><td>{quality_label(ss.q)[1].split(" (")[0].split(". ")[0]}</td></tr>'
                        f'<tr><td>AI grade</td><td><span class="chip" style="background:{GCOL[g["pred"]]}">{GRADES[g["pred"]]}</span></td></tr>'
                        f'<tr><td>Confidence · agreement</td><td>{g["confidence"]*100:.0f}% · {int(round(g["fold_agreement"]*5))}/5 models</td></tr>'
                        f'<tr><td>90% plausible grades</td><td>{chips(d["set90"])}</td></tr>'
                        f'<tr><td>Uncertainty</td><td>{g["uncertainty"]:.3f} · {unc_level(g["uncertainty"])[0]} · {"auto-report eligible" if d["auto_ok"] else "grader review"}</td></tr>'
                        f'<tr><td>Normalised entropy</td><td>{norm_entropy(g):.3f}</td></tr>'
                        f'<tr><td>P(referable)</td><td>{g["p_referable"]*100:.1f}% (threshold {d["tau"]*100:.1f}%)</td></tr>'
                        f'<tr><td>Priority score</td><td>{d["priority"]:.0f} / 100</td></tr>'
                        f'<tr><td>Follow-up</td><td>{d["follow_up"]}</td></tr></table>', unsafe_allow_html=True)
        cam_img = overlay(ss.img, ss.cams["gradcam"], 0.45, ss.boxes) if ss.cams is not None else None
        pdf = build_pdf(p, g, d, ss.img, cam_img, quality=quality_label(ss.q)[1].split(" (")[0].split(". ")[0])
        b1, b2, b3, b4 = st.columns(4)
        b1.download_button("Download PDF report", pdf, file_name=f"DR_report_{p.get('id')}.pdf", mime="application/pdf", type="primary",
                           icon=":material/download:", width="stretch")
        if b2.button("Add to today's queue", icon=":material/playlist_add:", width="stretch"):
            ss.queue.append(queue_row(p.get("id"), p.get("name"), g, d)); st.toast("Added to the screening queue")
        if b3.button("Back", icon=":material/arrow_back:", width="stretch"): ss.phase = 5; st.rerun()
        if b4.button("Next patient", icon=":material/person_add:", width="stretch"): reset_case(); st.rerun()

# =================================================================== QUEUE
elif page == "queue":
    appbar("Screening queue", "Who should the specialist see first when time is limited?", ["Ranked by priority score", "97% of urgent cases in top 30%"])
    need_models()
    with card("qcap"):
        ctitle("Step 1 · Specialist review capacity today")
        a, b = st.columns([1.3, 2], vertical_alignment="center")
        cap = a.slider("Specialist review capacity today (% of patients)", 10, 100, 30, 5)
        nq = len({r["ID"] for r in ss.queue}) if ss.queue else 0
        nup = len(ss.get("ups_now") or [])
        tot = nq if nq else nup
        if tot:
            n_cap = max(1, int(round(cap / 100 * tot)))
            b.markdown(f'<div class="note"><b>{cap}% of {tot} patient{"s" if tot != 1 else ""} = {n_cap} patient{"s" if n_cap != 1 else ""}</b> '
                       'can be seen by the specialist today. They are taken from the top of the ranked list; the rest stay in the queue.</div>',
                       unsafe_allow_html=True)
        else:
            b.markdown(f'<div class="note"><b>{cap}%</b> means: if 100 patients are screened today, the specialist can see '
                       f'<b>{cap}</b> of them (with 20 patients: <b>{max(1, round(cap / 100 * 20))}</b>). The highest-priority patients are seen first.</div>',
                       unsafe_allow_html=True)
    with card("qup"):
        ctitle("Step 2 · Add images and grade them")
        samples = sorted(x for x in (ROOT / "samples").glob("*") if x.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        ups = a.file_uploader("Upload fundus photographs (select several)", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
        demo = a.multiselect("…or choose demo images", [x.name for x in samples], placeholder="Pick one or more demo images") if samples else []
        items = [(Path(f.name).stem, f) for f in (ups or [])] + [(Path(n).stem, ROOT / "samples" / n) for n in demo]
        ss.ups_now = items
        run = b.button(f"Grade {len(items)} image(s)", icon=":material/play_arrow:", type="primary", width="stretch", disabled=not items)
        if items and run:
            bar = st.progress(0.0)
            for i, (name, src) in enumerate(items):
                img = preprocess(np.array(Image.open(src).convert("RGB"))); g = grade(MODELS, img, DEV); d = decide(g)
                ss.queue.append(queue_row(name, "", g, d))
                bar.progress((i + 1) / len(items), text=f"{i+1} of {len(items)} graded")
            bar.empty(); st.rerun()
    if ss.queue:
        q = pd.DataFrame(ss.queue).drop_duplicates("ID", keep="last").sort_values("Priority", ascending=False).reset_index(drop=True)
        with card("qlist"):
            ctitle("Step 3 · Today's worklist (highest priority first)")
            n = max(1, int(round(cap / 100 * len(q))))
            st.markdown('<div class="mrow" style="grid-template-columns:repeat(5,1fr)">' + mini("Patients", len(q)) +
                        mini("Referable (grade ≥ 2)", int((q.Grade >= 2).sum())) + mini("Urgent", int((q.level == "urgent").sum())) +
                        mini("Uncertain (human review)", int((q.level == "review").sum())) +
                        mini(f"Seen today ({cap}%)", f"{n} of {len(q)}") + "</div>", unsafe_allow_html=True)
            q.insert(0, "Rank", range(1, len(q) + 1))
            q.insert(1, "Specialist review", ["Yes – review now" if i < n else "Queue" for i in range(len(q))])
            show = q.drop(columns=["level", "P(referable) %"] + (["Name"] if not q["Name"].astype(str).str.strip().any() else []))
            bg = {"urgent": "#FDECEC", "refer": "#FFF3E3", "review": "#FFF9E0", "routine": "#FFFFFF"}
            sty = (show.style.apply(lambda r: [f"background-color: {bg[q.loc[r.name, 'level']]}"] * len(r), axis=1)
                   .format({"Confidence %": "{:.1f}", "Priority": "{:.1f}"}))
            st.dataframe(sty, hide_index=True, width="stretch", height=min(38 * (len(show) + 1) + 4, 460))
            st.markdown('<div class="small">Action: <b>URGENT REFERRAL</b> (severe or proliferative) · <b>REFER — review soon</b> (referable) · '
                        '<b>HUMAN REVIEW — uncertain</b> (AI not confident) · <b>ROUTINE FOLLOW-UP</b> (no referable DR).</div>', unsafe_allow_html=True)
            c1, c2, _ = st.columns([1, 1, 2.2])
            c1.download_button("Download worklist (CSV)", show.to_csv(index=False).encode(), "worklist.csv", "text/csv",
                               icon=":material/download:", width="stretch")
            if c2.button("Clear queue", icon=":material/delete:", width="stretch"): ss.queue = []; st.rerun()
    else:
        st.info("The worklist is empty. Upload a batch of images above, or add a finished screening from its final report.", icon=":material/info:")

# =================================================================== EVIDENCE
elif page == "evidence":
    appbar("Model evidence", "Locked 539-image APTOS test set (never used for training or tuning) and the external IDRiD dataset",
           ["MaxViT-Tiny · 5-fold ensemble"])
    k = [("0.926", "Test QWK (95% CI 0.906–0.945)"), ("87.0%", "Test accuracy"), ("0.965", "Macro one-vs-rest AUC"),
         ("96.7%", "Referral sensitivity"), ("94.4%", "Referral specificity"), ("0.863", "Error-detection AUROC")]
    st.markdown('<div class="kgrid" style="grid-template-columns:repeat(6,1fr)">' +
                "".join(f'<div class="kcard"><div class="kv">{v}</div><div class="kl">{l}</div></div>' for v, l in k) + "</div>", unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["20-model benchmark", "Test results", "Explanations", "Prioritisation"])
    with t1:
        a, b = st.columns([1.25, 1])
        with a, card("bench"):
            ctitle("Cross-validated QWK of all 20 backbones · same recipe, same split")
            bm = pd.read_csv(ROOT / "assets" / "benchmark.csv").sort_values("cv_qwk")
            fig = go.Figure(go.Bar(x=bm.cv_qwk, y=bm.model, orientation="h", marker_line_width=0,
                                   marker_color=[TEAL if m == "MaxViT-T" else "#A7B8CC" for m in bm.model],
                                   text=[f"{v:.3f}" for v in bm.cv_qwk], textposition="outside", cliponaxis=False,
                                   hovertext=[f"{p:.1f} M params · test QWK {t:.3f} · acc {a_*100:.1f}%" for p, t, a_ in zip(bm.params_M, bm.test_qwk, bm.test_acc)]))
            fig.update_layout(height=600, font=PLOT_FONT, bargap=.28, margin=dict(l=6, r=40, t=4, b=40), plot_bgcolor="white", paper_bgcolor="white",
                              xaxis=dict(range=[0.895, 0.93], title="Cross-validated QWK", gridcolor="#EEF2F6", zeroline=False))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with b, card("size"):
            ctitle("Accuracy versus model size")
            st.image(str(ROOT / "assets" / "fig2_size.png"), width="stretch")
            st.markdown('<div class="note">MaxViT-Tiny ranked first (Friedman test p &lt; 0.001). Bigger models did not score higher '
                        '(Spearman ρ = 0.25, p = 0.29): a 30 M-parameter hybrid matched an 87 M-parameter Swin-B.</div>', unsafe_allow_html=True)
    with t2:
        with card("cm"):
            ctitle("Confusion matrix and ROC curves · 539 test images")
            st.image(str(ROOT / "assets" / "fig4_cm.png"), width="stretch")
        a, b = st.columns([1.4, 1])
        with a, card("unc_fig"):
            ctitle("Uncertainty and calibration")
            st.image(str(ROOT / "assets" / "fig5_uncertainty.png"), width="stretch")
        with b, card("unc_txt"):
            ctitle("What this shows")
            st.markdown('<table class="kv-t"><tr><td>Error detection</td><td>AUROC 0.863</td></tr>'
                        '<tr><td>Accuracy at 70% coverage</td><td>96.0%</td></tr><tr><td>Ensemble ECE</td><td>0.040</td></tr>'
                        '<tr><td>Conformal coverage (90% / 95%)</td><td>90.2% / 95.7%</td></tr></table>', unsafe_allow_html=True)
            st.write("")
            st.markdown('<div class="note">The left plot shows that removing the most uncertain cases lowers the error rate steadily; '
                        'the right plot shows that the stated confidence matches the observed accuracy.</div>', unsafe_allow_html=True)
    with t3:
        with card("cam_fig"):
            ctitle("Grad-CAM, LayerCAM and ROI boxes on test images · five-fold consensus")
            st.image(str(ROOT / "assets" / "fig6_cam.png"), width="stretch")
        a, b = st.columns([1.4, 1])
        with a, card("idrid_fig"):
            ctitle("External IDRiD images with expert lesion masks")
            st.image(str(ROOT / "assets" / "fig8_idrid.png"), width="stretch")
        with b, card("idrid_txt"):
            ctitle("Explanation checks")
            st.markdown('<table class="kv-t"><tr><td>Pointing game (IDRiD)</td><td>70.4% (chance 29.7%)</td></tr>'
                        '<tr><td>Insertion − deletion AUC</td><td>0.273</td></tr><tr><td>Randomisation test</td><td>passed</td></tr>'
                        '<tr><td>IDRiD QWK · referral sens.</td><td>0.587 · 78.1%</td></tr></table>', unsafe_allow_html=True)
            st.write("")
            st.markdown('<div class="note">On a new camera the grade agreement drops, but the uncertainty rises at the same time, so the '
                        'system signals that it needs local recalibration.</div>', unsafe_allow_html=True)
    with t4:
        a, b = st.columns([1.4, 1])
        with a, card("prio_fig"):
            ctitle("Urgent cases reached versus review capacity")
            st.image(str(ROOT / "assets" / "fig7_priority.png"), width="stretch")
        with b, card("prio_txt"):
            ctitle("How the queue is ordered")
            st.markdown('<table class="kv-t"><tr><td>Priority score</td><td>0.7 × severity + 0.3 × uncertainty</td></tr>'
                        '<tr><td>Weights chosen on</td><td>out-of-fold data only</td></tr>'
                        '<tr><td>Urgent reached at 30% capacity</td><td>97.1%</td></tr></table>', unsafe_allow_html=True)
            st.write("")
            st.markdown('<div class="note">When a specialist can review only part of the day\'s patients, ranking by this score puts almost all '
                        'severe and proliferative cases at the top of the list.</div>', unsafe_allow_html=True)

# =================================================================== ABOUT
else:
    appbar("About & safety", "What the system does, how it was validated and where its limits are")
    blocks = [("What the system does", ["Grades diabetic retinopathy (0–4) with a five-fold ensemble of MaxViT-Tiny models.",
                                        "Reports how reliable each grade is (Monte-Carlo dropout + ensemble) with a conformal set of plausible grades.",
                                        "Explains each decision with Grad-CAM heat maps and lesion ROI boxes.",
                                        "Applies a referral threshold fixed before testing and a capacity-aware priority score."]),
              ("How it was validated", ["APTOS 2019: SHA-256 duplicate audit, 62 conflicting images removed.",
                                        "539-image locked test set and five duplicate-grouped folds.",
                                        "20 backbones compared under one recipe with Friedman, Nemenyi and bootstrap tests.",
                                        "External test on IDRiD without adaptation, including expert lesion masks."]),
              ("Safety and limits", ["Research prototype – <b>not</b> a certified medical device; a qualified professional decides.",
                                     "Performance drops on new cameras (IDRiD QWK 0.587); local validation and recalibration are required.",
                                     "Uncertain cases are routed to a human grader.",
                                     "Online demo: please use public test images only, not real patient photographs."])]
    cols = st.columns(3)
    for c, (t, items) in zip(cols, blocks):
        with c, card(f"ab_{t[:4]}", 360):
            ctitle(t)
            st.markdown('<ul style="margin:0;padding-left:18px;font-size:.92rem;line-height:1.55;color:#33475B">' +
                        "".join(f"<li>{x}</li>" for x in items) + "</ul>", unsafe_allow_html=True)
    with card("team"):
        a, b, c = st.columns([0.5, 2.2, 2.2], vertical_alignment="center")
        a.markdown(f'<img src="data:image/png;base64,{LOGO}" style="width:86px">', unsafe_allow_html=True)
        b.markdown(f'<div class="ct">Project team</div><div style="font-size:.95rem;line-height:1.6;color:{INK}">'
                   '<b>Team Leader: Ashutosh Sharma</b> (23010503014)<br>Priya (23010503041)<br>Abhishek Kumar (23010503003)<br>Pulkita Sharma (23010503044)<br>'
                   '<span class="small">B.Tech CSE (AI &amp; DS) · Major Project · Session 2026–27</span></div>', unsafe_allow_html=True)
        c.markdown(f'<div class="ct">Guided by</div><div style="font-size:.95rem;line-height:1.6;color:{INK}"><b>Dr. Ravi Kumar</b><br>'
                   'Assistant Professor, CSE (AI &amp; DS)<br><span class="small">Government Hydro Engineering College Bandla, Bilaspur (H.P.)</span></div>',
                   unsafe_allow_html=True)
