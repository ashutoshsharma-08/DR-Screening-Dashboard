"""One-page screening report (PDF) for the patient record."""
from __future__ import annotations
import io, datetime
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from .engine import GRADES, CFG

NAVY = colors.HexColor("#13315C"); TEAL = colors.HexColor("#0B7A75")
LEVEL_COL = {"urgent": "#C62828", "refer": "#E65100", "review": "#F9A825", "routine": "#2E7D32"}


def _img(arr, w_mm):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, format="PNG"); buf.seek(0)
    return RLImage(buf, width=w_mm * mm, height=w_mm * mm)


def build_pdf(patient: dict, g: dict, d: dict, img384: np.ndarray, cam_img: np.ndarray | None,
              quality: str | None = None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm)
    ss = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=ss["Title"], textColor=NAVY, fontSize=17, spaceAfter=2)
    sub = ParagraphStyle("s", parent=ss["Normal"], textColor=colors.grey, fontSize=8.5, alignment=1)
    body = ParagraphStyle("b", parent=ss["Normal"], fontSize=9.5, leading=13)
    small = ParagraphStyle("sm", parent=ss["Normal"], fontSize=7.5, leading=10, textColor=colors.grey)
    sec = ParagraphStyle("sec", parent=ss["Heading3"], textColor=TEAL, fontSize=11, spaceBefore=6, spaceAfter=3)
    E = [Paragraph("Diabetic Retinopathy Screening Report", h),
         Paragraph("Explainable AI for Diabetic Retinopathy Grading with Uncertainty-Aware Referral and Resource-Constrained Prioritization<br/>B.Tech Major Project · Government Hydro Engineering College Bandla", sub), Spacer(1, 6)]
    now = datetime.datetime.now().strftime("%d %b %Y, %H:%M")
    pt = [["Patient ID", patient.get("id") or "—", "Date", now],
          ["Name", patient.get("name") or "—", "Eye", patient.get("eye") or "—"],
          ["Age / Sex", f"{patient.get('age') or '—'} / {patient.get('sex') or '—'}", "Diabetes (years)", str(patient.get("duration") or "—")]]
    t = Table(pt, colWidths=[30 * mm, 55 * mm, 32 * mm, 55 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), colors.grey), ("TEXTCOLOR", (2, 0), (2, -1), colors.grey),
                           ("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey), ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.whitesmoke),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6F9FC"))]))
    E += [t, Spacer(1, 8)]
    col = colors.HexColor(LEVEL_COL[d["level"]])
    banner = Table([[Paragraph(f"<font color='white' size=13><b>{d['action']}</b></font>", body)],
                    [Paragraph(f"<font color='white'>AI grade: <b>{GRADES[g['pred']]}</b> &nbsp;·&nbsp; confidence {g['confidence']*100:.0f}% "
                               f"&nbsp;·&nbsp; priority score {d['priority']:.0f}/100</font>", body)]], colWidths=[178 * mm])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), col), ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 5)]))
    E += [banner, Spacer(1, 8)]
    imgs = [[_img(img384, 56), _img(cam_img, 56) if cam_img is not None else Paragraph("Explanation not generated", small)],
            [Paragraph("Fundus image (standardised)", small), Paragraph("Grad-CAM consensus with lesion ROI boxes", small)]]
    ti = Table(imgs, colWidths=[89 * mm, 89 * mm]); ti.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    E += [ti, Paragraph("Findings", sec)]
    u = g["uncertainty"]; t1, t2 = CFG["auto_report_uncertainty"], CFG["second_look_uncertainty"]
    ulvl = "Low" if u <= t1 else ("Moderate" if u < t2 else "High")
    ne = float(g["total_entropy"] / np.log(5))
    def gs(k): return ", ".join(GRADES[i] for i in k)
    rows = [["Measure", "Result", "What it means"],
            ["AI grade", f"<b>{GRADES[g['pred']]}</b> (grade {g['pred']})", "Grade 0 = No DR … 4 = Proliferative DR"],
            ["Grade probabilities", " · ".join(f"{s}:&nbsp;{p*100:.0f}%" for s, p in zip(["0", "1", "2", "3", "4"], g["probs"])),
             "Calibrated average of the five models"],
            ["Confidence", f"{g['confidence']*100:.1f}%", "Probability of the chosen grade"],
            ["Referable DR, P(grade ≥ 2)", f"{g['p_referable']*100:.1f}%",
             f"Refer if ≥ {d['tau']*100:.1f}% (threshold set for 95% sensitivity) – <b>{'Refer' if d['refer'] else 'Not referred'}</b>"],
            ["Uncertainty level", f"<b>{ulvl}</b> ({u:.3f})", "Auto-report eligible" if d["auto_ok"] else "Grader review recommended"],
            ["Normalised predictive entropy", f"{ne:.3f}", "0 = all probability on one grade, 1 = spread evenly over all five"],
            ["Plausible grades (90%)", gs(d["set90"]), "With 90% certainty the grade is in this set"],
            ["Plausible grades (95%)", gs(d["set95"]), "Grades included when 95% certainty is asked for"],
            ["Model agreement", f"{int(round(g['fold_agreement']*5))} of 5 models", "Independent fold models that vote for this grade"]]
    if quality: rows.append(["Image quality", quality, "Sharpness and contrast compared with development images"])
    rows.append(["Suggested follow-up", d["follow_up"], f"Priority score {d['priority']:.0f}/100 in the screening queue"])
    hdr = ParagraphStyle("hdr", parent=body, textColor=colors.white, fontName="Helvetica-Bold", fontSize=10)
    lab = ParagraphStyle("lab", parent=body, fontName="Helvetica-Bold", textColor=NAVY, fontSize=9)
    cel = ParagraphStyle("cel", parent=body, fontSize=9, leading=12)
    mean = ParagraphStyle("mean", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#44546A"))
    data = [[Paragraph(c, hdr) for c in rows[0]]] + [[Paragraph(r[0], lab), Paragraph(str(r[1]), cel), Paragraph(str(r[2]), mean)] for r in rows[1:]]
    tr = Table(data, colWidths=[46 * mm, 62 * mm, 70 * mm], repeatRows=1)
    tr.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY),
                            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#B8C4D2")),
                            ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D5DDE6")),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                            ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6FA")])]))
    E += [tr, Spacer(1, 10),
          Paragraph("This report was produced by a research prototype (MaxViT-Tiny five-fold ensemble, test QWK 0.926 on APTOS 2019). "
                    "It supports, and does not replace, the judgement of a qualified eye-care professional. Decision thresholds were fixed "
                    "on development data; performance on new cameras or populations must be verified locally before clinical use.", small)]
    doc.build(E); return buf.getvalue()
