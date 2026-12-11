"""PDF prediction report (ReportLab)."""
from __future__ import annotations

import io
from datetime import datetime, timezone

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#0B1F3A")
CYAN = colors.HexColor("#06B6D4")


def _rl_image(rgb: np.ndarray, size_mm: float) -> Image:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return Image(io.BytesIO(buf.tobytes()), width=size_mm * mm, height=size_mm * mm)


def build_pdf(analysis) -> bytes:
    p = analysis.payload
    pred, model = p["prediction"], p["model"]
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], textColor=NAVY)
    small = ParagraphStyle("small", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#475569"))
    warn = ParagraphStyle("warn", parent=styles["Normal"], textColor=colors.HexColor("#B91C1C"), fontSize=10)

    story = [
        Paragraph("ROP Vision AI &mdash; Analysis Report", h1),
        Paragraph(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} &middot; request {p['request_id']}", small),
        Spacer(1, 8),
    ]
    if "warning" in p:
        story += [Paragraph(f"<b>{p['warning']}</b>", warn), Spacer(1, 8)]

    rows = [
        ["Model output (binary)", pred["label"]],
        ["P(ROP)", f"{pred['probability_rop']:.4f}"],
        ["Probability of predicted class", f"{pred['predicted_class_probability'] * 100:.2f}%"],
        ["Decision threshold", f"{pred['threshold']}"],
        ["Model status", model["status"]],
        ["Architecture", model["architecture"]],
        ["Grad-CAM layer", model["gradcam_layer"]],
        ["Image SHA-256", p["image_sha256"][:32] + "..."],
    ]
    cell = ParagraphStyle("cell", parent=styles["Normal"], fontSize=9, leading=11)
    rows = [[k, Paragraph(str(v), cell)] for k, v in rows]
    t = Table(rows, colWidths=[55 * mm, 115 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E0F7FB")),
        ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [t, Spacer(1, 10)]

    imgs = Table([[
        _rl_image(analysis.display, 55),
        _rl_image(analysis.heatmap_rgb, 55),
        _rl_image(analysis.overlay, 55),
    ], ["Input (resized)", "Grad-CAM heatmap", "Overlay"]])
    imgs.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("FONTSIZE", (0, 1), (-1, 1), 8)]))
    story += [imgs, Spacer(1, 10)]

    story += [
        Paragraph("<b>How to read the heatmap</b>", styles["Heading4"]),
        Paragraph(
            "Grad-CAM weights the last convolutional feature maps by the gradient of the predicted class score. "
            "Warm colours mark regions that most increased that score. A heatmap shows where the network looked, "
            "not why, and is not a lesion segmentation.", styles["Normal"]),
        Spacer(1, 8),
        Paragraph(f"<b>Disclaimer.</b> {p['disclaimer']} This tool performs binary classification only and does "
                  "not grade ROP stage, zone or plus disease.", small),
        Paragraph("Based on the project 'Explainable Deep Learning Framework for Early Risk Prediction of Retinopathy "
                  "of Prematurity Using EfficientNet-B3 and Grad-CAM' (Pravallika, Vignesh, Suresh G., Nanda Vardhan Reddy; Alliance University, 2026). See NOTICE.md.", small),
    ]
    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, topMargin=15 * mm, bottomMargin=15 * mm,
                      title="ROP Vision AI report").build(story)
    return out.getvalue()
