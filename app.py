import math
import io
import os
import json
import base64
import importlib
import numpy as np
from math import sqrt, radians, degrees, acos, cos, sin, tan, atan2
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    Image as RLImage, KeepTogether, Flowable,
)
from reportlab.lib.utils import ImageReader
import trajectory
importlib.reload(trajectory)
from trajectory import (
    calculate_all_wells,
    add_depth_dependent_uncertainty,
    error_ellipse_at_station,
    error_ellipse_rings,
    select_ellipsoid_indices,
    preliminary_anti_collision,
    error_envelope_tube,
    interpolated_uncertainty_path,
    error_envelope_tube_from_path,
    minimum_curvature,
    load_design_well,
    phase2_summary_from_frame,
    plan_nudged_design,
)
import multiwell
importlib.reload(multiwell)



# ----------------------------------------------------------------------
# PDF REPORT GENERATOR
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_LOGO = os.path.join(BASE_DIR, "rigsis_logo.png")
FAVICON_PATH = os.path.join(BASE_DIR, "anti_collision_icon.png")


def _fmt(v, decimals=2):
    try:
        x = float(v)
        if not np.isfinite(x):
            return "∞"
        return f"{x:,.{decimals}f}"
    except Exception:
        return str(v)


def _cell_plain(value):
    if value is None:
        return ""
    if hasattr(value, "getPlainText"):
        return value.getPlainText()
    return str(value)


def _status_colors(text):
    if "ENVELOPE OVERLAP" in text:
        return colors.HexColor("#F4CCCC"), colors.HexColor("#C00000")
    if "CRITICAL" in text:
        return colors.HexColor("#FCE5CD"), colors.HexColor("#E69138")
    if "CLOSE" in text:
        return colors.HexColor("#FFF2CC"), colors.HexColor("#BF9000")
    if "PRELIMINARY PASS" in text:
        return colors.HexColor("#D9EAD3"), colors.HexColor("#38761D")
    return None, None


def _wrap_pdf_cell(value, style):
    """Paragraph so every table cell wraps inside its column."""
    if hasattr(value, "getPlainText") and not isinstance(value, str):
        return value
    text = "" if value is None else str(value)
    text = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )
    return Paragraph(text, style)


def _pdf_table(data, widths=None, header=True, font_size=7.5, status_col=None, tight=False):
    """Table whose every cell wraps. Row height follows the wrapped text."""
    page_width = 178 * mm
    if widths:
        total = sum(widths)
        if total > page_width:
            scale = page_width / float(total)
            widths = [w * scale for w in widths]
    leading = font_size + 1.2
    header_style = ParagraphStyle(
        "PdfTableHeader",
        fontName="Helvetica-Bold",
        fontSize=font_size,
        leading=leading,
        textColor=colors.white,
        alignment=TA_CENTER,
    )
    body_style = ParagraphStyle(
        "PdfTableBody",
        fontName="Helvetica",
        fontSize=font_size,
        leading=leading,
        textColor=colors.HexColor("#1A1A1A"),
        alignment=TA_LEFT,
    )
    wrapped = []
    # Attachment tables use a little more padding so text does not sit on the rules.
    pad_x = 2
    pad_y = 2.5 if tight else 2
    style_commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8B8B8")),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_x),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_x),
        ("TOPPADDING", (0, 0), (-1, -1), pad_y),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_y),
    ]
    if header:
        style_commands.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B2B2B")))
        style_commands.append(("VALIGN", (0, 0), (-1, 0), "MIDDLE"))
        style_commands.append(("ALIGN", (0, 0), (-1, 0), "CENTER"))
    for r, row in enumerate(data):
        new_row = []
        for c, cell in enumerate(row):
            plain = _cell_plain(cell)
            if header and r == 0:
                new_row.append(_wrap_pdf_cell(plain, header_style))
                continue
            if status_col is not None and c == status_col:
                fill, ink = _status_colors(plain)
                if fill is not None:
                    style_commands.append(("BACKGROUND", (c, r), (c, r), fill))
                status_style = ParagraphStyle(
                    f"PdfStatus{r}_{c}",
                    parent=body_style,
                    fontName="Helvetica-Bold",
                    textColor=ink or body_style.textColor,
                )
                new_row.append(_wrap_pdf_cell(plain, status_style))
            else:
                new_row.append(_wrap_pdf_cell(plain, body_style))
        wrapped.append(new_row)
    tbl = Table(wrapped, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    tbl.setStyle(TableStyle(style_commands))
    return tbl


def _figure_png(fig, dpi=160):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _figure_to_rl(fig, width_mm=175):
    png = _figure_png(fig, dpi=180)
    img = RLImage(io.BytesIO(png))
    img.drawWidth = width_mm * mm
    from PIL import Image as PILImage
    with PILImage.open(io.BytesIO(png)) as im:
        w, h = im.size
    img.drawHeight = img.drawWidth * h / w
    return img


class _FillRemainingImage(Flowable):
    """Scale a chart to the space left on the page, or move it onto the next page.

    When the chart consumes the remaining height, the following flowable starts
    on the next page, which is the page break after the vertical view.
    """

    def __init__(self, png_bytes, max_width, min_height):
        super().__init__()
        self.png_bytes = png_bytes
        self.max_width = max_width
        self.min_height = min_height
        self._image = None
        self._w = 0
        self._h = 0

    def _reader(self):
        if self._image is None:
            self._image = ImageReader(io.BytesIO(self.png_bytes))
        return self._image

    def wrap(self, availWidth, availHeight):
        if availHeight < self.min_height:
            return availWidth, availHeight + 1
        img_w, img_h = self._reader().getSize()
        aspect = float(img_h) / float(img_w) if img_w else 1.0
        width = min(availWidth, self.max_width)
        height = width * aspect
        if height > availHeight:
            height = availHeight
            width = height / aspect if aspect else width
        self._img_w = width
        self._img_h = height
        # Occupy the whole remainder so the survey summary starts on the next page.
        self.width = width
        self.height = availHeight
        return self.width, self.height

    def draw(self):
        # The flowable box is taller than the picture when the picture is width-limited.
        # Draw from the top of that box; ReportLab's origin is the bottom-left corner.
        self.canv.drawImage(
            self._reader(),
            0,
            max(0, self.height - self._img_h),
            width=self._img_w,
            height=min(self._img_h, self.height),
            preserveAspectRatio=True,
            mask="auto",
        )


def _finite_number(*values):
    for value in values:
        if value is None or value == "" or value == "—":
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            return number
    return None


def parse_design_target(design_target):
    """Normalize an optional subsurface target for the vertical view.

    Headless callers pass ``design_target`` to ``generate_pdf_report``.
    A mapping uses ``easting``, ``northing`` and ``tvdss`` (``elevation`` is
    accepted for the depth). A sequence is ``(easting, northing, tvdss)``.
    Missing or incomplete input returns None and the last survey station is used.
    """
    if design_target is None:
        return None
    if isinstance(design_target, (list, tuple)):
        if len(design_target) < 3:
            return None
        easting, northing, tvdss = (_finite_number(v) for v in design_target[:3])
    elif isinstance(design_target, dict):
        easting = _finite_number(
            design_target.get("easting"), design_target.get("Easting"),
            design_target.get("target_e"), design_target.get("x"), design_target.get("X"),
        )
        northing = _finite_number(
            design_target.get("northing"), design_target.get("Northing"),
            design_target.get("target_n"), design_target.get("y"), design_target.get("Y"),
        )
        tvdss = _finite_number(
            design_target.get("tvdss"), design_target.get("TVDSS"),
            design_target.get("elevation"), design_target.get("target_z"),
            design_target.get("target_depth"), design_target.get("z"), design_target.get("Z"),
        )
    else:
        return None
    if easting is None or northing is None or tvdss is None:
        return None
    return {"easting": easting, "northing": northing, "tvdss": tvdss}


def _known_design_target(inputs, geom=None):
    """Target already stored with a planned well, if the three coordinates exist."""
    inputs = inputs or {}
    geom = geom or {}
    return parse_design_target({
        "easting": _finite_number(inputs.get("Target Easting (m)"), geom.get("target_e")),
        "northing": _finite_number(inputs.get("Target Northing (m)"), geom.get("target_n")),
        "tvdss": _finite_number(inputs.get("Target Depth (mASL)"), geom.get("target_z")),
    })


def _min_curve_step(inc1, azi1, inc_s, azi_s, length):
    """North, east and TVD change over ``length`` m of a minimum-curvature step."""
    if length <= 1e-9:
        return 0.0, 0.0, 0.0
    beta = math.radians(_dogleg_deg(inc1, azi1, inc_s, azi_s))
    rf = 1.0 if beta < 1e-12 else (2.0 / beta) * math.tan(beta / 2.0)
    i1, a1 = math.radians(inc1), math.radians(azi1)
    i_s, a_s = math.radians(inc_s), math.radians(azi_s)
    d_north = (length / 2.0) * (math.sin(i1) * math.cos(a1) + math.sin(i_s) * math.cos(a_s)) * rf
    d_east = (length / 2.0) * (math.sin(i1) * math.sin(a1) + math.sin(i_s) * math.sin(a_s)) * rf
    d_tvd = (length / 2.0) * (math.cos(i1) + math.cos(i_s)) * rf
    return d_north, d_east, d_tvd


def _station_point(row, surface_n, surface_e):
    """One stored survey station, without interpolating away from a snapped target."""
    northing = float(row["Northing"])
    easting = float(row["Easting"])
    bur = 0.0
    for col in ("BUR", "DLS"):
        if col in row.index:
            value = pd.to_numeric(row[col], errors="coerce")
            if pd.notna(value):
                bur = float(value)
                break
    return {
        "name": "Target",
        "md": float(row["MD"]),
        "inc": float(row["Inclination"]),
        "azimuth": float(row["Azimuth"]),
        "tvd": float(row["TVD"]),
        "northing": northing,
        "easting": easting,
        "displacement": math.hypot(northing - surface_n, easting - surface_e),
        "tvdss": float(row["TVDSS"]),
        "bur": float(bur),
        "nudge_bur": None,
        "main_bur": None,
        "nudge_inc": None,
        "final_inc": None,
    }


def _point_on_segment(row1, row2, fraction, surface_n, surface_e):
    """Survey values at a fraction of one minimum-curvature segment."""
    fraction = min(1.0, max(0.0, float(fraction)))
    if fraction <= 1e-8:
        return _station_point(row1, surface_n, surface_e)
    if fraction >= 1.0 - 1e-8:
        return _station_point(row2, surface_n, surface_e)
    md1 = float(row1["MD"])
    md2 = float(row2["MD"])
    length = (md2 - md1) * fraction
    inc1 = float(row1["Inclination"])
    azi1 = float(row1["Azimuth"])
    inc2 = float(row2["Inclination"])
    azi2 = float(row2["Azimuth"])
    inc_s, azi_s = trajectory._attitude_along_arc(inc1, azi1, inc2, azi2, fraction)
    d_n, d_e, d_tvd = _min_curve_step(inc1, azi1, inc_s, azi_s, length)
    northing = float(row1["Northing"]) + d_n
    easting = float(row1["Easting"]) + d_e
    tvd = float(row1["TVD"]) + d_tvd
    tvdss = float(row1["TVDSS"]) - d_tvd
    span = md2 - md1
    bur = _dogleg_deg(inc1, azi1, inc2, azi2) / span * 30.0 if span > 1e-9 else 0.0
    return {
        "name": "Target",
        "md": md1 + length,
        "inc": float(inc_s),
        "azimuth": float(azi_s),
        "tvd": tvd,
        "northing": northing,
        "easting": easting,
        "displacement": math.hypot(northing - surface_n, easting - surface_e),
        "tvdss": tvdss,
        "bur": float(bur),
        "nudge_bur": None,
        "main_bur": None,
        "nudge_inc": None,
        "final_inc": None,
    }


def _distance_to_target(point, design_target):
    return math.sqrt(
        (point["easting"] - design_target["easting"]) ** 2
        + (point["northing"] - design_target["northing"]) ** 2
        + (point["tvdss"] - design_target["tvdss"]) ** 2
    )


def nearest_survey_point(detailed, design_target):
    """Point on the survey closest to a design target, interpolated by minimum curvature.

    ``design_target`` is the mapping returned by ``parse_design_target``.
    The search samples each segment and then refines the closest one.
    """
    target = parse_design_target(design_target)
    if target is None or detailed is None or len(detailed) == 0:
        return None
    df = detailed.sort_values("MD").reset_index(drop=True)
    required = ["MD", "Inclination", "Azimuth", "TVD", "TVDSS", "Northing", "Easting"]
    if any(col not in df.columns for col in required):
        return None
    surface_n = float(df["Northing"].iloc[0])
    surface_e = float(df["Easting"].iloc[0])
    if len(df) == 1:
        only = _point_on_segment(df.iloc[0], df.iloc[0], 0.0, surface_n, surface_e)
        return only

    best = None
    best_dist = None
    best_where = None
    samples = (0.0, 0.25, 0.5, 0.75, 1.0)
    for i in range(len(df) - 1):
        row1 = df.iloc[i]
        row2 = df.iloc[i + 1]
        if float(row2["MD"]) - float(row1["MD"]) <= 1e-9:
            continue
        for fraction in samples:
            point = _point_on_segment(row1, row2, fraction, surface_n, surface_e)
            dist = _distance_to_target(point, target)
            if best_dist is None or dist < best_dist:
                best = point
                best_dist = dist
                best_where = (i, fraction)

    if best_where is None:
        return best
    index, fraction = best_where
    row1 = df.iloc[index]
    row2 = df.iloc[index + 1]
    window = 0.25
    lo = max(0.0, fraction - window)
    hi = min(1.0, fraction + window)
    golden = (math.sqrt(5.0) - 1.0) / 2.0

    def dist_at(frac):
        return _distance_to_target(
            _point_on_segment(row1, row2, frac, surface_n, surface_e), target,
        )

    left, right = lo, hi
    for _ in range(22):
        span = right - left
        if span < 1e-5:
            break
        c = right - golden * span
        d = left + golden * span
        if dist_at(c) < dist_at(d):
            right = d
        else:
            left = c
    return _point_on_segment(row1, row2, (left + right) / 2.0, surface_n, surface_e)


def _markers_with_target(markers, target_point):
    """Insert the design target immediately before TD.

    The row is omitted only when the target MD is the TD station itself
    (within 0.01 m). A target a few tenths of a metre short of TD, such as
    2,099.76 m against a 2,100 m TD, is still listed.
    """
    if target_point is None:
        return markers
    td_md = next((marker["md"] for marker in markers if marker["name"] == "TD"), None)
    if td_md is not None and abs(float(target_point["md"]) - float(td_md)) <= 0.01:
        return markers
    rows = []
    placed = False
    for marker in markers:
        if marker["name"] == "TD" and not placed:
            rows.append(target_point)
            placed = True
        rows.append(marker)
    if not placed:
        rows.append(target_point)
    return rows


def _new_well_legend(subject_name):
    name = str(subject_name or "").strip()
    if not name or name.lower() == "new well":
        return "New Well"
    return f"New Well - {name}"


def _dogleg_deg(inc1, azi1, inc2, azi2):
    i1 = math.radians(float(inc1))
    i2 = math.radians(float(inc2))
    da = math.radians(((float(azi2) - float(azi1) + 180.0) % 360.0) - 180.0)
    value = math.cos(i1) * math.cos(i2) + math.sin(i1) * math.sin(i2) * math.cos(da)
    value = max(-1.0, min(1.0, value))
    return math.degrees(math.acos(value))


def _consecutive_bur(df):
    """Dogleg severity in deg/30 m. The first station is 0, matching DLS."""
    inc = pd.to_numeric(df["Inclination"], errors="coerce").fillna(0.0).to_numpy()
    azi = pd.to_numeric(df["Azimuth"], errors="coerce").fillna(0.0).to_numpy()
    md = pd.to_numeric(df["MD"], errors="coerce").fillna(0.0).to_numpy()
    out = np.zeros(len(df), dtype=float)
    for i in range(1, len(df)):
        delta_md = float(md[i] - md[i - 1])
        if delta_md <= 1e-9:
            continue
        out[i] = _dogleg_deg(inc[i - 1], azi[i - 1], inc[i], azi[i]) / delta_md * 30.0
    return out


def _row_bur(df, index, fallback=None):
    if fallback is not None and np.isfinite(float(fallback)):
        return float(fallback)
    for col in ("BUR", "DLS"):
        if col in df.columns:
            value = pd.to_numeric(df.loc[index, col], errors="coerce")
            if pd.notna(value):
                return float(value)
    return 0.0


def _nearest_index(df, md):
    if md is None or (isinstance(md, float) and not np.isfinite(md)):
        return None
    return int((pd.to_numeric(df["MD"], errors="coerce") - float(md)).abs().idxmin())


def _build_segments(inc):
    """Contiguous stations where inclination is clearly increasing."""
    inc = np.asarray(inc, dtype=float)
    delta = np.diff(inc, prepend=inc[0])
    building = delta > 0.2
    segments = []
    start = None
    for i, is_build in enumerate(building):
        if is_build and start is None:
            start = i
        elif not is_build and start is not None:
            if i - start >= 2:
                segments.append((start, i - 1))
            start = None
    if start is not None and len(inc) - start >= 2:
        segments.append((start, len(inc) - 1))
    cleaned = []
    for a, b in segments:
        begin = a - 1 if a > 0 and inc[a - 1] < inc[a] - 0.05 else a
        cleaned.append((max(0, begin), b))
    return cleaned


def _trajectory_key_points(detailed, design_info=None):
    """Surface, nudge, KOP, EOB and TD rows for the vertical section and summary.

    Planned design depths are used when the well was calculated in the app.
    Otherwise the stations are read from the survey: a shallow build followed
    by a hold and a second build is a nudge, and a single build is KOP to EOB.
    """
    df = detailed.sort_values("MD").reset_index(drop=True)
    info = design_info or {}
    points = {}

    def put(name, idx):
        if idx is None:
            return
        points[name] = int(idx)

    if "Parameter" in df.columns:
        labels = df["Parameter"].astype(str)
        nudge_rows = df.index[labels.eq("Nudge")].tolist()
        build_rows = df.index[labels.eq("Build")].tolist()
        if nudge_rows:
            put("Start Nudge", nudge_rows[0])
            put("End of Nudge", nudge_rows[-1])
        if build_rows:
            put("KOP", build_rows[0])
            put("EOB", build_rows[-1])

    for name, key in (
        ("Start Nudge", "nudge_start_md"),
        ("End of Nudge", "nudge_end_md"),
        ("KOP", "kop"),
        ("EOB", "eob"),
    ):
        found = _nearest_index(df, info.get(key))
        if found is not None:
            put(name, found)

    if "KOP" not in points or "EOB" not in points:
        inc = pd.to_numeric(df["Inclination"], errors="coerce").fillna(0.0).to_numpy()
        segments = _build_segments(inc)
        if len(segments) >= 2:
            gap = inc[segments[0][1]:segments[1][0] + 1]
            held = len(gap) == 0 or float(np.max(gap) - np.min(gap)) < 1.5
            if held:
                put("Start Nudge", points.get("Start Nudge", segments[0][0]))
                put("End of Nudge", points.get("End of Nudge", segments[0][1]))
                put("KOP", points.get("KOP", segments[1][0]))
                put("EOB", points.get("EOB", segments[1][1]))
            else:
                put("KOP", points.get("KOP", segments[-1][0]))
                put("EOB", points.get("EOB", segments[-1][1]))
        elif len(segments) == 1:
            put("KOP", points.get("KOP", segments[0][0]))
            put("EOB", points.get("EOB", segments[0][1]))

    order = ["Surface", "Start Nudge", "End of Nudge", "KOP", "EOB", "TD"]
    rows = [("Surface", 0), ("TD", len(df) - 1)]
    for name in ("Start Nudge", "End of Nudge", "KOP", "EOB"):
        if name in points:
            rows.append((name, points[name]))
    rows.sort(key=lambda item: order.index(item[0]))

    nudge_bur = info.get("nudge_bur")
    main_bur = info.get("bur")
    records = []
    for name, idx in rows:
        row = df.loc[idx]
        if name == "End of Nudge":
            bur = _row_bur(df, idx, nudge_bur)
        elif name == "EOB" and main_bur is not None:
            bur = float(main_bur)
        elif name == "EOB" and "KOP" in points:
            span = df.loc[points["KOP"]:idx]
            col = "BUR" if "BUR" in span.columns else ("DLS" if "DLS" in span.columns else None)
            if col:
                vals = pd.to_numeric(span[col], errors="coerce").dropna()
                vals = vals[vals > 0.05]
                bur = float(vals.median()) if not vals.empty else _row_bur(df, idx)
            else:
                bur = _row_bur(df, idx)
        else:
            bur = _row_bur(df, idx)
        records.append({
            "name": name,
            "md": float(row["MD"]),
            "inc": float(row["Inclination"]),
            "azimuth": float(row["Azimuth"]),
            "tvd": float(row["TVD"]),
            "northing": float(row["Northing"]) if "Northing" in df.columns else float("nan"),
            "easting": float(row["Easting"]) if "Easting" in df.columns else float("nan"),
            "displacement": float(row["Displacement"]) if "Displacement" in df.columns else float("nan"),
            "bur": float(bur),
            "nudge_bur": None if nudge_bur is None else float(nudge_bur),
            "main_bur": None if main_bur is None else float(main_bur),
            "nudge_inc": info.get("nudge_inc"),
            "final_inc": info.get("target_inc"),
        })
    return records


def _callout_inc_bur(marker):
    """End of Nudge uses the nudge inc/BUR. EOB uses the final inc and main BUR."""
    inc = marker["inc"]
    bur = marker["bur"]
    if marker["name"] == "End of Nudge" and marker.get("nudge_inc") not in (None, ""):
        inc = marker["nudge_inc"]
    if marker["name"] == "End of Nudge" and marker.get("nudge_bur") not in (None, ""):
        bur = marker["nudge_bur"]
    if marker["name"] == "EOB" and marker.get("final_inc") not in (None, ""):
        inc = marker["final_inc"]
    if marker["name"] == "EOB" and marker.get("main_bur") not in (None, ""):
        bur = marker["main_bur"]
    return inc, bur


def _marker_callout(marker):
    """Name on the first line, then only the fields that belong on that marker.

    Start Nudge is MD only. KOP is MD, inclination and azimuth. End of Nudge
    and EOB add BUR, using the nudge rate or the main build rate respectively.
    """
    name = marker["name"]
    md_txt = f"MD {_fmt(marker['md'])} m"
    if name == "Start Nudge":
        return f"{name}\n{md_txt}"
    inc, bur = _callout_inc_bur(marker)
    inc_line = f"{md_txt}, Inc {_fmt(inc, 1)}°"
    azi_line = f"Azi {_fmt(marker['azimuth'])}°"
    if name == "KOP":
        return f"{name}\n{inc_line}\n{azi_line}"
    return f"{name}\n{inc_line}\n{azi_line}, BUR {_fmt(bur, 2)}°/30m"


def _pad_bbox(box, px, py):
    return Bbox.from_extents(box.x0 - px, box.y0 - py, box.x1 + px, box.y1 + py)


def _bbox_overlap(a, b):
    width = min(a.x1, b.x1) - max(a.x0, b.x0)
    height = min(a.y1, b.y1) - max(a.y0, b.y0)
    if width <= 0 or height <= 0:
        return 0.0
    return width * height


def _place_vertical_callouts(fig, ax, markers, target_xy=None):
    """Place every callout to the right of its point.

    Returns True when a label still crosses the right edge, so the caller can
    widen that margin and try again. Labels also stay off each other, the
    legend and the target marker.
    """
    if not markers:
        return False
    for text in list(ax.texts):
        text.remove()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    blocked = []
    for tick in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        if tick.get_text():
            blocked.append(_pad_bbox(tick.get_window_extent(renderer), 8, 10))
    legend = ax.get_legend()
    if legend is not None:
        blocked.append(_pad_bbox(legend.get_window_extent(renderer), 8, 8))
    if target_xy is not None:
        tx, ty = ax.transData.transform(target_xy)
        blocked.append(Bbox.from_extents(tx - 16, ty - 16, tx + 16, ty + 16))

    gaps = (16, 30, 48, 70, 96)
    lifts = (0, 26, -30, 54, -58, 84, -88, 114, -118)
    clipped = False

    for marker in sorted(markers, key=lambda item: (item["tvd"], item["displacement"])):
        text = _marker_callout(marker)
        chosen = None
        chosen_box = None
        chosen_score = None
        for gap, dy in ((gap, dy) for gap in gaps for dy in lifts):
            ann = ax.annotate(
                text,
                xy=(marker["displacement"], marker["tvd"]),
                xytext=(gap, dy),
                textcoords="offset points",
                fontsize=7,
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="-", color="#444444", lw=0.6),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#777777", alpha=0.94),
                zorder=7,
                annotation_clip=False,
            )
            fig.canvas.draw()
            box = ann.get_window_extent(renderer)
            score = 0.0
            for other in blocked:
                score += _bbox_overlap(box, other) * 8.0
            if box.x1 > axes_box.x1 - 4:
                score += 12000.0 + (box.x1 - (axes_box.x1 - 4)) * 50.0
            if box.x0 < axes_box.x0 + 4:
                score += 8000.0
            if box.y0 < axes_box.y0 + 3 or box.y1 > axes_box.y1 - 3:
                score += 4000.0
            if chosen is None or score < chosen_score:
                if chosen is not None:
                    chosen.remove()
                chosen = ann
                chosen_box = box
                chosen_score = score
            else:
                ann.remove()
            if score == 0.0:
                break
        if chosen is not None and chosen_box is not None:
            blocked.append(_pad_bbox(chosen_box, 6, 6))
            if chosen_score and chosen_score >= 12000.0:
                clipped = True
    return clipped


def _plot_new_well(p3_detailed, markers=None, subject_name="", target_point=None):
    fig, ax = plt.subplots(figsize=(7.4, 10.4))
    ax.plot(p3_detailed["Displacement"], p3_detailed["TVD"], linewidth=2.5, color="#ff4b4b", label="New Well")
    if target_point is not None:
        target_tvd = float(target_point["tvd"])
        target_disp = float(target_point["displacement"])
    else:
        target_tvd = float(p3_detailed["TVD"].iloc[-1])
        target_disp = float(p3_detailed["Displacement"].iloc[-1])
    ax.scatter([target_disp], [target_tvd], marker="x", s=90, linewidths=2, color="#19d3c5", label="Target", zorder=6)
    chart_markers = [m for m in (markers or []) if m["name"] not in ("Surface", "TD", "Target")]
    for marker in chart_markers:
        ax.scatter([marker["displacement"]], [marker["tvd"]], s=36, color="#222222", zorder=6)
    max_tvd = max(float(p3_detailed["TVD"].max()), target_tvd, 1.0)
    max_disp = max(float(p3_detailed["Displacement"].max()), target_disp, 1.0)
    y_top = max_tvd * 1.06
    # Labels sit to the right of each point, so the positive-displacement margin has to hold them.
    right_pad = max(200.0, max_disp * 0.42)
    title_name = str(subject_name or "").strip()
    ax.set_title(f"Vertical View of {title_name}" if title_name else "Vertical View", fontweight="bold")
    ax.set_xlabel("Displacement (m)")
    ax.set_ylabel("TVD (m)")
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(loc="upper right")
    for _ in range(5):
        ax.set_xlim(-50, max_disp + right_pad)
        ax.set_ylim(y_top, 0)
        fig.tight_layout()
        clipped = _place_vertical_callouts(
            fig, ax, chart_markers, target_xy=(target_disp, target_tvd),
        )
        if not clipped:
            break
        right_pad *= 1.45
    return fig


def _plot_plan_new_vs_offset(offset_result, p3_detailed, color_map, surface_e, surface_n, target_e, target_n, subject_name=""):
    fig, ax = plt.subplots(figsize=(8, 7))
    legend_name = _new_well_legend(subject_name)
    for well, odf in offset_result.groupby("Well"):
        ax.plot(odf["X"] - surface_e, odf["Y"] - surface_n,
                linewidth=1.8, color=color_map.get(str(well)), label=str(well))
    ax.plot(p3_detailed["E+"], p3_detailed["N+"], linewidth=3, color="#ff4b4b", label=legend_name)
    ax.scatter([0], [0], color="#2ecc71", s=50, label="New Well Surface")
    ax.scatter([target_e - surface_e], [target_n - surface_n], color="#19d3c5", marker="x", s=90, linewidths=2, label="Target")
    ax.set_title("PLAN VIEW — NEW WELL vs OFFSET WELLS", fontweight="bold")
    ax.set_xlabel("ΔEasting from New Well Surface (m)")
    ax.set_ylabel("ΔNorthing from New Well Surface (m)")
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def _plot_static_3d(uresult, critical_row, color_map, surface_e, surface_n, surface_z):
    """Static trajectory-only 3D view for the PDF report (Matplotlib)."""
    fig = plt.figure(figsize=(8.5, 7.0))
    ax = fig.add_subplot(111, projection="3d")

    new = uresult[uresult["Well"].astype(str).str.strip().str.lower() == "new well"]
    offs = uresult[uresult["Well"].astype(str).str.strip().str.lower() != "new well"]

    for well, odf in offs.groupby("Well"):
        odf = odf.sort_values("MD")
        ax.plot(
            odf["X"] - surface_e,
            odf["Y"] - surface_n,
            odf["Z"] - surface_z,
            linewidth=1.5,
            color=color_map.get(str(well)),
            label=str(well),
        )

    new = new.sort_values("MD")
    ax.plot(
        new["X"] - surface_e,
        new["Y"] - surface_n,
        new["Z"] - surface_z,
        linewidth=2.8,
        color="#ff4b4b",
        label="New Well",
    )

    cx = [float(critical_row["New X"]) - surface_e, float(critical_row["Offset X"]) - surface_e]
    cy = [float(critical_row["New Y"]) - surface_n, float(critical_row["Offset Y"]) - surface_n]
    cz = [float(critical_row["New Z"]) - surface_z, float(critical_row["Offset Z"]) - surface_z]
    ax.plot(cx, cy, cz, color="#111111", linewidth=2.5, linestyle="--", label="Critical Separation")
    ax.scatter(cx, cy, cz, color="#111111", s=28)

    ax.set_xlabel("ΔEasting (m)")
    ax.set_ylabel("ΔNorthing (m)")
    ax.set_zlabel("ΔElevation (m)")
    ax.set_title("3D VIEW — PRELIMINARY ANTI-COLLISION", fontweight="bold")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    return fig


def _add_station_ellipse_rings(fig, well_df, name, color, origin, z_min=None, z_max=None, n_points=12):
    """One Plotly trace of every survey-station ellipse for a single well."""
    xs, ys, zs = error_ellipse_rings(well_df, n_points=n_points, z_min=z_min, z_max=z_max)
    if len(xs) < 2:
        return
    ox, oy, oz = origin
    fig.add_trace(go.Scatter3d(
        x=[(v - ox) if np.isfinite(v) else np.nan for v in xs],
        y=[(v - oy) if np.isfinite(v) else np.nan for v in ys],
        z=[(v - oz) if np.isfinite(v) else np.nan for v in zs],
        mode="lines",
        name=f"{name} error rings",
        legendgroup=str(name),
        showlegend=False,
        line=dict(width=2, color=color),
        hoverinfo="skip",
    ))


def _plot_plotly_3d_anti_collision(uresult, selected, selected_well, color_map,
                                   surface_e, surface_n, surface_z, show_rings=True):
    """Build the same Plotly 3D view used in Phase 3 for PDF export.

    The report intentionally reuses the Phase 3 coordinate system and visual
    logic: local coordinates are referenced to the New Well surface, and the
    same continuous uncertainty tubes are rendered from the same trajectory
    data and 5 m interpolation.
    """
    fig = go.Figure()

    new_ref = uresult[
        uresult["Well"].astype(str).str.strip().str.lower() == "new well"
    ].copy()
    offset_ref = uresult[
        uresult["Well"].astype(str).str.strip().str.lower() != "new well"
    ].copy()

    # Offset trajectories.
    for well, odf in offset_ref.groupby("Well"):
        odf = odf.sort_values("MD")
        fig.add_trace(go.Scatter3d(
            x=(odf["X"] - surface_e).astype(float),
            y=(odf["Y"] - surface_n).astype(float),
            z=(odf["Z"] - surface_z).astype(float),
            mode="lines",
            name=str(well),
            legendgroup=str(well),
            line=dict(width=4, color=color_map.get(str(well))),
            hovertemplate=(
                f"<b>{well}</b><br>"
                "MD=%{customdata[0]:.1f} m<br>"
                "TVDSS=%{customdata[1]:.1f} m<br>"
                "ΔEasting=%{x:.2f} m<br>"
                "ΔNorthing=%{y:.2f} m<extra></extra>"
            ),
            customdata=odf[["MD", "Z"]].astype(float).to_numpy(),
        ))

    # New Well trajectory.
    new_plot = new_ref.sort_values("MD")
    fig.add_trace(go.Scatter3d(
        x=(new_plot["X"] - surface_e).astype(float),
        y=(new_plot["Y"] - surface_n).astype(float),
        z=(new_plot["Z"] - surface_z).astype(float),
        mode="lines",
        name="New Well",
        legendgroup="New Well",
        line=dict(width=7, color="#ff4b4b"),
        hovertemplate=(
            "<b>New Well</b><br>"
            "MD=%{customdata[0]:.1f} m<br>"
            "TVDSS=%{customdata[1]:.1f} m<br>"
            "ΔEasting=%{x:.2f} m<br>"
            "ΔNorthing=%{y:.2f} m<extra></extra>"
        ),
        customdata=new_plot[["MD", "Z"]].astype(float).to_numpy(),
    ))

    # Continuous positional-error envelope tubes — exactly the same method as Phase 3.
    tube_sources = [("New Well", new_ref)] + [
        (str(w), g.copy()) for w, g in offset_ref.groupby("Well")
    ]
    tube_colors = {"New Well": "#ff4b4b", **color_map}
    for tube_name, tube_df in tube_sources:
        path = interpolated_uncertainty_path(tube_df, step_md=5.0)
        if len(path) < 2:
            continue
        verts, ti, tj, tk, _ = error_envelope_tube_from_path(path, n_ring=16)
        if not verts:
            continue
        fig.add_trace(go.Mesh3d(
            x=[v[0] - surface_e for v in verts],
            y=[v[1] - surface_n for v in verts],
            z=[v[2] - surface_z for v in verts],
            i=ti, j=tj, k=tk,
            name=f"{tube_name} Error Envelope",
            legendgroup=f"envelope_{tube_name}",
            showlegend=False,
            color=tube_colors.get(tube_name, "#999999"),
            opacity=0.16,
            hoverinfo="skip",
        ))

    # Survey-station error rings. One trace per well, same colors as the paths.
    if show_rings:
        origin = (surface_e, surface_n, surface_z)
        _add_station_ellipse_rings(fig, new_ref, "New Well", "#ff4b4b", origin)
        for well, odf in offset_ref.groupby("Well"):
            _add_station_ellipse_rings(
                fig, odf, str(well), color_map.get(str(well), "#999999"), origin
            )

    # Critical separation line.
    nx = float(selected["New X"] - surface_e)
    ny = float(selected["New Y"] - surface_n)
    nz = float(selected["New Z"] - surface_z)
    ox = float(selected["Offset X"] - surface_e)
    oy = float(selected["Offset Y"] - surface_n)
    oz = float(selected["Offset Z"] - surface_z)
    tvdss = float(selected["TVDSS (m)"])
    ctc = float(selected["Center Distance (m)"])

    fig.add_trace(go.Scatter3d(
        x=[nx, ox], y=[ny, oy], z=[nz, oz],
        mode="lines",
        name="Critical Separation",
        line=dict(width=7, dash="dash", color="#111111"),
        hovertemplate=(
            f"<b>Critical Separation</b><br>"
            f"TVDSS={tvdss:.2f} m<br>"
            f"Distance={ctc:.2f} m<extra></extra>"
        ),
    ))

    # Critical point markers.
    fig.add_trace(go.Scatter3d(
        x=[nx], y=[ny], z=[nz], mode="markers",
        name="New Well Critical Point",
        showlegend=False,
        marker=dict(size=8, color="#ff4b4b", symbol="diamond"),
    ))
    fig.add_trace(go.Scatter3d(
        x=[ox], y=[oy], z=[oz], mode="markers",
        name="Offset Critical Point",
        showlegend=False,
        marker=dict(size=8, color="#111111", symbol="diamond"),
    ))

    # Critical error ellipses.
    from trajectory import error_ellipse_from_row
    new_row = {
        "X": float(selected["New X"]), "Y": float(selected["New Y"]), "Z": float(selected["New Z"]),
        "_tx": float(selected["New TX"]), "_ty": float(selected["New TY"]), "_tz": float(selected["New TZ"]),
        "Azimuth Error": float(selected["New Well Azimuth Error (m)"]),
        "Inclination Error": float(selected["New Well Inclination Error (m)"]),
    }
    off_row = {
        "X": float(selected["Offset X"]), "Y": float(selected["Offset Y"]), "Z": float(selected["Offset Z"]),
        "_tx": float(selected["Offset TX"]), "_ty": float(selected["Offset TY"]), "_tz": float(selected["Offset TZ"]),
        "Azimuth Error": float(selected["Offset Well Azimuth Error (m)"]),
        "Inclination Error": float(selected["Offset Well Inclination Error (m)"]),
    }
    new_ellipse = error_ellipse_from_row(new_row, n_points=48)
    off_ellipse = error_ellipse_from_row(off_row, n_points=48)

    for pts, name, color in [
        (new_ellipse, "New Well Error Envelope", "#ff4b4b"),
        (off_ellipse, f"{selected_well} Error Envelope", color_map.get(selected_well, "#999999")),
    ]:
        fig.add_trace(go.Scatter3d(
            x=[p[0] - surface_e for p in pts],
            y=[p[1] - surface_n for p in pts],
            z=[p[2] - surface_z for p in pts],
            mode="lines",
            name=name,
            showlegend=False,
            line=dict(width=4, color=color),
            hoverinfo="skip",
        ))

    fig.update_layout(
        title=dict(
            text="6.2  3D VIEW — PRELIMINARY ANTI-COLLISION WITH ERROR ENVELOPE",
            x=0, xanchor="left", font=dict(size=18),
        ),
        height=760,
        margin=dict(l=0, r=0, t=85, b=0),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.03,
            xanchor="left", x=0, font=dict(size=10),
            bgcolor="rgba(255,255,255,0.85)", borderwidth=0,
            entrywidth=110, itemsizing="constant",
        ),
        scene=dict(
            xaxis_title="ΔEasting (m)",
            yaxis_title="ΔNorthing (m)",
            zaxis_title="TVDSS relative to New Well Surface (m)",
            aspectmode="data",
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.25)),
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig


def _plot_ellipse_ring(ax, points, surface_e, surface_n, surface_z, color, linewidth, alpha):
    if not points:
        return
    ax.plot(
        [p[0] - surface_e for p in points],
        [p[1] - surface_n for p in points],
        [p[2] - surface_z for p in points],
        color=color,
        linewidth=linewidth,
        alpha=alpha,
    )


def _plot_matplotlib_3d_error_envelope(uresult, selected, selected_well, color_map,
                                      surface_e, surface_n, surface_z, show_rings=True):
    """Static 3D anti-collision view with uncertainty rings for the PDF.

    Same local coordinates and critical pair as the interactive Plotly view.
    Rings are the positional-error ellipses along each well, drawn with
    Matplotlib so the report does not need Chrome or Kaleido.
    """
    from trajectory import error_ellipse_from_row

    fig = plt.figure(figsize=(8.5, 7.2))
    ax = fig.add_subplot(111, projection="3d")
    new_ref = uresult[uresult["Well"].astype(str).str.strip().str.lower() == "new well"].copy()
    offset_ref = uresult[uresult["Well"].astype(str).str.strip().str.lower() != "new well"].copy()

    def _rings(df, color):
        if not show_rings or df is None or df.empty:
            return
        path = interpolated_uncertainty_path(df, step_md=80.0)
        if path is None or path.empty:
            return
        for _, row in path.iterrows():
            _plot_ellipse_ring(
                ax, error_ellipse_from_row(row, n_points=28),
                surface_e, surface_n, surface_z, color, 2.4, 0.95,
            )

    for well, odf in offset_ref.groupby("Well"):
        odf = odf.sort_values("MD")
        color = color_map.get(str(well), "#999999")
        ax.plot(
            odf["X"] - surface_e, odf["Y"] - surface_n, odf["Z"] - surface_z,
            linewidth=1.6, color=color, label=str(well),
        )
        _rings(odf, color)

    new_plot = new_ref.sort_values("MD")
    ax.plot(
        new_plot["X"] - surface_e, new_plot["Y"] - surface_n, new_plot["Z"] - surface_z,
        linewidth=2.6, color="#ff4b4b", label="New Well",
    )
    _rings(new_plot, "#ff4b4b")

    nx = float(selected["New X"] - surface_e)
    ny = float(selected["New Y"] - surface_n)
    nz = float(selected["New Z"] - surface_z)
    ox = float(selected["Offset X"] - surface_e)
    oy = float(selected["Offset Y"] - surface_n)
    oz = float(selected["Offset Z"] - surface_z)
    ax.plot([nx, ox], [ny, oy], [nz, oz], color="#111111", linewidth=2.2, linestyle="--", label="Critical Separation")
    ax.scatter([nx, ox], [ny, oy], [nz, oz], color="#111111", s=36, zorder=5)

    new_row = {
        "X": float(selected["New X"]), "Y": float(selected["New Y"]), "Z": float(selected["New Z"]),
        "_tx": float(selected["New TX"]), "_ty": float(selected["New TY"]), "_tz": float(selected["New TZ"]),
        "Azimuth Error": float(selected["New Well Azimuth Error (m)"]),
        "Inclination Error": float(selected["New Well Inclination Error (m)"]),
    }
    off_row = {
        "X": float(selected["Offset X"]), "Y": float(selected["Offset Y"]), "Z": float(selected["Offset Z"]),
        "_tx": float(selected["Offset TX"]), "_ty": float(selected["Offset TY"]), "_tz": float(selected["Offset TZ"]),
        "Azimuth Error": float(selected["Offset Well Azimuth Error (m)"]),
        "Inclination Error": float(selected["Offset Well Inclination Error (m)"]),
    }
    _plot_ellipse_ring(ax, error_ellipse_from_row(new_row, n_points=48), surface_e, surface_n, surface_z, "#9b0000", 4.0, 1.0)
    _plot_ellipse_ring(
        ax, error_ellipse_from_row(off_row, n_points=48),
        surface_e, surface_n, surface_z, "#0b3d91", 4.0, 1.0,
    )

    # Default camera and data limits, with a small margin around every well and ring.
    ax.autoscale_view()
    for get_lim, set_lim in (
        (ax.get_xlim, ax.set_xlim),
        (ax.get_ylim, ax.set_ylim),
        (ax.get_zlim, ax.set_zlim),
    ):
        lo, hi = get_lim()
        pad = max((hi - lo) * 0.04, 1.0)
        set_lim(lo - pad, hi + pad)
    ax.set_xlabel("ΔEasting (m)")
    ax.set_ylabel("ΔNorthing (m)")
    ax.set_zlabel("ΔElevation (m)")
    ax.set_title("3D VIEW — ANTI COLLISION WITH ERROR ENVELOPE", fontweight="bold")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    return fig


def _plotly_figure_to_rl(fig, width_mm=165):
    """Optional Kaleido export. Returns None when Chrome cannot render the figure.

    The PDF does not call this unless ``PDF_USE_KALEIDO`` is set. A missing
    browser, a missing library, or Kaleido itself not being installed must not
    raise into report generation.
    """
    try:
        buf = io.BytesIO()
        fig.write_image(buf, format="png", scale=2)
        buf.seek(0)
        if buf.getbuffer().nbytes < 32:
            return None
        img = RLImage(buf)
        img.drawWidth = width_mm * mm
        from PIL import Image as PILImage
        with PILImage.open(buf) as im:
            w, h = im.size
        if w <= 0 or h <= 0:
            return None
        img.drawHeight = img.drawWidth * h / w
        return img
    except Exception:
        return None

def _plot_ymax(values, floor, *, focus="max"):
    """Keep the usual 0–floor scale, and open it only when the data needs more room.

    ``focus="max"`` fits the whole curve (center-to-center distance).
    ``focus="min"`` fits the lowest values (separation factor), so a shallow
    spike does not flatten the screening thresholds.
    """
    finite = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if finite.empty:
        return float(floor)
    if focus == "min":
        low = float(finite.min())
        ceiling = max(float(floor), low * 2.2)
        if ceiling <= float(floor):
            return float(floor)
        return float(math.ceil(ceiling / 5.0) * 5.0)
    peak = float(finite.max())
    if peak <= float(floor) * 0.92:
        return float(floor)
    return float(math.ceil(peak * 1.15 / 10.0) * 10.0)


def _plot_ctc_sf(phase3_details, color_map, metric="ctc"):
    df = phase3_details.copy()
    if metric == "ctc":
        ycol, ylabel, title = "Center Distance (m)", "CtC (m)", "CENTER-TO-CENTER DISTANCE"
        ymin, ymax = 0, _plot_ymax(df["Center Distance (m)"] if "Center Distance (m)" in df.columns else [], 100)
    else:
        ycol, ylabel, title = "Separation Factor", "SF", "SEPARATION FACTOR"
        ymin, ymax = 0, _plot_ymax(df["Separation Factor"] if "Separation Factor" in df.columns else [], 10, focus="min")
    df["New Well MD (m)"] = pd.to_numeric(df["New Well MD (m)"], errors="coerce")
    df[ycol] = pd.to_numeric(df[ycol], errors="coerce")
    df = df.dropna(subset=["New Well MD (m)", ycol])
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for well, g in df.groupby("Offset Well", sort=False):
        g = g.sort_values("New Well MD (m)")
        ax.plot(g["New Well MD (m)"], g[ycol], linewidth=2, color=color_map.get(str(well)), label=str(well))
    if metric == "ctc":
        row = df.loc[df[ycol].idxmin()]
        label = f"Min CtC = {float(row[ycol]):.2f} m"
    else:
        row = df.loc[df[ycol].idxmin()]
        label = f"Min SF = {float(row[ycol]):.2f}"
        ax.axhline(1.0, linestyle="--", linewidth=1.2, color="#d62728", label="SF = 1.0")
        ax.axhline(1.5, linestyle="--", linewidth=1.2, color="#ff7f0e", label="SF = 1.5")
        ax.axhline(3.0, linestyle="--", linewidth=1.2, color="#2ca02c", label="SF = 3.0")
    ax.scatter([row["New Well MD (m)"]], [row[ycol]], s=55, color=color_map.get(str(row["Offset Well"])), zorder=5)
    ax.annotate(label, (row["New Well MD (m)"], row[ycol]), xytext=(8, 8), textcoords="offset points", fontsize=9, fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("New Well MD (m)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(ymin, ymax)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=7, ncol=2, loc="upper center")
    fig.tight_layout()
    return fig


def _plot_ctc_sf_combined(phase3_details, color_map):
    """Create the report CtC and SF plots as one guaranteed side-by-side figure."""
    df = phase3_details.copy()
    df["New Well MD (m)"] = pd.to_numeric(df["New Well MD (m)"], errors="coerce")
    df["Center Distance (m)"] = pd.to_numeric(df["Center Distance (m)"], errors="coerce")
    df["Separation Factor"] = pd.to_numeric(df["Separation Factor"], errors="coerce")
    df = df.dropna(subset=["New Well MD (m)"])

    fig, (ax_ctc, ax_sf) = plt.subplots(2, 1, figsize=(8.0, 9.8))

    for well, g in df.dropna(subset=["Center Distance (m)"]).groupby("Offset Well", sort=False):
        g = g.sort_values("New Well MD (m)")
        color = color_map.get(str(well))
        ax_ctc.plot(g["New Well MD (m)"], g["Center Distance (m)"],
                    linewidth=1.8, color=color, label=str(well))

    ctc_row = df.dropna(subset=["Center Distance (m)"]).loc[
        df.dropna(subset=["Center Distance (m)"])["Center Distance (m)"].idxmin()
    ]
    ctc_color = color_map.get(str(ctc_row["Offset Well"]))
    ax_ctc.scatter([ctc_row["New Well MD (m)"]], [ctc_row["Center Distance (m)"]],
                   s=48, color=ctc_color, zorder=5)
    ax_ctc.annotate(
        f"Min CtC = {float(ctc_row['Center Distance (m)']):.2f} m",
        (ctc_row["New Well MD (m)"], ctc_row["Center Distance (m)"]),
        xytext=(7, 7), textcoords="offset points", fontsize=8.5, fontweight="bold"
    )
    ax_ctc.set_title("CENTER-TO-CENTER DISTANCE", fontweight="bold", fontsize=11)
    ax_ctc.set_xlabel("New Well MD (m)", fontsize=9)
    ax_ctc.set_ylabel("CtC (m)", fontsize=9)
    ax_ctc.set_ylim(0, 100)
    if float(ctc_row["Center Distance (m)"]) > 100:
        ax_ctc.text(
            0.98, 0.92,
            f"Min CtC = {float(ctc_row['Center Distance (m)']):.2f} m\n(above the 100 m scale)",
            transform=ax_ctc.transAxes, ha="right", va="top", fontsize=8, fontweight="bold",
        )
    ax_ctc.grid(True, linestyle=":", alpha=0.6)
    ax_ctc.legend(fontsize=7, ncol=2, loc="upper center")

    for well, g in df.dropna(subset=["Separation Factor"]).groupby("Offset Well", sort=False):
        g = g.sort_values("New Well MD (m)")
        color = color_map.get(str(well))
        ax_sf.plot(g["New Well MD (m)"], g["Separation Factor"],
                   linewidth=1.8, color=color, label=str(well))

    sf_df = df.dropna(subset=["Separation Factor"])
    sf_row = sf_df.loc[sf_df["Separation Factor"].idxmin()]
    sf_color = color_map.get(str(sf_row["Offset Well"]))
    ax_sf.scatter([sf_row["New Well MD (m)"]], [sf_row["Separation Factor"]],
                  s=48, color=sf_color, zorder=5)
    ax_sf.annotate(
        f"Min SF = {float(sf_row['Separation Factor']):.2f}",
        (sf_row["New Well MD (m)"], sf_row["Separation Factor"]),
        xytext=(7, 7), textcoords="offset points", fontsize=8.5, fontweight="bold"
    )
    ax_sf.axhline(1.0, linestyle="--", linewidth=1.1, color="#d62728", label="SF = 1.0")
    ax_sf.axhline(1.5, linestyle="--", linewidth=1.1, color="#ff7f0e", label="SF = 1.5")
    ax_sf.axhline(3.0, linestyle="--", linewidth=1.1, color="#2ca02c", label="SF = 3.0")
    ax_sf.set_title("SEPARATION FACTOR", fontweight="bold", fontsize=11)
    ax_sf.set_xlabel("New Well MD (m)", fontsize=9)
    ax_sf.set_ylabel("SF", fontsize=9)
    ax_sf.set_ylim(0, _plot_ymax(df["Separation Factor"], 10, focus="min"))
    ax_sf.grid(True, linestyle=":", alpha=0.6)
    ax_sf.legend(fontsize=7, ncol=2, loc="upper center")

    fig.tight_layout(h_pad=2.0)
    return fig

def _normalize_screening_status(status):
    text = str(status).strip()
    if "ENVELOPE OVERLAP" in text:
        return "ENVELOPE OVERLAP - MODIFY TRAJECTORY"
    if "CRITICAL" in text:
        return "CRITICAL - CONSIDER TO MODIFY TRAJECTORY"
    if "CLOSE" in text:
        return "CLOSE - REVIEW TRAJECTORY"
    if "PRELIMINARY PASS" in text:
        return "PRELIMINARY PASS"
    return text


def generate_pdf_report(
    project, result, p3_detailed, uncertainty_result, phase3_summary, phase3_details,
    include_survey_attachment=True, design_target=None,
):
    """Build a formal preliminary anti-collision PDF report.

    ``design_target`` is optional. Pass a mapping with ``easting``, ``northing``
    and ``tvdss`` (metres; ``elevation`` is accepted for ``tvdss``), or a
    sequence ``(easting, northing, tvdss)``. The same mapping may be stored on
    ``project["design_target"]``. When it is set, the vertical-view target is
    the minimum-curvature point on the subject survey closest to that location.
    When it is omitted, the target marker stays on the last survey station.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=16*mm, leftMargin=16*mm,
        topMargin=28*mm, bottomMargin=18*mm,
        title="Preliminary Anti-Collision Assessment",
        author=project.get("prepared_by", "Rigsis") or "Rigsis",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontSize=22, leading=27, alignment=TA_CENTER, spaceAfter=10))
    styles.add(ParagraphStyle(name="ReportSub", parent=styles["Normal"], fontSize=11, leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#555555")))
    styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontSize=15, leading=19, spaceBefore=4, spaceAfter=8, textColor=colors.HexColor("#1F1F1F")))
    styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontSize=11, leading=14, spaceBefore=6, spaceAfter=5, textColor=colors.HexColor("#333333")))
    styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontSize=9.5, leading=14, spaceAfter=6))
    styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontSize=7.5, leading=10))
    styles.add(ParagraphStyle(name="TableHeaderWrap", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=5.5, leading=6.5, textColor=colors.white, alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="TableCellWrap", parent=styles["Normal"], fontName="Helvetica", fontSize=5.6, leading=6.7, alignment=TA_CENTER))


    story = []
    generated = datetime.now().strftime("%d %B %Y")
    new_well_name = str(project.get("new_well") or "New Well")
    client = project.get("client") or "—"
    field = project.get("field") or "—"
    location = project.get("location") or "—"
    prepared = project.get("prepared_by") or "Rigsis"
    report_no = project.get("report_number") or "—"
    revision = project.get("revision") or "0"

    critical = phase3_summary.iloc[0]
    offset_wells = ", ".join(dict.fromkeys(phase3_summary["Offset Well"].astype(str).tolist()))

    # Cover: deliberately no header/footer.
    story.append(Spacer(1, 25*mm))
    if REPORT_LOGO and os.path.exists(REPORT_LOGO):
        logo = RLImage(REPORT_LOGO)
        logo.drawWidth = 65*mm
        logo.drawHeight = 65*mm * 915/1531
        story.append(logo)
        story.append(Spacer(1, 12*mm))

    # Use the same 512x512 transparent favicon as a small cover identity mark.
    if FAVICON_PATH and os.path.exists(FAVICON_PATH):
        cover_icon = RLImage(FAVICON_PATH)
        cover_icon.drawWidth = 18*mm
        cover_icon.drawHeight = 18*mm
        story.append(cover_icon)
        story.append(Spacer(1, 10*mm))

    story.append(Paragraph("PRELIMINARY", styles["ReportTitle"]))
    story.append(Paragraph("ANTI-COLLISION ASSESSMENT", styles["ReportTitle"]))
    story.append(Spacer(1, 8*mm))
    story.append(Paragraph(f"<b>New Well:</b> {new_well_name}", styles["ReportSub"]))
    story.append(Paragraph(f"<b>Project / Field:</b> {field}", styles["ReportSub"]))
    story.append(Paragraph(f"<b>Client Name:</b> {client}", styles["ReportSub"]))
    story.append(Paragraph(f"<b>Location:</b> {location}", styles["ReportSub"]))
    story.append(Spacer(1, 25*mm))
    story.append(Paragraph(f"Prepared by: {prepared}", styles["ReportSub"]))
    story.append(Paragraph(f"Report Date: {generated}", styles["ReportSub"]))
    story.append(Paragraph(f"Report No.: {report_no} &nbsp;&nbsp; Revision: {revision}", styles["ReportSub"]))
    story.append(PageBreak())

    # 1. Report Summary — project identity and engineering result in one non-redundant table.
    story.append(Paragraph("1. Report Summary", styles["H1x"]))
    status_summary = _normalize_screening_status(critical["Screening Status"])
    summary_rows = [
        ["Project / Analysis Information", "Value"],
        ["Project / Field Name", field],
        ["Client / Company", client],
        ["Location", location],
        ["Prepared By", prepared],
        ["Report Number", report_no],
        ["Revision", revision],
        ["Assessment Type", "Preliminary Anti-Collision Screening"],
        ["Report Date", generated],
        ["New Well", new_well_name],
        ["Offset Wells", offset_wells],
        ["Critical Offset Well", str(critical["Offset Well"])],
        ["New Well MD", f"{_fmt(critical['New Well MD (m)'])} m"],
        ["Offset Well MD", f"{_fmt(critical['Offset Well MD (m)'])} m"],
        ["Minimum CtC", f"{_fmt(critical['Center Distance (m)'])} m"],
        ["Minimum SF", _fmt(critical["Separation Factor"])],
        ["Screening Status", Paragraph(status_summary, styles["TableCellWrap"])],
    ]
    story.append(_pdf_table(summary_rows, widths=[60*mm, 100*mm], font_size=8.0, status_col=1))
    story.append(Spacer(1, 5*mm))
    story.append(Paragraph(
        f"The preliminary anti-collision screening identified <b>{critical['Offset Well']}</b> as the critical offset well, "
        f"with a minimum center-to-center distance of <b>{_fmt(critical['Center Distance (m)'])} m</b> at approximately "
        f"<b>{_fmt(critical['New Well MD (m)'])} m MD of the subject well</b>. The corresponding minimum separation factor is "
        f"<b>{_fmt(critical['Separation Factor'])}</b>, classified as <b>{status_summary}</b> under the assumed positional uncertainty model.",
        styles["Bodyx"]
    ))
    story.append(Paragraph(
        "This document is a preliminary engineering screening and does not replace the detailed anti-collision analysis and operational acceptance performed by the directional drilling service provider.",
        styles["Bodyx"]
    ))

    # 2. New Well Trajectory
    story.append(PageBreak())
    story.append(Paragraph("2. New Well Trajectory", styles["H1x"]))
    design_target = parse_design_target(
        design_target if design_target is not None else project.get("design_target")
    )
    target_point = nearest_survey_point(p3_detailed, design_target) if design_target else None
    if not p3_detailed.empty:
        last = p3_detailed.iloc[-1]
        if design_target is not None:
            target_northing = design_target["northing"]
            target_easting = design_target["easting"]
            target_tvdss = design_target["tvdss"]
        else:
            target_northing = project.get("target_n", "—")
            target_easting = project.get("target_e", "—")
            target_tvdss = project.get("target_depth", "—")
        traj = [
            ["Parameter", "Value"],
            ["Surface Northing", f"{_fmt(p3_detailed['Northing'].iloc[0])} m"],
            ["Surface Easting", f"{_fmt(p3_detailed['Easting'].iloc[0])} m"],
            ["Ground Level", f"{_fmt(project.get('ground_level', '—'))} mASL"],
            ["Rig Elevation", f"{_fmt(project.get('rig_elevation', '—'))} m"],
            ["RKB Elevation", f"{_fmt(project.get('rkb_elevation', '—'))} mASL"],
            ["Target Northing", f"{_fmt(target_northing)} m"],
            ["Target Easting", f"{_fmt(target_easting)} m"],
            ["Target Depth / TVDSS", f"{_fmt(target_tvdss)} mASL"],
            ["Final MD", f"{_fmt(last['MD'])} m"],
            ["Final TVD", f"{_fmt(last['TVD'])} m"],
            ["Total Displacement", f"{_fmt(last['Displacement'])} m"],
            ["Final Inclination", f"{_fmt(last['Inclination'])}°"],
            ["Final Azimuth", f"{_fmt(last['Azimuth'])}°"],
        ]
        traj.insert(1, ["Subject Well Name", new_well_name])
        if project.get("dor") not in (None, "", "—"):
            traj.append(["Drop rate (DOR)", f"{_fmt(project.get('dor'))} deg/30m"])
        if project.get("final_inc") not in (None, "", "—"):
            traj.append(["Final inclination", f"{_fmt(project.get('final_inc'))}°"])
        if project.get("nudge"):
            traj.append(["Nudging", str(project["nudge"])])
        story.append(_pdf_table(traj, widths=[65*mm, 85*mm], font_size=8))
        story.append(Spacer(1, 4*mm))
        markers = _markers_with_target(
            _trajectory_key_points(p3_detailed, project.get("design_markers")),
            target_point,
        )
        chart = _plot_new_well(
            p3_detailed, markers, subject_name=new_well_name, target_point=target_point,
        )
        # The chart uses the rest of this page, so the summary starts on the next one.
        story.append(_FillRemainingImage(_figure_png(chart), max_width=178*mm, min_height=115*mm))
        story.append(Paragraph("Well Survey Summary", styles["H2x"]))
        summary_header = ["Point", "MD", "Inc", "Azimuth", "TVD", "Northing", "Easting", "Displacement", "BUR"]
        summary_rows = [summary_header]
        for marker in markers:
            summary_rows.append([
                marker["name"],
                _fmt(marker["md"]),
                _fmt(marker["inc"]),
                _fmt(marker["azimuth"]),
                _fmt(marker["tvd"]),
                _fmt(marker["northing"]),
                _fmt(marker["easting"]),
                _fmt(marker["displacement"]),
                _fmt(marker["bur"]),
            ])
        story.append(_pdf_table(
            summary_rows,
            widths=[28*mm, 16*mm, 14*mm, 16*mm, 16*mm, 24*mm, 22*mm, 24*mm, 16*mm],
            font_size=7,
        ))

    # 3. New Well vs Offset Wells
    story.append(PageBreak())
    story.append(Paragraph("3. New Well vs Offset Wells", styles["H1x"]))
    if not result.empty and not p3_detailed.empty:
        surface_e = float(p3_detailed["Easting"].iloc[0])
        surface_n = float(p3_detailed["Northing"].iloc[0])
        target_e = float(project.get("target_e", p3_detailed["Easting"].iloc[-1]))
        target_n = float(project.get("target_n", p3_detailed["Northing"].iloc[-1]))
        cmap = build_well_color_map(result)
        story.append(_figure_to_rl(
            _plot_plan_new_vs_offset(
                result, p3_detailed, cmap, surface_e, surface_n, target_e, target_n, new_well_name,
            ),
            width_mm=165,
        ))

    # 4. Positional Uncertainty Assumption
    story.append(PageBreak())
    story.append(Paragraph("4. Positional Uncertainty Assumption", styles["H1x"]))
    story.append(Paragraph(
        "The screening uses a linear positional uncertainty rate expressed in metres per 1,000 m measured depth. The input values are treated as positional dimensions for the error ellipse and are not angular survey errors.",
        styles["Bodyx"]
    ))
    unc = [
        ["Well Type", "Azimuth Error Rate", "Inclination Error Rate"],
        ["Offset Wells", f"{_fmt(project.get('offset_rate_azi', 15.0))} m / 1000 m MD", f"{_fmt(project.get('offset_rate_inc', 10.0))} m / 1000 m MD"],
        ["New Well", f"{_fmt(project.get('new_rate_azi', 15.0))} m / 1000 m MD", f"{_fmt(project.get('new_rate_inc', 10.0))} m / 1000 m MD"],
    ]
    story.append(_pdf_table(unc, widths=[55*mm, 55*mm, 55*mm], font_size=8.5))
    story.append(Spacer(1, 4*mm))
    story.append(Paragraph(
        "The uncertainty envelope is evaluated on common absolute TVDSS planes at 5 m intervals, beginning 25 m below the highest well surface elevation. Each well contributes only where it physically exists at the common plane.",
        styles["Bodyx"]
    ))

    # 5. Methodology
    story.append(Paragraph("5. Anti-Collision Methodology", styles["H1x"]))
    steps = [
        "Generate common absolute TVDSS check planes at 5 m intervals.",
        "Interpolate the New Well and each Offset Well onto the same check planes.",
        "Calculate positional uncertainty from the specified error rate and MD.",
        "Construct the local positional-error ellipse normal to the local wellbore tangent.",
        "Calculate center-to-center distance (CtC) at each common plane.",
        "Project the uncertainty ellipse in the direction of the other well and calculate the combined error radius.",
        "Calculate Separation Factor as CtC divided by the combined directional uncertainty radius.",
        "Identify the minimum SF for each offset well and the overall critical case.",
    ]
    for i, step in enumerate(steps, 1):
        story.append(Paragraph(f"{i}. {step}", styles["Bodyx"]))
    story.append(Paragraph(
        "Screening interpretation used by the prototype: SF < 1.0 = ENVELOPE OVERLAP - MODIFY TRAJECTORY; 1.0 ≤ SF < 1.5 = CRITICAL - CONSIDER TO MODIFY TRAJECTORY; 1.5 ≤ SF < 3.0 = CLOSE - REVIEW TRAJECTORY; SF ≥ 3.0 = PRELIMINARY PASS. These thresholds are screening indicators only.",
        styles["Bodyx"]
    ))

    # 6. Preliminary Anti-Collision Results
    story.append(PageBreak())
    story.append(Paragraph("6. Preliminary Anti-Collision Results", styles["H1x"]))
    if not uncertainty_result.empty:
        cmap = build_well_color_map(uncertainty_result[uncertainty_result["Well"].astype(str).str.strip().str.lower() != "new well"])
        new_ref = uncertainty_result[uncertainty_result["Well"].astype(str).str.strip().str.lower() == "new well"]
        surface_e = float(new_ref.iloc[0]["X"]); surface_n = float(new_ref.iloc[0]["Y"]); surface_z = float(new_ref.iloc[0]["Z"])
        crit_well = str(critical["Offset Well"])
        crit_z = float(critical["TVDSS (m)"])

        def _interp_xyz(df, z_value):
            work = df.sort_values("Z")
            z = work["Z"].astype(float).to_numpy()
            if len(z) == 0:
                return (np.nan, np.nan, np.nan)
            x = float(np.interp(z_value, z, work["X"].astype(float).to_numpy()))
            y = float(np.interp(z_value, z, work["Y"].astype(float).to_numpy()))
            return x, y, float(z_value)

        new_x, new_y, new_z = _interp_xyz(new_ref, crit_z)
        off_ref = uncertainty_result[uncertainty_result["Well"].astype(str) == crit_well]
        off_x, off_y, off_z = _interp_xyz(off_ref, crit_z)
        critical_full = critical.to_dict()
        critical_full.update({"New X": new_x, "Offset X": off_x, "New Y": new_y, "Offset Y": off_y, "New Z": new_z, "Offset Z": off_z})
        if all(np.isfinite(float(critical_full.get(k, np.nan))) for k in ["New X","Offset X","New Y","Offset Y","New Z","Offset Z"]):
            # Only the error-envelope 3D view. Matplotlib is the default so the
            # report does not need Chrome. Kaleido is used only when
            # PDF_USE_KALEIDO=1 and the export actually succeeds.
            show_rings = True
            try:
                show_rings = bool(st.session_state.get("show_error_ellipse_rings", True))
            except Exception:
                show_rings = True
            envelope = _plot_matplotlib_3d_error_envelope(
                uncertainty_result, critical_full, crit_well, cmap,
                surface_e, surface_n, surface_z, show_rings=show_rings,
            )
            envelope_image = _figure_to_rl(envelope, width_mm=165)
            if os.environ.get("PDF_USE_KALEIDO", "").strip().lower() in {"1", "true", "yes"}:
                try:
                    plotly_3d = _plot_plotly_3d_anti_collision(
                        uncertainty_result, critical_full, crit_well, cmap,
                        surface_e, surface_n, surface_z, show_rings=show_rings,
                    )
                    kaleido_image = _plotly_figure_to_rl(plotly_3d, width_mm=165)
                    if kaleido_image is not None:
                        envelope_image = kaleido_image
                except Exception:
                    pass
            story.append(envelope_image)

    # 7. CtC & SF Results
    story.append(PageBreak())
    story.append(Paragraph("7. CtC & SF Results", styles["H1x"]))
    cmap = build_well_color_map(result)
    chart_img = _figure_to_rl(_plot_ctc_sf_combined(phase3_details, cmap), width_mm=172)
    story.append(chart_img)

    # 8. Detailed Screening Results
    story.append(PageBreak())
    story.append(Paragraph("8. Detailed Screening Results", styles["H1x"]))
    detail_cols = [
        "Offset Well", "TVDSS (m)", "New Well MD (m)", "Offset Well MD (m)", "Center Distance (m)",
        "New Well Error Radius (m)", "Offset Well Error Radius (m)", "Separation Factor", "Screening Status"
    ]
    d = phase3_summary[detail_cols].copy()
    header_map = {
        "Offset Well": "Offset Well",
        "TVDSS (m)": "TVDSS (m)",
        "New Well MD (m)": "New Well MD (m)",
        "Offset Well MD (m)": "Offset Well MD (m)",
        "Center Distance (m)": "Center-to-Center Distance (m)",
        "New Well Error Radius (m)": "New Well Error Radius (m)",
        "Offset Well Error Radius (m)": "Offset Well Error Radius (m)",
        "Separation Factor": "Separation Factor",
        "Screening Status": "Screening Status",
    }
    data = [[header_map[c] for c in detail_cols]]
    for _, r in d.iterrows():
        status = _normalize_screening_status(r["Screening Status"])
        data.append([
            str(r["Offset Well"]), _fmt(r["TVDSS (m)"]), _fmt(r["New Well MD (m)"]), _fmt(r["Offset Well MD (m)"]),
            _fmt(r["Center Distance (m)"]), _fmt(r["New Well Error Radius (m)"]), _fmt(r["Offset Well Error Radius (m)"]),
            _fmt(r["Separation Factor"]), Paragraph(status, styles["TableCellWrap"])
        ])
    story.append(_pdf_table(data, widths=[23*mm, 14*mm, 17*mm, 18*mm, 17*mm, 19*mm, 19*mm, 13*mm, 25*mm], font_size=5.8, status_col=8))

    # 9. Critical Separation Location & Conclusion
    story.append(Paragraph("9. Critical Separation Location & Conclusion", styles["H1x"]))
    status_display = _normalize_screening_status(critical["Screening Status"])
    story.append(_pdf_table([
        ["Parameter", "Value"],
        ["Critical Offset Well", str(critical["Offset Well"])],
        ["TVDSS", f"{_fmt(critical['TVDSS (m)'])} m"],
        ["New Well MD", f"{_fmt(critical['New Well MD (m)'])} m"],
        ["Offset Well MD", f"{_fmt(critical['Offset Well MD (m)'])} m"],
        ["Center-to-Center Distance", f"{_fmt(critical['Center Distance (m)'])} m"],
        ["Minimum Separation Factor", _fmt(critical["Separation Factor"])],
        ["Screening Status", status_display],
    ], widths=[65*mm, 85*mm], font_size=8.5, status_col=1))
    story.append(Spacer(1, 4*mm))
    story.append(Paragraph(
        f"The preliminary anti-collision screening identifies <b>{critical['Offset Well']}</b> as the critical offset well. The minimum CtC is <b>{_fmt(critical['Center Distance (m)'])} m</b> at approximately <b>{_fmt(critical['New Well MD (m)'])} m MD of the subject well</b>, with a minimum SF of <b>{_fmt(critical['Separation Factor'])}</b> under the stated positional uncertainty assumptions.",
        styles["Bodyx"]
    ))
    story.append(Paragraph(
        "This result is a preliminary screening indicator only. Final anti-collision verification, survey error modelling and operational acceptance shall be detailed by directional drilling contractor in further drilling phase.",
        styles["Bodyx"]
    ))

    # 10. Attachment — detailed survey data.
    if include_survey_attachment:
        story.append(PageBreak())
        story.append(Paragraph("10. Attachment — Detailed Survey Data", styles["H1x"]))
        story.append(Paragraph(
            "The following survey tables are provided as supporting attachment data for review when detailed survey information is required.",
            styles["Bodyx"]
        ))
        if not p3_detailed.empty:
            story.append(Paragraph("Attachment A — New Well Detailed Survey", styles["H2x"]))
            survey_attach = p3_detailed.copy()
            bur_values = _consecutive_bur(survey_attach)
            if "BUR" in survey_attach.columns:
                existing = pd.to_numeric(survey_attach["BUR"], errors="coerce")
                if existing.notna().any():
                    bur_values = np.array(existing.fillna(0.0), dtype=float, copy=True)
                    bur_values[0] = 0.0
            elif "DLS" in survey_attach.columns:
                existing = pd.to_numeric(survey_attach["DLS"], errors="coerce")
                if existing.notna().any():
                    bur_values = np.array(existing.fillna(0.0), dtype=float, copy=True)
                    bur_values[0] = 0.0
            survey_attach["BUR"] = bur_values
            cols = [c for c in ["MD", "TVD", "TVDSS", "Inclination", "Azimuth", "N+", "E+", "Northing", "Easting", "Displacement", "BUR", "DLS"] if c in survey_attach.columns]
            if "Displacement" in cols and "BUR" in cols:
                cols.remove("BUR")
                cols.insert(cols.index("Displacement") + 1, "BUR")
            head = cols
            rows = [head]
            for _, r in survey_attach[cols].iterrows():
                rows.append([_fmt(r[c]) if isinstance(r[c], (int, float, np.integer, np.floating)) else str(r[c]) for c in cols])
            usable = 174 * mm
            weights = {
                "MD": 13, "TVD": 13, "TVDSS": 14, "Inclination": 16, "Azimuth": 14,
                "N+": 11, "E+": 11, "Northing": 18, "Easting": 16, "Displacement": 18,
                "BUR": 12, "DLS": 12,
            }
            raw = [weights.get(c, 14) for c in cols]
            widths = [usable * w / sum(raw) for w in raw]
            story.append(_pdf_table(rows, widths=widths, font_size=5.0, tight=True))

        if not result.empty:
            story.append(Spacer(1, 5*mm))
            story.append(Paragraph("Attachment B — Offset Wells Detailed Survey", styles["H2x"]))
            cols = [c for c in ["Well", "MD", "TVD", "TVDSS", "Inclination", "Azimuth", "X", "Y", "Z", "DLS"] if c in result.columns]
            head = [Paragraph(c.replace(" ", "<br/>") if c in ["Inclination", "Azimuth"] else c, styles["TableHeaderWrap"]) for c in cols]
            rows = [head]
            for _, r in result[cols].iterrows():
                rows.append([_fmt(r[c]) if isinstance(r[c], (int,float,np.integer,np.floating)) else str(r[c]) for c in cols])
            widths = [18*mm] + [15*mm] * (len(cols)-1)
            story.append(_pdf_table(rows, widths=widths, font_size=5.0, tight=True))

    def _draw_header_footer(canvas, page_count):
        if canvas._pageNumber == 1:
            return
        w, h = A4
        canvas.saveState()
        canvas.setFont("Helvetica-Bold", 9)
        canvas.setFillColor(colors.HexColor("#222222"))
        canvas.drawString(16*mm, h - 15*mm, "Preliminary Anti Collision Assessment")
        if REPORT_LOGO and os.path.exists(REPORT_LOGO):
            canvas.drawImage(REPORT_LOGO, w - 33.5*mm, h - 18.5*mm, width=15.75*mm, height=15.75*mm*915/1531, preserveAspectRatio=True, mask="auto")
        canvas.setStrokeColor(colors.HexColor("#B8B8B8")); canvas.setLineWidth(0.5)
        canvas.line(16*mm, h - 22*mm, w - 16*mm, h - 22*mm)
        canvas.setFont("Helvetica", 7.5); canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(16*mm, 9*mm, f"Subject Well: {new_well_name}")
        canvas.drawCentredString(w / 2.0, 9*mm, str(field))
        canvas.drawRightString(w - 16*mm, 9*mm, f"Page {canvas._pageNumber} of {page_count}")
        canvas.restoreState()

    from reportlab.pdfgen import canvas as pdfcanvas
    class NumberedCanvas(pdfcanvas.Canvas):
        def __init__(self, *args, **kwargs):
            pdfcanvas.Canvas.__init__(self, *args, **kwargs)
            self._saved_page_states = []
        def showPage(self):
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()
        def save(self):
            num_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                _draw_header_footer(self, num_pages)
                pdfcanvas.Canvas.showPage(self)
            pdfcanvas.Canvas.save(self)

    doc.build(story, canvasmaker=NumberedCanvas)
    buffer.seek(0)
    return buffer.getvalue()

# Shared well colors used consistently across trajectory, 3D, CtC, and SF plots.
WELL_PALETTE = [
    "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
    "#e377c2", "#17becf", "#bcbd22", "#7f7f7f", "#d62728",
]

def build_well_color_map(df):
    wells = list(dict.fromkeys(df["Well"].astype(str).tolist()))
    return {well: WELL_PALETTE[i % len(WELL_PALETTE)] for i, well in enumerate(wells)}


def make_trajectory_geom(surface_n, surface_e, surface_z, target_n, target_e, target_z):
    """Surface and target coordinates used by the Phase 2 plots."""
    delta_n = float(target_n) - float(surface_n)
    delta_e = float(target_e) - float(surface_e)
    return {
        "surface_n": float(surface_n),
        "surface_e": float(surface_e),
        "surface_z": float(surface_z),
        "target_n": float(target_n),
        "target_e": float(target_e),
        "target_z": float(target_z),
        "delta_n": delta_n,
        "delta_e": delta_e,
        "hd": float(math.hypot(delta_n, delta_e)),
        "target_tvd": float(surface_z) - float(target_z),
    }


def clear_downstream_results():
    """Drop anti-collision output so it cannot be shown against a replaced trajectory."""
    for key in (
        "uncertainty_result",
        "phase3_summary",
        "phase3_details",
        "phase4_summary",
        "phase4_details",
        "pdf_report_bytes",
    ):
        st.session_state.pop(key, None)


def clear_analysis_state():
    """Drop calculated wells and every result that depends on them."""
    for key in (
        "wells",
        "result",
        "p3_summary",
        "p3_detailed",
        "p3_info",
        "p3_inputs",
        "p3_geom",
        "p3_source",
        "p3_nudge",
        "analysis_subject",
        "analysis_offsets",
        "offset_default_for",
        "offset_visible_selection",
        "offset_options_rendered",
        "offset_search",
        "analysis_signature",
        "show_well_editor",
        "_edit_bound",
        "staged_header",
        "staged_survey",
        "staged_design",
        "loaded_excel_id",
        "saved_phase3",
    ):
        st.session_state.pop(key, None)
    clear_downstream_results()


WORK_DEFAULTS = {
    "p3_traj_source": "J-Type design",
    "p3_surface_n": 9203850.00,
    "p3_surface_e": 376917.00,
    "p3_ground": 1923.00,
    "p3_rig": 0.00,
    "p3_target_n": 9204720.02,
    "p3_target_e": 377526.19,
    "p3_target_z": -801.00,
    "p3_method": "KOP + Inclination",
    "p3_kop_1": 700.0,
    "p3_inc_1": 30.0,
    "p3_kop_2": 700.0,
    "p3_bur_2": 2.0,
    "p3_inc_3": 30.0,
    "p3_bur_3": 2.0,
    "p3_enable_nudge": False,
    "p3_nudge_start": 200.0,
    "p3_nudge_azimuth": 35.0,
    "p3_nudge_inc": 8.0,
    "p3_nudge_bur": 2.0,
    "p3_td_mode": "Automatic Standdown Depth (Nearest 30m Multiple after Target Depth)",
    "p3_custom_td": 3030.0,
    "p3_design_well": "",
    "offset_rate_azi": 15.0,
    "offset_rate_inc": 10.0,
    "new_rate_azi": 15.0,
    "new_rate_inc": 10.0,
    "project_field": "KKI Make-up Well Patuha 2026",
    "project_client": "Geo Dipa Energi",
    "project_location": "Patuha, West Java",
    "project_prepared": "Rigsis Drilling Team",
    "project_new_well": "PTH-V-7D",
    "project_report_no": "1",
    "project_revision": "0",
    "include_survey_attachment": True,
}


def remembered_number(label, key, default, **kwargs):
    """Number input whose value can be restored from a saved session."""
    if key not in st.session_state:
        st.session_state[key] = default
    return st.number_input(label, key=key, **kwargs)


def remembered_radio(label, options, key, default, **kwargs):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.radio(label, options, key=key, **kwargs)


def remembered_checkbox(label, key, default=False, **kwargs):
    if key not in st.session_state:
        st.session_state[key] = bool(default)
    return st.checkbox(label, key=key, **kwargs)


def remembered_text(label, key, default="", **kwargs):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.text_input(label, key=key, **kwargs)


def _editor_default(spec):
    """Fill missing design numbers so the editor widgets always have a value."""
    filled = dict(spec)
    defaults = {
        "kop": 700.0,
        "inc": 30.0,
        "bur": 2.0,
        "dor": 2.0,
        "final_inc": 0.0,
        "custom_td": 3000.0,
        "nudge_start": 200.0,
        "nudge_azi": 35.0,
        "nudge_inc": 8.0,
        "nudge_bur": 2.0,
        "rig": 0.0,
    }
    for key, value in defaults.items():
        if filled.get(key) is None:
            filled[key] = value
    if filled.get("td_mode") not in ("Automatic", "Custom"):
        filled["td_mode"] = "Automatic"
    if filled.get("profile") not in ("J-Type", "S-Type"):
        filled["profile"] = "J-Type"
    if filled.get("method") not in ("KOP + Inclination", "KOP + BUR", "Inclination + BUR"):
        filled["method"] = "KOP + Inclination"
    filled["nudge"] = bool(filled.get("nudge"))
    return filled


def _bind_editor(record):
    spec = _editor_default(record.get("design") or multiwell.infer_design(record))
    for key, value in spec.items():
        st.session_state[f"ed_{key}"] = value
    st.session_state["_edit_bound"] = record["name"]


def _editor_spec():
    profile = st.session_state["ed_profile"]
    method = st.session_state["ed_method"]
    return {
        "profile": profile,
        "surface_n": float(st.session_state["ed_surface_n"]),
        "surface_e": float(st.session_state["ed_surface_e"]),
        "ground": float(st.session_state["ed_ground"]),
        "rig": float(st.session_state["ed_rig"]),
        "target_n": float(st.session_state["ed_target_n"]),
        "target_e": float(st.session_state["ed_target_e"]),
        "target_z": float(st.session_state["ed_target_z"]),
        "method": method,
        "kop": None if method == "Inclination + BUR" else float(st.session_state["ed_kop"]),
        "inc": None if method == "KOP + BUR" else float(st.session_state["ed_inc"]),
        "bur": None if method == "KOP + Inclination" else float(st.session_state["ed_bur"]),
        "dor": float(st.session_state["ed_dor"]) if profile == "S-Type" else None,
        "final_inc": float(st.session_state["ed_final_inc"]) if profile == "S-Type" else None,
        "nudge": bool(st.session_state["ed_nudge"]),
        "nudge_start": float(st.session_state["ed_nudge_start"]),
        "nudge_azi": float(st.session_state["ed_nudge_azi"]),
        "nudge_inc": float(st.session_state["ed_nudge_inc"]),
        "nudge_bur": float(st.session_state["ed_nudge_bur"]),
        "td_mode": st.session_state["ed_td_mode"],
        "custom_td": float(st.session_state["ed_custom_td"]) if st.session_state["ed_td_mode"] == "Custom" else None,
    }


def p3_excel_bytes(summary, detailed, inputs):
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        pd.DataFrame(list(inputs.items()), columns=["Input", "Value"]).to_excel(
            writer, sheet_name="Design Inputs", index=False
        )
        summary.to_excel(writer, sheet_name="Summary", index=False)
        detailed.to_excel(writer, sheet_name="Detailed Survey", index=False)
    return bio.getvalue()


def build_saved_work():
    """Serialize the multi-well session. Version 1 files can still be loaded."""
    inputs = {
        key: multiwell._plain_json(st.session_state.get(key, default))
        for key, default in WORK_DEFAULTS.items()
    }
    wells = st.session_state.get("wells") or {}
    return multiwell.wells_to_document(
        wells,
        inputs,
        st.session_state.get("analysis_subject"),
        st.session_state.get("analysis_offsets") or [],
        "phase3_summary" in st.session_state,
    )


def apply_saved_work(document):
    """Restore a version 2 multi-well file, or a version 1 single-well file."""
    wells, inputs, subject, offsets, phase3, warning = multiwell.document_to_state(document)
    for key, default in WORK_DEFAULTS.items():
        if key in inputs:
            st.session_state[key] = inputs[key]
        else:
            st.session_state[key] = default
    st.session_state["wells"] = wells
    st.session_state["analysis_subject"] = subject
    st.session_state["analysis_offsets"] = list(offsets)
    st.session_state["offset_default_for"] = subject
    st.session_state.pop("offset_visible_selection", None)
    st.session_state.pop("offset_options_rendered", None)
    st.session_state.pop("offset_search", None)
    st.session_state["saved_phase3"] = bool(phase3)
    st.session_state["restore_warning"] = warning
    st.session_state["work_restored"] = True
    st.session_state["entry_mode"] = "new"
    st.session_state["analysis_signature"] = None
    st.session_state["_edit_bound"] = None
    clear_downstream_results()


def run_phase3_screening(offset_rate_azi, offset_rate_inc, new_rate_azi, new_rate_inc):
    """Screen the selected subject well against the chosen offset wells."""
    if "p3_detailed" not in st.session_state:
        raise ValueError("Calculate the wells and choose a subject well first.")
    offset_df = st.session_state.get("result")
    if offset_df is None or offset_df.empty:
        raise ValueError("Choose at least one offset well.")
    new_df = st.session_state["p3_detailed"].copy()
    new_df["Well"] = "New Well"
    new_df["X"] = new_df["Easting"].astype(float)
    new_df["Y"] = new_df["Northing"].astype(float)
    new_df["Z"] = new_df["TVDSS"].astype(float)
    new_df["Inclination"] = new_df["Inclination"].astype(float)
    new_df["Azimuth"] = new_df["Azimuth"].astype(float)
    new_df["TVD"] = new_df["TVD"].astype(float)
    new_df["DLS"] = new_df["BUR"] if "BUR" in new_df.columns else new_df.get("DLS", 0.0)
    combined_df = pd.concat(
        [
            offset_df,
            new_df[[
                "Well", "MD", "Inclination", "Azimuth", "TVD",
                "X", "Y", "Z", "DLS",
            ]],
        ],
        ignore_index=True,
        sort=False,
    )
    uncertainty_result = add_depth_dependent_uncertainty(
        combined_df,
        error_params={
            "offset": (float(offset_rate_azi), float(offset_rate_inc)),
            "new": (float(new_rate_azi), float(new_rate_inc)),
        },
    )
    subject = st.session_state.get("analysis_subject") or "subject well"
    phase3_summary, phase3_details = preliminary_anti_collision(
        uncertainty_result[
            uncertainty_result["Well"].astype(str).str.strip().str.lower() == "new well"
        ].copy(),
        uncertainty_result[
            uncertainty_result["Well"].astype(str).str.strip().str.lower() != "new well"
        ].copy(),
        interval_z=5.0,
        start_offset=25.0,
    )
    if phase3_summary.empty:
        raise ValueError(
            f"No {subject} vs offset pair can be screened on a shared TVDSS range."
        )
    st.session_state["uncertainty_result"] = uncertainty_result
    st.session_state["phase3_summary"] = phase3_summary
    st.session_state["phase3_details"] = phase3_details
    st.session_state["show_well_editor"] = True


def publish_selection(wells, subject, offsets):
    """Point the existing trajectory and anti-collision views at the chosen wells."""
    record = wells[subject]
    st.session_state["p3_summary"] = record["summary"]
    st.session_state["p3_detailed"] = record["detailed"]
    st.session_state["p3_info"] = record["info"]
    st.session_state["p3_inputs"] = record["inputs"]
    st.session_state["p3_geom"] = record["geom"]
    st.session_state["p3_source"] = record.get("p3_source") or "Excel upload"
    st.session_state["p3_nudge"] = record.get("nudge")
    st.session_state["p3_traj_source"] = "Multi-well"
    if offsets:
        st.session_state["result"] = multiwell.concat_trajectories(wells, offsets)
    else:
        st.session_state.pop("result", None)
    linked = st.session_state.get("project_new_well_linked")
    current = st.session_state.get("project_new_well", "")
    if current in ("", None, linked, "PTH-V-7D"):
        st.session_state["project_new_well"] = subject
    st.session_state["project_new_well_linked"] = subject


def render_all_wells_overview(wells):
    """Plan, 3D and summary for every uploaded well, using the current version of each."""
    result = multiwell.concat_trajectories(wells, list(wells))
    st.subheader("Calculated trajectories")
    st.dataframe(
        result[["Well", "MD", "Inclination", "Azimuth", "TVD", "X", "Y", "Z", "DLS"]],
        width="stretch",
        hide_index=True,
    )
    well_color_map = build_well_color_map(result)
    st.subheader("Plan view — all wells")
    fig_plan = go.Figure()
    for well, df in result.groupby("Well", sort=False):
        fig_plan.add_trace(go.Scatter(
            x=df["X"], y=df["Y"], mode="lines+markers", name=str(well),
            marker=dict(size=2),
            line=dict(width=3, color=well_color_map.get(str(well))),
            hovertemplate=(
                f"<b>{well}</b><br>MD=%{{customdata[0]:.1f}} m<br>"
                "TVD=%{customdata[1]:.1f} m<br>X=%{x:.1f} m<br>Y=%{y:.1f} m<extra></extra>"
            ),
            customdata=df[["MD", "TVD"]].values,
        ))
    fig_plan.update_layout(xaxis_title="X / Easting", yaxis_title="Y / Northing", yaxis_scaleanchor="x", height=600)
    st.plotly_chart(fig_plan, width="stretch")

    st.subheader("3D view — all wells")
    fig3d = go.Figure()
    for well, df in result.groupby("Well", sort=False):
        fig3d.add_trace(go.Scatter3d(
            x=df["X"], y=df["Y"], z=df["Z"], mode="lines+markers", name=str(well),
            marker=dict(size=2),
            line=dict(width=4, color=well_color_map.get(str(well))),
            hovertemplate=(
                f"<b>{well}</b><br>MD=%{{customdata[0]:.1f}} m<br>TVD=%{{customdata[1]:.1f}} m<br>"
                "X=%{x:.1f} m<br>Y=%{y:.1f} m<br>Z=%{z:.1f} m<extra></extra>"
            ),
            customdata=df[["MD", "TVD"]].values,
        ))
    fig3d.update_layout(
        height=700,
        scene=dict(xaxis_title="X / Easting", yaxis_title="Y / Northing", zaxis_title="Z / Elevation", aspectmode="data"),
    )
    st.plotly_chart(fig3d, width="stretch")

    summary_rows = [multiwell._summary_row(wells[name]) for name in wells]
    st.subheader("Well summary")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
    st.download_button(
        "Download surveys for all wells",
        data=multiwell.export_workbook(wells),
        file_name="all_wells_surveys.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="download_all_surveys",
        help="Well_Header and Survey, plus a Summary sheet for review. "
             "Edited wells use their updated trajectory. "
             "The file can be uploaded again in step 1.",
    )


def render_subject_well_summary(record):
    """TD and maximum inclination for the selected subject well."""
    st.markdown("**Well Summary**")
    summary = multiwell.trajectory_well_summary(record)
    if summary is None:
        st.caption("No calculated trajectory is available for this well.")
        return
    td = f"{summary['td_md']:,.2f} m MD"
    if summary["td_tvd"] is not None:
        td += f", {summary['td_tvd']:,.2f} m TVD"
    st.write(f"TD: {td}")
    if summary["max_inclination"] is None:
        st.write("Maximum inclination: not available")
    else:
        st.write(
            f"Maximum inclination: {summary['max_inclination']:,.2f}° "
            f"at {summary['max_inclination_md']:,.2f} m MD"
        )


def render_well_editor(wells):
    """Edit surface, target and design parameters for one well, then store the new trajectory."""
    st.header("Edit a well")
    st.caption(
        "Pick any uploaded well. Surface and target coordinates are filled from that well, "
        "together with the J-type, S-type and nudge design parameters. "
        "Recalculate stores an updated version of that well. "
        "Run anti-collision again to screen the updated trajectory."
    )
    names = list(wells)
    if st.session_state.get("edit_well_name") not in names:
        st.session_state["edit_well_name"] = names[0]
    edit_name = st.selectbox("Well to edit", names, key="edit_well_name")
    record = wells[edit_name]
    if st.session_state.get("_edit_bound") != edit_name:
        _bind_editor(record)
    version = "Updated trajectory" if record.get("updated") else (
        "Design" if record.get("source") == "design" else "Uploaded survey"
    )
    st.caption(f"Current version: {version}.")
    notice = st.session_state.pop("edit_notice", None)
    if notice:
        st.success(notice)

    st.subheader("Surface point")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.number_input("Northing (m)", key="ed_surface_n", format="%.2f")
    with c2:
        st.number_input("Easting (m)", key="ed_surface_e", format="%.2f")
    with c3:
        st.number_input("Ground Level (mASL)", key="ed_ground", format="%.2f")
    with c4:
        st.number_input("Rig Elevation (m)", key="ed_rig", format="%.2f")
    rkb = float(st.session_state["ed_ground"]) + float(st.session_state["ed_rig"])
    st.write(f"**RKB Elevation, mASL:** {rkb:,.2f}")

    st.subheader("Subsurface target")
    t1, t2, t3 = st.columns(3)
    with t1:
        st.number_input("Target Northing (m)", key="ed_target_n", format="%.2f")
    with t2:
        st.number_input("Target Easting (m)", key="ed_target_e", format="%.2f")
    with t3:
        st.number_input("Target Depth (mASL)", key="ed_target_z", format="%.2f")

    st.subheader("Design parameters")
    st.radio("Profile", ["J-Type", "S-Type"], key="ed_profile", horizontal=True)
    nudge_on = st.checkbox("Enable nudging", key="ed_nudge")
    if nudge_on:
        st.caption(
            "Drill vertical from surface to the nudge start depth, then build at the nudge BUR "
            "toward the nudge azimuth until the nudge inclination is reached. "
            "Hold that attitude if the main-design KOP is deeper. "
            "The main design then builds on to the target. Its KOP must be below the end of the nudge."
        )
        n1, n2, n3, n4 = st.columns(4)
        with n1:
            st.number_input("Nudge start depth (m MD)", key="ed_nudge_start", min_value=0.0, step=10.0, format="%.2f")
        with n2:
            st.number_input("Nudge azimuth (deg)", key="ed_nudge_azi", min_value=0.0, max_value=360.0, step=1.0, format="%.2f")
        with n3:
            st.number_input("Nudge inclination (deg)", key="ed_nudge_inc", min_value=0.1, max_value=89.0, step=0.5, format="%.2f")
        with n4:
            st.number_input("Nudge BUR (deg/30m)", key="ed_nudge_bur", min_value=0.1, step=0.1, format="%.2f")

    st.markdown("**Main design**")
    method = st.radio(
        "Calculation Method",
        ["KOP + Inclination", "KOP + BUR", "Inclination + BUR"],
        key="ed_method",
    )
    d1, d2, d3 = st.columns(3)
    if method == "KOP + Inclination":
        with d1:
            st.number_input("KOP (m)", key="ed_kop", min_value=0.0, step=10.0, format="%.2f")
        with d2:
            st.number_input("Target Inclination (deg)", key="ed_inc", min_value=0.1, max_value=89.0, step=1.0, format="%.2f")
        with d3:
            st.caption("BUR is solved when you recalculate.")
    elif method == "KOP + BUR":
        with d1:
            st.number_input("KOP (m)", key="ed_kop", min_value=0.0, step=10.0, format="%.2f")
        with d2:
            st.number_input("BUR (deg/30m)", key="ed_bur", min_value=0.01, step=0.1, format="%.2f")
        with d3:
            st.caption("Hold inclination is solved when you recalculate.")
    else:
        with d1:
            st.number_input("Target Inclination (deg)", key="ed_inc", min_value=0.1, max_value=89.0, step=1.0, format="%.2f")
        with d2:
            st.number_input("BUR (deg/30m)", key="ed_bur", min_value=0.01, step=0.1, format="%.2f")
        with d3:
            st.caption("KOP is solved when you recalculate.")

    if st.session_state["ed_profile"] == "S-Type":
        st.caption("S-type holds the build inclination, then drops to the final inclination at the target.")
        s1, s2 = st.columns(2)
        with s1:
            st.number_input("Drop rate DOR (deg/30m)", key="ed_dor", min_value=0.01, step=0.1, format="%.2f")
        with s2:
            st.number_input("Final inclination after drop (deg)", key="ed_final_inc", min_value=0.0, max_value=89.0, step=1.0, format="%.2f")

    st.radio("TD Mode", ["Automatic", "Custom"], key="ed_td_mode", horizontal=True)
    if st.session_state["ed_td_mode"] == "Custom":
        st.number_input("Custom TD (m MD)", key="ed_custom_td", min_value=0.0, step=30.0, format="%.2f")

    action_left, action_right = st.columns(2)
    with action_left:
        recalculate = st.button("Recalculate this well", type="primary", width="stretch", key="edit_recalculate")
    with action_right:
        restore = st.button("Restore uploaded version", width="stretch", key="edit_restore")
    if recalculate:
        try:
            updated = multiwell.apply_design(record, _editor_spec())
            wells[edit_name] = updated
            st.session_state["wells"] = wells
            st.session_state["_edit_bound"] = None
            st.session_state["edit_notice"] = (
                f"{edit_name} was recalculated and stored as the updated trajectory. "
                "Run anti-collision again to use it."
            )
            clear_downstream_results()
            st.rerun()
        except Exception as exc:
            st.error(f"Trajectory tidak dapat dibuat: {exc}")
    if restore:
        try:
            wells[edit_name] = multiwell.restore_original(record)
            st.session_state["wells"] = wells
            st.session_state["_edit_bound"] = None
            st.session_state["edit_notice"] = f"{edit_name} was restored to the uploaded version."
            clear_downstream_results()
            st.rerun()
        except Exception as exc:
            st.error(str(exc))


st.set_page_config(
    page_title="Preliminary Anti-Collision Tool",
    page_icon=FAVICON_PATH if os.path.exists(FAVICON_PATH) else "🧭",
    layout="wide",
)

if os.path.exists(FAVICON_PATH):
    try:
        with open(FAVICON_PATH, "rb") as _f:
            _icon_b64 = base64.b64encode(_f.read()).decode("ascii")
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:14px; margin-top:-8px; margin-bottom:4px;">
                <img src="data:image/png;base64,{_icon_b64}"
                     style="width:54px; height:54px; object-fit:contain; flex:0 0 54px;">
                <div style="font-size:2.55rem; line-height:1.15; font-weight:700;">
                    Preliminary Anti-Collision Tool
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception:
        st.title("Preliminary Anti-Collision Tool")
else:
    st.title("Preliminary Anti-Collision Tool")

st.caption(
    "1 — Upload all wells  |  2 — Calculate trajectories  |  "
    "3 — Choose the subject well and its offsets  |  4 — Anti-collision  |  5 — Edit a well"
)
st.info(
    "This prototype is intended for preliminary assessment only. "
    "It is not a replacement for detailed directional drilling / "
    "anti-collision analysis."
)


def _show_saved_work_uploader():
    """JSON uploader for a previously downloaded session."""
    work_file = st.file_uploader(
        "Upload saved work",
        type=["json"],
        key="upload_saved_work",
    )
    if work_file is None:
        return
    work_id = getattr(work_file, "file_id", None) or f"{work_file.name}:{len(work_file.getvalue())}"
    if st.session_state.get("loaded_work_file_id") == work_id:
        return
    try:
        apply_saved_work(json.loads(work_file.getvalue().decode("utf-8")))
        st.session_state["loaded_work_file_id"] = work_id
        st.rerun()
    except Exception as exc:
        st.error(f"Saved work could not be restored: {exc}")


if not st.session_state.get("entry_mode"):
    choice_left, choice_right = st.columns(2)
    with choice_left:
        if st.button("Upload previous work", width="stretch", key="choose_upload_previous"):
            st.session_state["entry_mode"] = "upload"
            st.session_state["work_restored"] = False
            st.rerun()
    with choice_right:
        if st.button("Start analysis", type="primary", width="stretch", key="choose_analyze_new"):
            st.session_state["entry_mode"] = "new"
            st.rerun()
    st.stop()

start_bar, download_bar = st.columns([1, 2])
with start_bar:
    if st.button("Start over", key="start_over", width="stretch"):
        clear_analysis_state()
        st.session_state.pop("entry_mode", None)
        st.session_state.pop("work_restored", None)
        st.rerun()
with download_bar:
    st.download_button(
        "Download work",
        data=json.dumps(build_saved_work(), indent=2).encode("utf-8"),
        file_name="anticollision_work.json",
        mime="application/json",
        key="download_work",
        width="stretch",
    )

if st.session_state.get("entry_mode") == "upload" and not st.session_state.get("work_restored"):
    st.subheader("Upload previous work")
    st.caption("Choose a JSON file saved with Download work. Version 2 multi-well files and version 1 single-well files are accepted.")
    _show_saved_work_uploader()
    st.stop()

if st.session_state.get("restore_warning"):
    st.warning(st.session_state["restore_warning"])

st.header("1. Upload all wells")
st.write(
    "Upload every well in one workbook, using the same sheets as the offset-well template. "
    "Well_Header X is Easting, Y is Northing and Z is surface elevation. "
    "Survey rows are calculated with the minimum-curvature method. "
    "The template has Well_Header and Survey only. A Design sheet in an older file is ignored."
)
template_data = multiwell.template_bytes()
col_upload, col_template = st.columns([3, 1])
with col_upload:
    uploaded = st.file_uploader(
        "Upload wells Excel file",
        type=["xlsx", "xls"],
        key="wells_upload",
    )
with col_template:
    st.write("")
    st.write("")
    st.download_button(
        label="📥 Download Excel Template",
        data=template_data,
        file_name="Multiwell_Input_Template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
        key="wells_template_download",
    )

if uploaded is not None:
    file_id = getattr(uploaded, "file_id", None) or f"{uploaded.name}:{getattr(uploaded, 'size', len(uploaded.getvalue()))}"
    if st.session_state.get("loaded_excel_id") != file_id:
        try:
            header_df, survey_df, design_df = multiwell.read_workbook(uploaded)
            st.session_state["staged_header"] = header_df
            st.session_state["staged_survey"] = survey_df
            st.session_state["staged_design"] = design_df
            st.session_state["loaded_excel_id"] = file_id
        except Exception as exc:
            st.session_state.pop("staged_header", None)
            st.error(f"Input data problem: {exc}")

if st.session_state.get("staged_header") is not None:
    st.subheader("Uploaded data")
    preview_cols = st.columns(2)
    with preview_cols[0]:
        st.write("Well Header")
        st.dataframe(st.session_state["staged_header"], width="stretch")
    with preview_cols[1]:
        st.write("Survey")
        staged_survey = st.session_state.get("staged_survey")
        st.dataframe(staged_survey if staged_survey is not None else pd.DataFrame(), width="stretch")
    if st.button("Calculate all well trajectories", type="primary", key="calculate_all_wells"):
        try:
            st.session_state["wells"] = multiwell.build_wells(
                st.session_state["staged_header"],
                st.session_state.get("staged_survey"),
                None,
            )
            for key in (
                "analysis_subject", "analysis_offsets", "offset_default_for",
                "offset_visible_selection", "offset_options_rendered", "offset_search",
                "analysis_signature", "show_well_editor", "_edit_bound", "result",
                "p3_summary", "p3_detailed", "p3_info", "p3_inputs", "p3_geom",
            ):
                st.session_state.pop(key, None)
            clear_downstream_results()
            st.rerun()
        except Exception as exc:
            st.error(f"Input data problem: {exc}")

wells = st.session_state.get("wells") or {}
if wells:
    render_all_wells_overview(wells)

    st.header("2. Choose the subject well and offset wells")
    st.caption(
        "Anti-collision and the PDF use only the subject well and the offset wells you select here. "
        "Other uploaded wells stay in the project and in the all-wells download."
    )
    names = list(wells)
    if st.session_state.get("analysis_subject") not in names:
        st.session_state["analysis_subject"] = names[0]
        st.session_state.pop("offset_default_for", None)
    subject_col, offset_col = st.columns(2)
    with subject_col:
        subject = st.selectbox("Subject well", names, key="analysis_subject")
    others = [name for name in names if name != subject]
    if st.session_state.get("offset_default_for") != subject:
        stored_offsets = list(others)
        st.session_state["offset_default_for"] = subject
    else:
        stored_offsets = multiwell.reconcile_offset_selection(
            st.session_state.get("analysis_offsets") or [],
            st.session_state.get("offset_options_rendered"),
            st.session_state.get("offset_visible_selection") or [],
            others,
        )
    st.session_state["analysis_offsets"] = stored_offsets
    with offset_col:
        st.text_input(
            "Search offset wells",
            key="offset_search",
            placeholder="Filter by well name",
        )
        query = str(st.session_state.get("offset_search") or "").strip().lower()
        filtered = [name for name in others if query in name.lower()]
        select_col, deselect_col = st.columns(2)
        with select_col:
            select_filtered = st.button("Select All", key="offset_select_all", width="stretch")
        with deselect_col:
            deselect_filtered = st.button("Deselect All", key="offset_deselect_all", width="stretch")
        if select_filtered:
            st.session_state["analysis_offsets"] = multiwell.modify_filtered_selection(
                st.session_state["analysis_offsets"], filtered, others, "select",
            )
        elif deselect_filtered:
            st.session_state["analysis_offsets"] = multiwell.modify_filtered_selection(
                st.session_state["analysis_offsets"], filtered, others, "deselect",
            )
        # Set the widget value before it is created. The value is only the
        # wells on screen, so a search cannot drop selections it is hiding.
        st.session_state["offset_visible_selection"] = [
            name for name in st.session_state["analysis_offsets"] if name in filtered
        ]
        st.session_state["offset_options_rendered"] = list(filtered)
        st.multiselect(
            "Offset wells",
            filtered,
            key="offset_visible_selection",
            help="Defaults to every well except the subject. "
                 "Select All and Deselect All apply to the names that match the search.",
            placeholder="No matching offset wells" if not filtered else "Choose offset wells",
        )
        hidden_selected = [
            name for name in st.session_state["analysis_offsets"] if name not in filtered
        ]
        visible_selected = [
            name for name in st.session_state["offset_visible_selection"] if name in filtered
        ]
        offsets = [name for name in others if name in set(hidden_selected) or name in visible_selected]
        st.session_state["analysis_offsets"] = offsets
        if query and hidden_selected:
            st.caption(
                f"{len(offsets)} offset well(s) selected. "
                f"{len(hidden_selected)} selected well(s) are hidden by the search."
            )
        elif not filtered:
            st.caption("No offset wells match the search. Hidden selections are unchanged.")
        else:
            st.caption(f"{len(offsets)} offset well(s) selected.")
    with subject_col:
        render_subject_well_summary(wells[subject])
    if subject in offsets:
        offsets = [name for name in offsets if name != subject]
        st.session_state["analysis_offsets"] = offsets
    if not offsets:
        st.warning("Select at least one offset well to run anti-collision.")

    signature = (subject, tuple(offsets))
    restored_phase3 = bool(st.session_state.get("saved_phase3"))
    if st.session_state.get("analysis_signature") != signature:
        if not restored_phase3:
            clear_downstream_results()
            st.session_state["show_well_editor"] = False
        st.session_state["analysis_signature"] = signature
    publish_selection(wells, subject, offsets)
    if st.session_state.pop("saved_phase3", False) and offsets:
        try:
            run_phase3_screening(
                st.session_state.get("offset_rate_azi", 15.0),
                st.session_state.get("offset_rate_inc", 10.0),
                st.session_state.get("new_rate_azi", 15.0),
                st.session_state.get("new_rate_inc", 10.0),
            )
        except Exception as exc:
            st.error(f"Saved anti-collision could not be rerun: {exc}")

    st.header(f"Subject well — {subject}")
    st.caption(
        "The plots below keep the existing New Well styling. "
        f"New Well means {subject}. Only the selected offset wells are drawn with it."
    )

if "p3_summary" in st.session_state and "p3_geom" in st.session_state:

    p3_summary = st.session_state["p3_summary"]
    p3_detailed = st.session_state["p3_detailed"]
    p3_info = st.session_state["p3_info"]
    p3_inputs = st.session_state["p3_inputs"]

    # J-Type plots keep the live target marker until the next calculation.
    # Uploaded and nudged paths stay on the coordinates saved with that design.
    use_live_jtype = (
        st.session_state.get("p3_source") == "J-Type design"
        and not st.session_state.get("p3_nudge")
        and st.session_state.get("p3_traj_source") == "J-Type design"
    )
    if not use_live_jtype:
        geom = st.session_state["p3_geom"]
        p3_surface_n = geom["surface_n"]
        p3_surface_e = geom["surface_e"]
        p3_rkb = geom["surface_z"]
        p3_target_n = geom["target_n"]
        p3_target_e = geom["target_e"]
        p3_target_z = geom["target_z"]
        p3_delta_n = geom["delta_n"]
        p3_delta_e = geom["delta_e"]
        p3_hd = geom["hd"]
        p3_target_tvd = geom["target_tvd"]

    st.header("Trajectory Results Summary")

    p3_target_row = p3_detailed[
        p3_detailed["Parameter"] == "Target"
    ]

    if not p3_target_row.empty:
        tr = p3_target_row.iloc[0]
    else:
        nearest = (p3_detailed["TVDSS"] - p3_target_z).abs().idxmin()
        tr = p3_detailed.loc[nearest]
    p3_remaining = sqrt(
        (p3_target_n - tr["Northing"])**2
        + (p3_target_e - tr["Easting"])**2
    )

    if (
        st.session_state.get("p3_source") == "Excel upload"
        and not st.session_state.get("p3_nudge")
        and p3_remaining < 0.05
    ):
        st.caption(
            "Uploaded survey is the design trajectory. "
            "The reference point is the last survey station."
        )
    else:
        st.markdown(
            f"**Distance to target:** "
            f"<span style='color:#00c853'>{p3_remaining:.2f} m</span>",
            unsafe_allow_html=True,
        )

    p3_excel = p3_excel_bytes(
        p3_summary, p3_detailed, p3_inputs
    )

    p3_b1, p3_b2 = st.columns(2)

    with p3_b1:
        st.download_button(
            "📥 Download Excel Sheet (Summary)",
            data=p3_excel,
            file_name="new_well_trajectory_summary.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="p3_download_summary",
        )

    with p3_b2:
        st.download_button(
            "📥 Download Excel Sheet (Detailed)",
            data=p3_excel,
            file_name="new_well_trajectory_detailed.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="p3_download_detailed",
        )

    p3_display_summary = p3_summary.copy()
    for col in [
        "MD", "TVD", "Inc", "Azimuth", "N+", "E+",
        "Northing", "Easting", "Displacement", "TVDSS", "BUR"
    ]:
        p3_display_summary[col] = p3_display_summary[col].map(
            lambda x: f"{x:,.2f}"
        )

    st.dataframe(
        p3_display_summary,
        width="stretch",
        hide_index=True,
    )

    st.header("Trajectory Visualization")

    p3_vcol, p3_acol = st.columns(2)

    # Static image-style Vertical View.
    with p3_vcol:
        fig_v, ax_v = plt.subplots(figsize=(6.2, 10.0))

        ax_v.plot(
            p3_detailed["Displacement"],
            p3_detailed["TVD"],
            color="blue",
            linewidth=2.5,
            label="New Well",
        )
        ax_v.scatter(
            [p3_hd],
            [p3_target_tvd],
            color="red",
            marker="x",
            s=95,
            linewidths=2.2,
            label="Target",
            zorder=5,
        )

        max_disp = max(
            float(p3_detailed["Displacement"].max()),
            float(p3_hd),
            1.0,
        )
        max_tvd = max(
            float(p3_detailed["TVD"].max()),
            float(p3_target_tvd),
            1.0,
        )

        x_step = 250.0
        y_step = 500.0

        x_max = math.ceil(max_disp / x_step) * x_step
        y_max = math.ceil(max_tvd / y_step) * y_step

        if x_max <= max_disp + 1e-9:
            x_max += x_step
        if y_max <= max_tvd + 1e-9:
            y_max += y_step

        # Keep a 50 m left-side margin so the vertical section does not sit directly on the Y-axis.
        ax_v.set_xlim(-50, x_max)
        ax_v.set_ylim(y_max * 1.04, 0)
        ax_v.set_xticks(np.arange(0, x_max + 0.1, x_step))
        ax_v.set_yticks(np.arange(0, y_max + 0.1, y_step))

        ax_v.set_title(
            "VERTICAL VIEW",
            fontweight="bold",
            fontsize=13,
        )
        ax_v.set_xlabel("Displacement (m)", fontsize=10)
        ax_v.set_ylabel("TVD (m)", fontsize=10)
        ax_v.grid(
            True,
            linestyle=":",
            linewidth=1.0,
            alpha=0.65,
        )
        ax_v.legend(loc="upper right", fontsize=9)

        fig_v.tight_layout()
        st.pyplot(fig_v, width="stretch")
        plt.close(fig_v)

    # Static image-style Azimuth View.
    with p3_acol:
        fig_a, ax_a = plt.subplots(figsize=(6.2, 6.2))

        ax_a.plot(
            p3_detailed["E+"],
            p3_detailed["N+"],
            color="blue",
            linewidth=2.5,
            label="Trajectory",
        )
        ax_a.scatter(
            [p3_delta_e],
            [p3_delta_n],
            color="red",
            marker="x",
            s=95,
            linewidths=2.2,
            label="Target",
            zorder=5,
        )
        ax_a.scatter(
            [0],
            [0],
            color="black",
            marker="o",
            s=55,
            label="Surface (0,0)",
            zorder=5,
        )

        max_xy = max(
            float(np.max(np.abs(p3_detailed["E+"]))),
            float(np.max(np.abs(p3_detailed["N+"]))),
            abs(float(p3_delta_e)),
            abs(float(p3_delta_n)),
            1.0,
        )

        xy_step = 200.0
        xy_limit = math.ceil(max_xy / xy_step) * xy_step

        if xy_limit <= max_xy + 1e-9:
            xy_limit += xy_step

        ax_a.set_xlim(-xy_limit, xy_limit)
        ax_a.set_ylim(-xy_limit, xy_limit)
        ax_a.set_xticks(
            np.arange(-xy_limit, xy_limit + 0.1, xy_step)
        )
        ax_a.set_yticks(
            np.arange(-xy_limit, xy_limit + 0.1, xy_step)
        )

        ax_a.set_title(
            "AZIMUTH VIEW",
            fontweight="bold",
            fontsize=13,
        )
        ax_a.set_xlabel("E+", fontsize=10)
        ax_a.set_ylabel("N+", fontsize=10)
        ax_a.grid(
            True,
            linestyle=":",
            linewidth=1.0,
            alpha=0.65,
        )
        ax_a.set_aspect("equal", adjustable="box")
        ax_a.legend(loc="upper left", fontsize=9)

        fig_a.tight_layout()
        st.pyplot(fig_a, width="stretch")
        plt.close(fig_a)


    # ------------------------------------------------------------------
    # Combined trajectory view for trial-and-error screening.
    # This intentionally shows trajectories only (no uncertainty envelope).
    # Phase 3 will handle uncertainty / anti-collision calculations.
    # ------------------------------------------------------------------
    if "result" in st.session_state:
        st.header("New Well vs Offset Wells")
        st.caption(
            "Visual screening for trial-and-error design. "
            "Offset wells are shown together with the current New Well trajectory."
        )

        offset_result = st.session_state["result"]
        well_color_map = build_well_color_map(offset_result)

        p3_cv1, p3_cv2 = st.columns(2)

        # Local coordinates are centered on the New Well surface so that
        # the relative position is immediately readable.
        new_surface_e = float(p3_surface_e)
        new_surface_n = float(p3_surface_n)
        new_surface_z = float(p3_rkb)

        with p3_cv1:
            fig_cp, ax_cp = plt.subplots(figsize=(6.2, 6.2))

            for well, odf in offset_result.groupby("Well"):
                ax_cp.plot(
                    odf["X"] - new_surface_e,
                    odf["Y"] - new_surface_n,
                    linewidth=1.6,
                    label=str(well),
                    color=well_color_map.get(str(well)),
                    alpha=0.75,
                )

            subject_legend = _new_well_legend(
                st.session_state.get("analysis_subject") or st.session_state.get("project_new_well")
            )
            ax_cp.plot(
                p3_detailed["E+"],
                p3_detailed["N+"],
                linewidth=3.0,
                label=subject_legend,
                zorder=5,
            )
            ax_cp.scatter(
                [0], [0],
                marker="o",
                s=45,
                label="New Well Surface",
                zorder=6,
            )
            ax_cp.scatter(
                [p3_delta_e], [p3_delta_n],
                marker="x",
                s=90,
                linewidths=2.0,
                label="Target",
                zorder=7,
            )

            all_x = []
            all_y = []
            for _, odf in offset_result.groupby("Well"):
                all_x.extend((odf["X"] - new_surface_e).astype(float).tolist())
                all_y.extend((odf["Y"] - new_surface_n).astype(float).tolist())
            all_x.extend(p3_detailed["E+"].astype(float).tolist())
            all_y.extend(p3_detailed["N+"].astype(float).tolist())
            all_x.extend([float(p3_delta_e), 0.0])
            all_y.extend([float(p3_delta_n), 0.0])

            max_local = max(
                max(abs(v) for v in all_x) if all_x else 1.0,
                max(abs(v) for v in all_y) if all_y else 1.0,
                1.0,
            )
            # Use a readable engineering scale, while preserving equal X/Y scale.
            xy_step = 200.0
            xy_limit = math.ceil(max_local / xy_step) * xy_step
            if xy_limit <= max_local + 1e-9:
                xy_limit += xy_step

            ax_cp.set_xlim(-xy_limit, xy_limit)
            ax_cp.set_ylim(-xy_limit, xy_limit)
            ax_cp.set_xticks(np.arange(-xy_limit, xy_limit + 0.1, xy_step))
            ax_cp.set_yticks(np.arange(-xy_limit, xy_limit + 0.1, xy_step))
            ax_cp.set_title("PLAN VIEW — NEW WELL vs OFFSET WELLS", fontweight="bold", fontsize=12)
            ax_cp.set_xlabel("ΔEasting from New Well Surface (m)", fontsize=9)
            ax_cp.set_ylabel("ΔNorthing from New Well Surface (m)", fontsize=9)
            ax_cp.grid(True, linestyle=":", linewidth=1.0, alpha=0.65)
            ax_cp.set_aspect("equal", adjustable="box")
            ax_cp.legend(loc="best", fontsize=8)
            fig_cp.tight_layout()
            st.pyplot(fig_cp, width="stretch")
            plt.close(fig_cp)

        with p3_cv2:
            # Interactive 3D view using Plotly.
            # Local coordinates are centered on the New Well surface.
            fig_c3 = go.Figure()

            for well, odf in offset_result.groupby("Well"):
                fig_c3.add_trace(
                    go.Scatter3d(
                        x=(odf["X"] - new_surface_e).astype(float),
                        y=(odf["Y"] - new_surface_n).astype(float),
                        z=(odf["Z"] - new_surface_z).astype(float),
                        mode="lines",
                        name=str(well),
                        line=dict(width=4, color=well_color_map.get(str(well))),
                        hovertemplate=(
                            f"{well}<br>"
                            "ΔEasting: %{x:.2f} m<br>"
                            "ΔNorthing: %{y:.2f} m<br>"
                            "ΔElevation: %{z:.2f} m<extra></extra>"
                        ),
                    )
                )

            fig_c3.add_trace(
                go.Scatter3d(
                    x=p3_detailed["E+"].astype(float),
                    y=p3_detailed["N+"].astype(float),
                    z=(p3_detailed["TVDSS"] - new_surface_z).astype(float),
                    mode="lines",
                    name=subject_legend,
                    line=dict(width=7, color="#ff4b4b"),
                    hovertemplate=(
                        f"{subject_legend}<br>"
                        "MD: %{customdata[0]:.2f} m<br>"
                        "ΔEasting: %{x:.2f} m<br>"
                        "ΔNorthing: %{y:.2f} m<br>"
                        "ΔElevation: %{z:.2f} m<extra></extra>"
                    ),
                    customdata=p3_detailed[["MD"]].astype(float).to_numpy(),
                )
            )

            fig_c3.add_trace(
                go.Scatter3d(
                    x=[0], y=[0], z=[0],
                    mode="markers",
                    name="New Well Surface",
                    marker=dict(size=5, color="#2ecc71"),
                    hovertemplate=(
                        "New Well Surface<br>"
                        "ΔEasting: 0.00 m<br>"
                        "ΔNorthing: 0.00 m<br>"
                        "ΔElevation: 0.00 m<extra></extra>"
                    ),
                )
            )

            fig_c3.add_trace(
                go.Scatter3d(
                    x=[float(p3_delta_e)],
                    y=[float(p3_delta_n)],
                    z=[float(p3_target_z - new_surface_z)],
                    mode="markers",
                    name="Target",
                    marker=dict(size=7, symbol="x", color="#19d3c5"),
                    hovertemplate=(
                        "Target<br>"
                        "ΔEasting: %{x:.2f} m<br>"
                        "ΔNorthing: %{y:.2f} m<br>"
                        "ΔElevation: %{z:.2f} m<extra></extra>"
                    ),
                )
            )

            fig_c3.update_layout(
                height=650,
                margin=dict(l=0, r=0, t=10, b=48),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.08,
                    xanchor="left",
                    x=0,
                    font=dict(size=11),
                    bgcolor="rgba(0,0,0,0)",
                    borderwidth=0,
                    entrywidth=160,
                    itemsizing="constant",
                ),
                scene=dict(
                    xaxis_title="ΔEasting (m)",
                    yaxis_title="ΔNorthing (m)",
                    zaxis_title="ΔElevation (m)",
                    aspectmode="auto",
                    camera=dict(
                        eye=dict(x=1.55, y=1.55, z=1.25)
                    ),
                ),
            )
            st.markdown("**3D VIEW — NEW WELL vs OFFSET WELLS**")
            st.plotly_chart(fig_c3, width="stretch", config={"displaylogo": False})

    st.header("Detailed Survey Results")

    p3_display_detail = p3_detailed.copy()
    for col in [
        "MD", "TVD", "Inclination", "Azimuth", "N+", "E+",
        "Northing", "Easting", "Displacement", "TVDSS", "BUR"
    ]:
        p3_display_detail[col] = p3_display_detail[col].map(
            lambda x: f"{x:,.2f}"
        )

    st.dataframe(
        p3_display_detail,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Phase 3 is a preliminary trajectory design. "
        "Detailed directional drilling and anti-collision design "
        "remain subject to final verification by the directional "
        "drilling contractor."
    )

# ======================================================================
# ======================================================================
# PHASE 3 — ANTI-COLLISION ANALYSIS
# ======================================================================

if "result" in st.session_state and "p3_detailed" in st.session_state:
    st.divider()
    st.header("Phase 3 — Anti-Collision Analysis")
    subject_name = st.session_state.get("analysis_subject") or "New Well"
    offset_names = ", ".join(st.session_state.get("analysis_offsets") or []) or "—"
    st.caption(
        f"Subject well: {subject_name}. Offset wells in this run: {offset_names}. "
        "Wells that were not selected are excluded from the screen and from the PDF."
    )
    st.write(
        "Input the positional uncertainty for the offset wells and the subject well, "
        "then run the preliminary anti-collision analysis. The uncertainty "
        "envelope calculation is performed automatically in the background. "
        "In the plots below, New Well is the selected subject well."
    )

    st.subheader("1. Positional Uncertainty Input")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**OFFSET WELL UNCERTAINTY**")
        st.markdown("**Azimuth Error Rate**")
        offset_rate_azi = remembered_number(
            "Rate (m / 1000 m MD)", "offset_rate_azi", 15.0, min_value=0.0, step=0.5,
        )
        st.markdown("**Inclination Error Rate**")
        offset_rate_inc = remembered_number(
            "Rate (m / 1000 m MD)", "offset_rate_inc", 10.0, min_value=0.0, step=0.5,
        )
    with col2:
        st.markdown("**NEW WELL UNCERTAINTY**")
        st.markdown("**Azimuth Error Rate**")
        new_rate_azi = remembered_number(
            "Rate (m / 1000 m MD)", "new_rate_azi", 15.0, min_value=0.0, step=0.5,
        )
        st.markdown("**Inclination Error Rate**")
        new_rate_inc = remembered_number(
            "Rate (m / 1000 m MD)", "new_rate_inc", 10.0, min_value=0.0, step=0.5,
        )

    st.caption(
        "Error rate adalah positional uncertainty dalam meter per 1000 m MD, "
        "bukan angular error. Uncertainty bertambah linear sepanjang MD dari awal well. "
        "Screening menggunakan TVDSS dengan interval tetap 5 m, dimulai 25 m di bawah "
        "elevasi surface tertinggi."
    )

    if st.button(
        "Run Anti-Collision Analysis",
        type="primary",
        width="stretch",
        key="phase3_run_anti_collision",
    ):
        try:
            run_phase3_screening(
                offset_rate_azi, offset_rate_inc, new_rate_azi, new_rate_inc
            )
        except Exception as exc:
            st.error(f"Anti-collision analysis tidak dapat dijalankan: {exc}")

    if st.session_state.get("show_well_editor") and "wells" in st.session_state:
        render_well_editor(st.session_state["wells"])
    else:
        st.info("Edit a well becomes available after you run anti-collision.")

    if "phase3_summary" in st.session_state:
        phase3_summary = st.session_state["phase3_summary"].copy()
        phase3_details = st.session_state.get("phase3_details", pd.DataFrame()).copy()
        uresult = st.session_state.get("uncertainty_result", pd.DataFrame()).copy()

        st.subheader("2. Anti-Collision Summary")
        critical = phase3_summary.iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Critical Offset Well", str(critical["Offset Well"]))
        with m2:
            st.metric("Critical TVDSS", f"{critical['TVDSS (m)']:.2f} m")
        with m3:
            sf_text = (
                f"{critical['Separation Factor']:.2f}"
                if np.isfinite(critical["Separation Factor"])
                else "∞"
            )
            st.metric("Minimum Separation Factor", sf_text)
        with m4:
            st.metric("Screening Status", str(critical["Screening Status"]))

        display_cols = [
            "Offset Well",
            "TVDSS (m)",
            "New Well MD (m)",
            "Offset Well MD (m)",
            "Center Distance (m)",
            "New Well Error Radius (m)",
            "Offset Well Error Radius (m)",
            "Separation Factor",
            "Screening Status",
        ]
        display_summary = phase3_summary[display_cols].copy()
        for col in display_cols[1:-1]:
            display_summary[col] = display_summary[col].map(
                lambda x: f"{x:,.2f}" if np.isfinite(float(x)) else "∞"
            )
        st.dataframe(display_summary, width="stretch", hide_index=True)

        st.subheader("3. Critical Separation Location")
        selected_well = st.selectbox(
            "Select Offset Well",
            phase3_summary["Offset Well"].astype(str).tolist(),
            index=0,
            key="phase3_selected_well",
        )
        selected = phase3_summary[
            phase3_summary["Offset Well"].astype(str) == selected_well
        ].iloc[0]

        st.write(
            f"Critical separation occurs at **TVDSS {selected['TVDSS (m)']:.2f} m**: "
            f"**New Well MD {selected['New Well MD (m)']:.2f} m** vs "
            f"**{selected_well} MD {selected['Offset Well MD (m)']:.2f} m**, "
            f"with center-to-center distance **{selected['Center Distance (m)']:.2f} m**."
        )

        st.subheader("4. Interactive 3D — Preliminary Anti-Collision")

        # Focus-depth slider controls display only; it does not change the analysis.
        if not uresult.empty:
            z_all = pd.to_numeric(uresult["Z"], errors="coerce").dropna()
            if not z_all.empty:
                z_min = int(math.floor(float(z_all.min())))
                z_max = int(math.ceil(float(z_all.max())))
                if z_min == z_max:
                    z_max = z_min + 1
                focus_low, focus_high = st.slider(
                    "Focus Depth — TVDSS (m)",
                    min_value=z_min,
                    max_value=z_max,
                    value=(z_min, z_max),
                    step=5,
                    key="phase3_focus_tvdss",
                )
            else:
                focus_low, focus_high = -999999, 999999
        else:
            focus_low, focus_high = -999999, 999999

        st.caption(
            "Focus Depth only controls the visible TVDSS range. Anti-collision results "
            "are still calculated over the full screening interval."
        )
        show_error_rings = st.checkbox(
            "Show error ellipse rings",
            value=True,
            key="show_error_ellipse_rings",
            help="A ring at every survey station, perpendicular to that well. "
                 "Click a well in the legend to hide its path and its rings.",
        )

        fig_ac3 = go.Figure()
        if uresult.empty:
            st.error("Uncertainty result tidak tersedia untuk visualisasi.")
        else:
            new_ref = uresult[
                uresult["Well"].astype(str).str.strip().str.lower() == "new well"
            ].copy()
            offset_ref = uresult[
                uresult["Well"].astype(str).str.strip().str.lower() != "new well"
            ].copy()

            new_surface_e = float(new_ref.iloc[0]["X"])
            new_surface_n = float(new_ref.iloc[0]["Y"])
            new_surface_z = float(new_ref.iloc[0]["Z"])

            color_map = build_well_color_map(offset_ref)

            # All offset trajectories.
            for well, odf in offset_ref.groupby("Well"):
                odf = odf.sort_values("MD")
                odf = odf[(odf["Z"] >= focus_low) & (odf["Z"] <= focus_high)]
                if odf.empty:
                    continue
                fig_ac3.add_trace(
                    go.Scatter3d(
                        x=(odf["X"] - new_surface_e).astype(float),
                        y=(odf["Y"] - new_surface_n).astype(float),
                        z=(odf["Z"] - new_surface_z).astype(float),
                        mode="lines",
                        name=str(well),
                        legendgroup=str(well),
                        line=dict(width=4, color=color_map.get(str(well))),
                        hovertemplate=(
                            f"<b>{well}</b><br>"
                            "MD=%{customdata[0]:.1f} m<br>"
                            "TVDSS=%{customdata[1]:.1f} m<br>"
                            "ΔEasting=%{x:.2f} m<br>"
                            "ΔNorthing=%{y:.2f} m<extra></extra>"
                        ),
                        customdata=odf[["MD", "Z"]].astype(float).to_numpy(),
                    )
                )

            # New Well trajectory.
            new_plot = new_ref.sort_values("MD")
            new_plot = new_plot[(new_plot["Z"] >= focus_low) & (new_plot["Z"] <= focus_high)]
            fig_ac3.add_trace(
                go.Scatter3d(
                    x=(new_plot["X"] - new_surface_e).astype(float),
                    y=(new_plot["Y"] - new_surface_n).astype(float),
                    z=(new_plot["Z"] - new_surface_z).astype(float),
                    mode="lines",
                    name="New Well",
                    legendgroup="New Well",
                    line=dict(width=7, color="#ff4b4b"),
                    hovertemplate=(
                        "<b>New Well</b><br>"
                        "MD=%{customdata[0]:.1f} m<br>"
                        "TVDSS=%{customdata[1]:.1f} m<br>"
                        "ΔEasting=%{x:.2f} m<br>"
                        "ΔNorthing=%{y:.2f} m<extra></extra>"
                    ),
                    customdata=new_plot[["MD", "Z"]].astype(float).to_numpy(),
                )
            )

            # Continuous positional-error envelope tubes for every well.
            tube_sources = [("New Well", new_ref)] + [(str(w), g.copy()) for w, g in offset_ref.groupby("Well")]
            tube_colors = {"New Well": "#ff4b4b", **color_map}
            for tube_name, tube_df in tube_sources:
                path = interpolated_uncertainty_path(tube_df, step_md=5.0)
                path = path[(path["Z"] >= focus_low) & (path["Z"] <= focus_high)].copy()
                if len(path) < 2:
                    continue
                verts, ti, tj, tk, mesh_path = error_envelope_tube_from_path(path, n_ring=16)
                fig_ac3.add_trace(go.Mesh3d(
                    x=[v[0] - new_surface_e for v in verts],
                    y=[v[1] - new_surface_n for v in verts],
                    z=[v[2] - new_surface_z for v in verts],
                    i=ti, j=tj, k=tk,
                    name=f"{tube_name} Error Envelope",
                    legendgroup=f"envelope_{tube_name}",
                    showlegend=False,
                    color=tube_colors.get(tube_name, "#999999"),
                    opacity=0.16,
                    hoverinfo="skip",
                ))

            # One combined ring trace per well, at every visible survey station.
            if show_error_rings:
                ring_origin = (new_surface_e, new_surface_n, new_surface_z)
                _add_station_ellipse_rings(
                    fig_ac3, new_ref, "New Well", "#ff4b4b", ring_origin,
                    z_min=focus_low, z_max=focus_high,
                )
                for well, odf in offset_ref.groupby("Well"):
                    _add_station_ellipse_rings(
                        fig_ac3, odf, str(well), color_map.get(str(well), "#999999"), ring_origin,
                        z_min=focus_low, z_max=focus_high,
                    )

            # Build critical rows for the selected pair.
            new_row = {
                "X": float(selected["New X"]),
                "Y": float(selected["New Y"]),
                "Z": float(selected["New Z"]),
                "_tx": float(selected["New TX"]),
                "_ty": float(selected["New TY"]),
                "_tz": float(selected["New TZ"]),
                "Azimuth Error": float(selected["New Well Azimuth Error (m)"]),
                "Inclination Error": float(selected["New Well Inclination Error (m)"]),
            }
            off_row = {
                "X": float(selected["Offset X"]),
                "Y": float(selected["Offset Y"]),
                "Z": float(selected["Offset Z"]),
                "_tx": float(selected["Offset TX"]),
                "_ty": float(selected["Offset TY"]),
                "_tz": float(selected["Offset TZ"]),
                "Azimuth Error": float(selected["Offset Well Azimuth Error (m)"]),
                "Inclination Error": float(selected["Offset Well Inclination Error (m)"]),
            }

            from trajectory import error_ellipse_from_row
            new_ellipse = error_ellipse_from_row(new_row, n_points=48)
            off_ellipse = error_ellipse_from_row(off_row, n_points=48)

            # Critical separation line.
            nx = float(selected["New X"] - new_surface_e)
            ny = float(selected["New Y"] - new_surface_n)
            nz = float(selected["New Z"] - new_surface_z)
            ox = float(selected["Offset X"] - new_surface_e)
            oy = float(selected["Offset Y"] - new_surface_n)
            oz = float(selected["Offset Z"] - new_surface_z)
            tvdss = float(selected["TVDSS (m)"])

            fig_ac3.add_trace(
                go.Scatter3d(
                    x=[nx, ox], y=[ny, oy], z=[nz, oz],
                    mode="lines",
                    name="Critical Separation",
                    line=dict(width=7, dash="dash", color="#ffffff"),
                    hovertemplate=(
                        f"<b>Critical Separation</b><br>"
                        f"TVDSS={tvdss:.2f} m<br>"
                        f"Distance={float(selected['Center Distance (m)']):.2f} m<extra></extra>"
                    ),
                )
            )

            # New Well critical error envelope.
            ex = [p[0] - new_surface_e for p in new_ellipse]
            ey = [p[1] - new_surface_n for p in new_ellipse]
            ez = [p[2] - new_surface_z for p in new_ellipse]
            fig_ac3.add_trace(
                go.Scatter3d(
                    x=ex, y=ey, z=ez,
                    mode="lines",
                    name="New Well Error Envelope",
                    showlegend=False,
                    line=dict(width=5, color="#ff4b4b"),
                    hovertemplate=(
                        f"<b>New Well Error Envelope</b><br>"
                        f"TVDSS={tvdss:.2f} m<br>"
                        f"Azimuth Error={float(selected['New Well Azimuth Error (m)']):.2f} m<br>"
                        f"Inclination Error={float(selected['New Well Inclination Error (m)']):.2f} m<br>"
                        f"Error Radius={float(selected['New Well Error Radius (m)']):.2f} m<extra></extra>"
                    ),
                )
            )

            # Offset critical error envelope.
            ex = [p[0] - new_surface_e for p in off_ellipse]
            ey = [p[1] - new_surface_n for p in off_ellipse]
            ez = [p[2] - new_surface_z for p in off_ellipse]
            fig_ac3.add_trace(
                go.Scatter3d(
                    x=ex, y=ey, z=ez,
                    mode="lines",
                    name=f"{selected_well} Error Envelope",
                    showlegend=False,
                    line=dict(width=5, color=color_map.get(selected_well, "#ffd166")),
                    hovertemplate=(
                        f"<b>{selected_well} Error Envelope</b><br>"
                        f"TVDSS={tvdss:.2f} m<br>"
                        f"Azimuth Error={float(selected['Offset Well Azimuth Error (m)']):.2f} m<br>"
                        f"Inclination Error={float(selected['Offset Well Inclination Error (m)']):.2f} m<br>"
                        f"Error Radius={float(selected['Offset Well Error Radius (m)']):.2f} m<extra></extra>"
                    ),
                )
            )

            # Critical points.
            fig_ac3.add_trace(
                go.Scatter3d(
                    x=[nx], y=[ny], z=[nz],
                    mode="markers",
                    name="New Well Critical Point",
                    marker=dict(size=9, color="#ff4b4b", symbol="diamond"),
                    hovertemplate=(
                        f"<b>New Well Critical Point</b><br>"
                        f"MD={float(selected['New Well MD (m)']):.2f} m<br>"
                        f"TVDSS={tvdss:.2f} m<br>"
                        f"Error Radius={float(selected['New Well Error Radius (m)']):.2f} m<extra></extra>"
                    ),
                )
            )
            fig_ac3.add_trace(
                go.Scatter3d(
                    x=[ox], y=[oy], z=[oz],
                    mode="markers",
                    name="Offset Critical Point",
                    marker=dict(size=9, color="#ffd166", symbol="diamond"),
                    hovertemplate=(
                        f"<b>{selected_well} Critical Point</b><br>"
                        f"MD={float(selected['Offset Well MD (m)']):.2f} m<br>"
                        f"TVDSS={tvdss:.2f} m<br>"
                        f"Error Radius={float(selected['Offset Well Error Radius (m)']):.2f} m<extra></extra>"
                    ),
                )
            )

            fig_ac3.update_layout(
                title=dict(
                    text="3D VIEW — PRELIMINARY ANTI-COLLISION",
                    x=0,
                    xanchor="left",
                    font=dict(size=15),
                ),
                height=720,
                margin=dict(l=0, r=0, t=85, b=0),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.03,
                    xanchor="left",
                    x=0,
                    font=dict(size=10),
                    bgcolor="rgba(0,0,0,0)",
                    borderwidth=0,
                    entrywidth=110,
                    itemsizing="constant",
                ),
                scene=dict(
                    xaxis_title="ΔEasting (m)",
                    yaxis_title="ΔNorthing (m)",
                    zaxis_title="TVDSS relative to New Well Surface (m)",
                    aspectmode="data",
                    camera=dict(eye=dict(x=1.55, y=1.55, z=1.25)),
                ),
            )
            st.plotly_chart(
                fig_ac3,
                width="stretch",
                config={"displaylogo": False},
            )

        # Engineering screening plots: one line per Offset Well, using New Well MD
        # as the common X-axis so the evolution of CtC and SF can be reviewed
        # directly against the planned New Well trajectory.
        if not phase3_details.empty:
            ctc_col, sf_col = st.columns(2)

            plot_df = phase3_details.copy()
            plot_df["New Well MD (m)"] = pd.to_numeric(plot_df["New Well MD (m)"], errors="coerce")
            plot_df["Center Distance (m)"] = pd.to_numeric(plot_df["Center Distance (m)"], errors="coerce")
            plot_df = plot_df.dropna(subset=["New Well MD (m)", "Center Distance (m)"])

            with ctc_col:
                st.subheader("5. CtC Plot")
                fig_ctc = go.Figure()
                for well, g in plot_df.groupby("Offset Well", sort=False):
                    g = g.sort_values("New Well MD (m)")
                    hover = np.column_stack([
                        g["Offset Well MD (m)"].astype(float).to_numpy(),
                        g["TVDSS (m)"].astype(float).to_numpy(),
                        g["Center Distance (m)"].astype(float).to_numpy(),
                    ])
                    fig_ctc.add_trace(go.Scatter(
                        x=g["New Well MD (m)"],
                        y=g["Center Distance (m)"],
                        mode="lines",
                        name=str(well),
                        customdata=hover,
                        hovertemplate=(
                            f"<b>{well}</b><br>"
                            "New Well MD=%{x:.2f} m<br>"
                            "Offset Well MD=%{customdata[0]:.2f} m<br>"
                            "TVDSS=%{customdata[1]:.2f} m<br>"
                            "CtC=%{y:.2f} m<extra></extra>"
                        ),
                        line=dict(width=2.5, color=color_map.get(str(well))),
                    ))
                # Highlight and label the single minimum CtC across all offset wells.
                min_idx = plot_df["Center Distance (m)"].idxmin()
                min_row = plot_df.loc[min_idx]
                min_well = str(min_row["Offset Well"])
                fig_ctc.add_trace(go.Scatter(
                    x=[min_row["New Well MD (m)"]],
                    y=[min_row["Center Distance (m)"]],
                    mode="markers+text",
                    text=[f'Min CtC = {min_row["Center Distance (m)"]:.2f} m'],
                    textposition="top center",
                    marker=dict(size=8, color=color_map.get(min_well)),
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{min_well}</b><br>"
                        f"Min CtC={min_row['Center Distance (m)']:.2f} m<br>"
                        f"New Well MD={min_row['New Well MD (m)']:.2f} m<br>"
                        f"Offset Well MD={min_row['Offset Well MD (m)']:.2f} m<br>"
                        f"TVDSS={min_row['TVDSS (m)']:.2f} m<extra></extra>"
                    ),
                ))
                fig_ctc.update_layout(
                    title=dict(text="CENTER-TO-CENTER DISTANCE", x=0, xanchor="left"),
                    height=430,
                    margin=dict(l=55, r=15, t=55, b=55),
                    xaxis_title="New Well MD (m)",
                    yaxis_title="CtC (m)",
                    yaxis=dict(range=[0, _plot_ymax(plot_df["Center Distance (m)"], 100)]),
                    hovermode="closest",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_ctc, width="stretch", config={"displaylogo": False})

            with sf_col:
                st.subheader("6. SF Plot")
                fig_sf = go.Figure()
                sf_df = phase3_details.copy()
                sf_df["New Well MD (m)"] = pd.to_numeric(sf_df["New Well MD (m)"], errors="coerce")
                sf_df["Separation Factor"] = pd.to_numeric(sf_df["Separation Factor"], errors="coerce")
                sf_df = sf_df.dropna(subset=["New Well MD (m)", "Separation Factor"])
                for well, g in sf_df.groupby("Offset Well", sort=False):
                    g = g.sort_values("New Well MD (m)")
                    hover = np.column_stack([
                        g["Offset Well MD (m)"].astype(float).to_numpy(),
                        g["TVDSS (m)"].astype(float).to_numpy(),
                        g["Separation Factor"].astype(float).to_numpy(),
                    ])
                    fig_sf.add_trace(go.Scatter(
                        x=g["New Well MD (m)"],
                        y=g["Separation Factor"],
                        mode="lines",
                        name=str(well),
                        customdata=hover,
                        hovertemplate=(
                            f"<b>{well}</b><br>"
                            "New Well MD=%{x:.2f} m<br>"
                            "Offset Well MD=%{customdata[0]:.2f} m<br>"
                            "TVDSS=%{customdata[1]:.2f} m<br>"
                            "SF=%{y:.3f}<extra></extra>"
                        ),
                        line=dict(width=2.5, color=color_map.get(str(well))),
                    ))
                # Highlight and label the single minimum SF across all offset wells.
                min_idx = sf_df["Separation Factor"].idxmin()
                min_row = sf_df.loc[min_idx]
                min_well = str(min_row["Offset Well"])
                fig_sf.add_trace(go.Scatter(
                    x=[min_row["New Well MD (m)"]],
                    y=[min_row["Separation Factor"]],
                    mode="markers+text",
                    text=[f'Min SF = {min_row["Separation Factor"]:.2f}'],
                    textposition="top center",
                    marker=dict(size=8, color=color_map.get(min_well)),
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{min_well}</b><br>"
                        f"Min SF={min_row['Separation Factor']:.3f}<br>"
                        f"New Well MD={min_row['New Well MD (m)']:.2f} m<br>"
                        f"Offset Well MD={min_row['Offset Well MD (m)']:.2f} m<br>"
                        f"TVDSS={min_row['TVDSS (m)']:.2f} m<extra></extra>"
                    ),
                ))

                # Screening reference levels. Each level uses a distinct visual cue.
                fig_sf.add_hline(y=1.0, line_dash="dash", line_color="#d62728", annotation_text="SF = 1.0", annotation_position="bottom right")
                fig_sf.add_hline(y=1.5, line_dash="dash", line_color="#ff7f0e", annotation_text="SF = 1.5", annotation_position="top right")
                fig_sf.add_hline(y=3.0, line_dash="dash", line_color="#2ca02c", annotation_text="SF = 3.0", annotation_position="top left")
                fig_sf.update_layout(
                    title=dict(text="SEPARATION FACTOR", x=0, xanchor="left"),
                    height=430,
                    margin=dict(l=55, r=15, t=55, b=55),
                    xaxis_title="New Well MD (m)",
                    yaxis_title="SF",
                    yaxis=dict(range=[0, _plot_ymax(sf_df["Separation Factor"], 10, focus="min")]),
                    hovermode="closest",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_sf, width="stretch", config={"displaylogo": False})

        st.subheader("7. Detailed Screening Results")
        if not phase3_details.empty:
            detail_display = phase3_details.copy()
            detail_cols = [
                "TVDSS (m)",
                "New Well MD (m)",
                "Offset Well MD (m)",
                "Center Distance (m)",
                "New Well Azimuth Error (m)",
                "New Well Inclination Error (m)",
                "New Well Error Radius (m)",
                "Offset Well Azimuth Error (m)",
                "Offset Well Inclination Error (m)",
                "Offset Well Error Radius (m)",
                "Separation Factor",
            ]
            # Keep Offset Well first, followed by engineering values.
            shown_cols = ["Offset Well"] + detail_cols
            shown_cols = [c for c in shown_cols if c in detail_display.columns]
            detail_display = detail_display[shown_cols]
            for col in shown_cols[1:]:
                detail_display[col] = detail_display[col].map(
                    lambda x: f"{x:,.2f}" if np.isfinite(float(x)) else "∞"
                )
            st.dataframe(detail_display, width="stretch", hide_index=True)

            ac_csv = phase3_details.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Anti-Collision Screening CSV",
                data=ac_csv,
                file_name="preliminary_anti_collision_screening.csv",
                mime="text/csv",
                key="phase3_download_csv",
            )

            st.divider()
            st.subheader("8. Report")
            st.write("Enter the project/report information below, then generate the formal PDF report.")

            with st.expander("Project / Report Information", expanded=True):
                pi1, pi2 = st.columns(2)
                with pi1:
                    project_field = remembered_text("Project / Field Name", "project_field", "KKI Make-up Well Patuha 2026")
                    project_client = remembered_text("Client / Company", "project_client", "Geo Dipa Energi")
                    project_location = remembered_text("Location", "project_location", "Patuha, West Java")
                with pi2:
                    project_prepared = remembered_text("Prepared By", "project_prepared", "Rigsis Drilling Team")
                    project_new_well = remembered_text("New Well Name", "project_new_well", "PTH-V-7D")
                    project_report_no = remembered_text("Report Number", "project_report_no", "1")
                    project_revision = remembered_text("Revision", "project_revision", "0")

            include_survey_attachment = remembered_checkbox(
                "Include detailed survey data as an attachment in the PDF",
                "include_survey_attachment",
                True,
            )

            known_target = _known_design_target(
                st.session_state.get("p3_inputs") or {},
                st.session_state.get("p3_geom") or {},
            )
            target_token = ""
            if known_target is not None:
                target_token = (
                    f"{known_target['easting']:.3f}|{known_target['northing']:.3f}|{known_target['tvdss']:.3f}"
                )
            if st.session_state.get("_report_target_token") != target_token:
                st.session_state["_report_target_token"] = target_token
                st.session_state["report_use_design_target"] = known_target is not None
                if known_target is not None:
                    st.session_state["report_design_target_e"] = float(known_target["easting"])
                    st.session_state["report_design_target_n"] = float(known_target["northing"])
                    st.session_state["report_design_target_z"] = float(known_target["tvdss"])
            use_design_target = st.checkbox(
                "Use design subsurface target",
                key="report_use_design_target",
                help="The vertical view marks the survey point closest to this Easting, Northing and TVDSS. Turn this off to mark the last station.",
            )
            report_design_target = None
            if use_design_target:
                if "report_design_target_e" not in st.session_state:
                    st.session_state["report_design_target_e"] = float(known_target["easting"]) if known_target else 0.0
                    st.session_state["report_design_target_n"] = float(known_target["northing"]) if known_target else 0.0
                    st.session_state["report_design_target_z"] = float(known_target["tvdss"]) if known_target else 0.0
                dt1, dt2, dt3 = st.columns(3)
                with dt1:
                    design_target_e = st.number_input(
                        "Design Target Easting (m)", key="report_design_target_e", format="%.2f", step=1.0,
                    )
                with dt2:
                    design_target_n = st.number_input(
                        "Design Target Northing (m)", key="report_design_target_n", format="%.2f", step=1.0,
                    )
                with dt3:
                    design_target_z = st.number_input(
                        "Design Target TVDSS (mASL)", key="report_design_target_z", format="%.2f", step=1.0,
                    )
                report_design_target = {
                    "easting": float(design_target_e),
                    "northing": float(design_target_n),
                    "tvdss": float(design_target_z),
                }

            if st.button("Generate Preliminary Anti-Collision PDF Report", type="primary", width="stretch", key="generate_pdf_report"):
                try:
                    # Pull the actual Phase 2 design inputs saved when the trajectory was calculated.
                    p3_saved_inputs = st.session_state.get("p3_inputs", {})
                    report_project = {
                        "field": project_field,
                        "client": project_client,
                        "location": project_location,
                        "prepared_by": project_prepared,
                        "report_number": project_report_no,
                        "revision": project_revision,
                        "new_well": project_new_well,
                        "offset_rate_azi": st.session_state.get("offset_rate_azi", 15.0),
                        "offset_rate_inc": st.session_state.get("offset_rate_inc", 10.0),
                        "new_rate_azi": st.session_state.get("new_rate_azi", 15.0),
                        "new_rate_inc": st.session_state.get("new_rate_inc", 10.0),
                        "ground_level": p3_saved_inputs.get("Ground Level (mASL)", "—"),
                        "rig_elevation": p3_saved_inputs.get("Rig Elevation (m)", "—"),
                        "rkb_elevation": p3_saved_inputs.get("RKB Elevation (mASL)", "—"),
                        "trajectory_source": p3_saved_inputs.get("Trajectory source", ""),
                        "profile": p3_saved_inputs.get("Profile", ""),
                        "dor": p3_saved_inputs.get("DOR (deg/30m)", ""),
                        "final_inc": p3_saved_inputs.get("Final Inclination (deg)", ""),
                        "nudge": p3_saved_inputs.get("Nudging", ""),
                        "design_markers": st.session_state.get("p3_info") or {},
                    }
                    # New Well trajectory values used by the report.
                    if not p3_detailed.empty:
                        report_project.update({
                            "new_well": project_new_well,
                            "target_n": p3_saved_inputs.get("Target Northing (m)", float(p3_detailed["Northing"].iloc[-1])),
                            "target_e": p3_saved_inputs.get("Target Easting (m)", float(p3_detailed["Easting"].iloc[-1])),
                            "target_depth": p3_saved_inputs.get("Target Depth (mASL)", float(p3_detailed["TVDSS"].iloc[-1])),
                        })
                    if report_design_target is not None:
                        report_project["design_target"] = report_design_target
                        report_project["target_e"] = report_design_target["easting"]
                        report_project["target_n"] = report_design_target["northing"]
                        report_project["target_depth"] = report_design_target["tvdss"]
                    pdf_bytes = generate_pdf_report(
                        report_project,
                        st.session_state["result"],
                        p3_detailed,
                        uresult,
                        phase3_summary,
                        phase3_details,
                        include_survey_attachment=include_survey_attachment,
                        design_target=report_design_target,
                    )
                    st.session_state["pdf_report_bytes"] = pdf_bytes
                    st.success("PDF report berhasil dibuat.")
                except Exception as exc:
                    st.error(f"PDF report tidak dapat dibuat: {exc}")

            if "pdf_report_bytes" in st.session_state:
                st.download_button(
                    "Download PDF Report",
                    data=st.session_state["pdf_report_bytes"],
                    file_name="preliminary_anti_collision_assessment.pdf",
                    mime="application/pdf",
                    key="download_pdf_report",
                    width="stretch",
                )

    st.caption(
        "This prototype is for preliminary screening only. Final anti-collision "
        "verification, survey error model and operational acceptance remain the "
        "responsibility of the directional drilling contractor."
    )

