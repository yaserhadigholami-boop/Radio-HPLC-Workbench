"""Radio-HPLC Workbench: interactive peak detection, integration and reporting.

Research-use analytical helper. It does not establish chemical identity or replace
validated QC methods, system suitability, recovery studies, or authorised release.
"""
from __future__ import annotations

from datetime import datetime, date, time as dt_time
from io import BytesIO, StringIO
from pathlib import Path
import math
import re
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks, peak_widths, savgol_filter
from scipy.integrate import trapezoid
from scipy import sparse
from scipy.sparse.linalg import spsolve

APP_TITLE = "Radio-HPLC Workbench"

# Half-lives are stored in minutes so the same selected isotope is used throughout
# chromatogram decay correction and the activity-based isolated-yield calculation.
ISOTOPES_MIN = {
    "Ga-68": 67.71,
    "F-18": 109.77,
    "C-11": 20.38,
    "Zr-89": 78.4 * 60.0,
    "Cu-64": 12.70 * 60.0,
    "Lu-177": 6.647 * 24.0 * 60.0,
}


def read_allinone_rtf(uploaded_file) -> tuple[pd.DataFrame, str]:
    """Extract the semicolon-delimited time-series table embedded in an AllinOne RTF report."""
    raw = uploaded_file.getvalue()
    text = raw.decode("utf-8", errors="ignore")
    # The AllinOne report stores the CSV table as text inside the RTF second page.
    marker = re.search(r"Date;[^\r\n]+", text)
    if marker is None:
        raise ValueError("No embedded 'Date;...' CSV table was found in this RTF report.")
    header = marker.group(0).replace(r"\line", "").strip()
    tail = text[marker.end():]
    # Most readings end with the RTF control word \line, but the final
    # reading in the supplied report ends with \cell instead. Capture both
    # terminators so the last timestamped measurement is not silently lost.
    row_matches = re.findall(
        r"(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2};[^\r\n]*?)(?=\\(?:line|cell))",
        tail,
        flags=re.MULTILINE,
    )
    if not row_matches:
        # Fallback for exports where rows are represented as literal newlines.
        row_matches = re.findall(
            r"(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2};[^\r\n]+)",
            tail,
            flags=re.MULTILINE,
        )
    if not row_matches:
        raise ValueError("The RTF report contains a CSV header, but no timestamped measurement rows were extracted.")
    csv_text = header.rstrip(";") + "\n" + "\n".join(row.rstrip(";") for row in row_matches)
    df = pd.read_csv(StringIO(csv_text), sep=";", engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    if "Date" not in df.columns:
        raise ValueError("The embedded AllinOne data table does not contain a Date column.")
    df["Date"] = pd.to_datetime(df["Date"], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["Date"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid timestamp rows were found in the RTF report.")
    elapsed_s = (df["Date"] - df["Date"].iloc[0]).dt.total_seconds()
    df.insert(1, "Elapsed time (min)", elapsed_s / 60.0)
    df.insert(2, "Elapsed time (s)", elapsed_s)
    # Treat instrument channel IDs as text labels, but retain numeric measurements.
    for col in df.columns[3:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    duration_match = re.search(r"Synthesis\s+duration:\s*\\cell\}\s*\\ql\{[^}]*?(\d+)h\s*(\d+)min\s*(\d+)\s*sec", text, flags=re.IGNORECASE | re.DOTALL)
    if duration_match:
        hours, minutes, seconds = (int(v) for v in duration_match.groups())
        df.attrs["reported_synthesis_duration_min"] = hours * 60.0 + minutes + seconds / 60.0
    timestamp_fields = [
        ("Start of Production", "production_start_datetime"),
        ("End of Production", "production_end_datetime"),
        ("Start of Synthesis (SoS)", "synthesis_start_datetime"),
        ("End of Synthesis (EoS)", "synthesis_end_datetime"),
    ]
    for label, attr in timestamp_fields:
        match = re.search(re.escape(label) + r":\s*\\cell\}\s*\\ql\{[^}]*?(\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}:\d{2})", text,
                          flags=re.IGNORECASE | re.DOTALL)
        if match:
            try:
                df.attrs[attr] = datetime.strptime(match.group(1), "%d/%m/%Y %H:%M:%S")
            except ValueError:
                pass

    # The report's activity fields may be blank placeholders (as in the supplied
    # 18F MGX-38 report). When numeric values are present in future reports, capture
    # them; never infer activity from the HPLC detector trace.
    def _numeric_value_after_cell(label: str):
        cell_match = re.search(
            re.escape(label) + r":\\cell\}\s*\\ql\{([^}]*)\\cell\}",
            text, flags=re.IGNORECASE | re.DOTALL,
        )
        if not cell_match:
            return None
        cell = cell_match.group(1)
        visible = re.sub(r"\\'[0-9a-fA-F]{2}", "", cell)
        visible = re.sub(r"\\[A-Za-z]+-?\d*\s?", "", visible)
        visible = visible.replace("\\~", " ").strip()
        # Dotted placeholders intentionally do not parse as numeric values.
        if re.fullmatch(r"[.\s]*", visible):
            return None
        number_match = re.search(r"(?<![A-Za-z])([0-9]+(?:[.,][0-9]+)?)", visible)
        if not number_match:
            return None
        try:
            return float(number_match.group(1).replace(",", "."))
        except ValueError:
            return None

    df.attrs["reported_starting_activity_mbq"] = _numeric_value_after_cell("Starting Activity*")
    df.attrs["reported_final_product_activity_mbq"] = _numeric_value_after_cell("Final Product Activity*")
    df.attrs["reported_final_product_volume_ml"] = _numeric_value_after_cell("Final Product Volume")

    sos = df.attrs.get("synthesis_start_datetime")
    eos = df.attrs.get("synthesis_end_datetime")
    if isinstance(sos, datetime) and isinstance(eos, datetime) and eos > sos:
        df.attrs["reported_synthesis_window_min"] = (eos - sos).total_seconds() / 60.0
    return df, "AllinOne RTF report (embedded CSV table)"


def rolling_quantile_baseline(y: np.ndarray, window_points: int = 101, quantile: float = 0.10) -> np.ndarray:
    """Rolling lower-quantile baseline for locally varying backgrounds."""
    window_points = max(5, int(window_points))
    if window_points % 2 == 0:
        window_points += 1
    series = pd.Series(np.asarray(y, dtype=float))
    baseline = series.rolling(window_points, center=True, min_periods=1).quantile(float(quantile))
    # Fill edge gaps robustly and keep the estimate at or below the local signal envelope.
    return baseline.interpolate(limit_direction="both").to_numpy(dtype=float)


def prepare_allinone_analysis_input(source_df: pd.DataFrame, signal_col: str) -> pd.DataFrame:
    """Build the canonical two-column chromatogram used by every analysis step.

    This is the same transformation used for the user's manually prepared Excel:
    elapsed time from the first instrument timestamp (minutes) plus the selected
    raw radioactivity channel. No smoothing, baseline subtraction or decay
    correction is performed at import.
    """
    required = {"Date", "Elapsed time (min)", signal_col}
    missing = required.difference(source_df.columns)
    if missing:
        raise ValueError(f"AllinOne report is missing required import fields: {', '.join(sorted(missing))}")
    out = pd.DataFrame({
        "Time (min)": pd.to_numeric(source_df["Elapsed time (min)"], errors="coerce"),
        "Radioactivity (MBq/mL)": pd.to_numeric(source_df[signal_col], errors="coerce"),
    })
    valid = np.isfinite(out["Time (min)"].to_numpy(dtype=float)) & np.isfinite(
        out["Radioactivity (MBq/mL)"].to_numpy(dtype=float)
    )
    out = out.loc[valid].reset_index(drop=True)
    if len(out) < 2:
        raise ValueError(f"Channel {signal_col} contains fewer than two valid time/radioactivity measurements.")
    # Preserve the first acquisition as t=0, and sort consistently by elapsed time.
    out["Time (min)"] = out["Time (min)"] - float(out["Time (min)"].iloc[0])
    out = out.sort_values("Time (min)", kind="stable").reset_index(drop=True)
    if np.any(np.diff(out["Time (min)"].to_numpy(dtype=float)) <= 0):
        raise ValueError("AllinOne elapsed times must be strictly increasing and non-duplicated.")
    return out


def prepare_tabular_analysis_input(source_df: pd.DataFrame, time_col: str,
                                   signal_col: str, time_unit: str) -> pd.DataFrame:
    """Normalise a user-supplied Excel/CSV trace to the same canonical schema."""
    raw_t = pd.to_numeric(source_df[time_col], errors="coerce").to_numpy(dtype=float)
    raw_y = pd.to_numeric(source_df[signal_col], errors="coerce").to_numpy(dtype=float)
    if time_unit == "s":
        raw_t = raw_t / 60.0
    valid = np.isfinite(raw_t) & np.isfinite(raw_y)
    out = pd.DataFrame({"Time (min)": raw_t[valid], "Radioactivity (MBq/mL)": raw_y[valid]})
    out = out.sort_values("Time (min)", kind="stable").reset_index(drop=True)
    if len(out) < 2:
        raise ValueError("At least two valid time/radioactivity rows are required.")
    # Normalise the trace to the first valid measurement, as with AllinOne input.
    out["Time (min)"] = out["Time (min)"] - float(out["Time (min)"].iloc[0])
    if np.any(np.diff(out["Time (min)"].to_numpy(dtype=float)) <= 0):
        raise ValueError("Time values must be strictly increasing and non-duplicated.")
    return out


def read_chromatogram(uploaded_file) -> tuple[pd.DataFrame, str]:
    name = uploaded_file.name
    suffix = Path(name).suffix.lower()
    uploaded_file.seek(0)
    if suffix == ".rtf":
        return read_allinone_rtf(uploaded_file)
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        df = pd.read_excel(uploaded_file, sheet_name=0)
        sheet_name = "First worksheet"
    elif suffix in {".csv", ".txt"}:
        raw = uploaded_file.getvalue()
        try:
            df = pd.read_csv(BytesIO(raw), sep=None, engine="python", comment="#")
        except Exception:
            df = pd.read_csv(BytesIO(raw), comment="#")
        sheet_name = "Delimited text"
    else:
        raise ValueError("Please upload an AllinOne RTF report, Excel (.xlsx/.xls), or CSV/TXT file.")
    if df.empty or len(df.columns) < 2:
        raise ValueError("The file needs at least two columns: time and radioactivity.")
    return df, sheet_name


def asls_baseline(y: np.ndarray, lam: float = 1e6, p: float = 0.01, niter: int = 10) -> np.ndarray:
    """Asymmetric least-squares baseline (Eilers & Boelens family of methods)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 5:
        return np.full(n, np.nanmin(y))
    d = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    penalty = lam * (d.T @ d)
    w = np.ones(n)
    z = np.zeros(n)
    for _ in range(niter):
        wmat = sparse.spdiags(w, 0, n, n)
        z = spsolve(wmat + penalty, w * y)
        w = p * (y > z) + (1.0 - p) * (y < z)
    return np.asarray(z)


def smooth_signal(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 3:
        return np.asarray(y, dtype=float).copy()
    window = min(window, len(y) if len(y) % 2 else len(y) - 1)
    if window < 5:
        return np.asarray(y, dtype=float).copy()
    if window % 2 == 0:
        window += 1
    return savgol_filter(np.asarray(y, dtype=float), window_length=window, polyorder=2)


def estimate_peaks(t: np.ndarray, signal: np.ndarray, prominence: float,
                   min_distance_min: float) -> pd.DataFrame:
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    distance_pts = max(1, int(round(min_distance_min / dt)))
    safe_signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    if len(safe_signal) < 3 or float(np.ptp(safe_signal)) <= np.finfo(float).eps:
        return pd.DataFrame(columns=["Peak ID", "Peak label", "RT (min)", "Height", "Prominence",
                                     "FWHM (min)", "Start (min)", "End (min)",
                                     "Include in total", "Area", "Area (%)", "Reference match"])
    pk, props = find_peaks(safe_signal, prominence=max(0.0, prominence), distance=distance_pts)
    if len(pk) == 0:
        return pd.DataFrame(columns=["Peak ID", "Peak label", "RT (min)", "Height", "Prominence",
                                     "FWHM (min)", "Start (min)", "End (min)",
                                     "Include in total", "Area", "Area (%)", "Reference match"])
    widths = peak_widths(safe_signal, pk, rel_height=0.5)
    rows = []
    left_bases = props.get("left_bases", pk)
    right_bases = props.get("right_bases", pk)
    for i, pidx in enumerate(pk):
        # Integration boundaries use neighbouring local minima where available;
        # FWHM is retained as a peak-shape metric, not treated as the full area.
        if i > 0:
            lo = int(pk[i - 1] + np.argmin(safe_signal[pk[i - 1]:pidx + 1]))
        else:
            lo = int(left_bases[i])
        if i < len(pk) - 1:
            hi = int(pidx + np.argmin(safe_signal[pidx:pk[i + 1] + 1]))
        else:
            hi = int(right_bases[i])
        lo = max(0, min(lo, int(pidx)))
        hi = min(len(t) - 1, max(hi, int(pidx)))
        rows.append({
            "Peak ID": f"P{i+1}",
            "Peak label": f"Peak {i+1}",
            "RT (min)": float(t[pidx]),
            "Height": float(signal[pidx]),
            "Prominence": float(props["prominences"][i]),
            "FWHM (min)": float(np.interp(widths[3][i], np.arange(len(t)), t) - np.interp(widths[2][i], np.arange(len(t)), t)),
            "FWHM start (min)": float(np.interp(widths[2][i], np.arange(len(t)), t)),
            "FWHM end (min)": float(np.interp(widths[3][i], np.arange(len(t)), t)),
            "Start (min)": float(t[lo]),
            "End (min)": float(t[hi]),
            "Include in total": True,
            "Area": 0.0,
            "Area (%)": 0.0,
            "Reference match": "Not assessed",
        })
    return pd.DataFrame(rows)


def integrate_window(t: np.ndarray, signal: np.ndarray, start: float, end: float) -> float:
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        return 0.0
    mask = (t >= start) & (t <= end)
    tx = t[mask]
    sy = signal[mask]
    if len(tx) < 2:
        # Include interpolated boundary points when a window is narrower than one sample.
        tx = np.array([start, end], dtype=float)
        sy = np.interp(tx, t, signal)
    else:
        if tx[0] > start:
            tx = np.insert(tx, 0, start)
            sy = np.insert(sy, 0, np.interp(start, t, signal))
        if tx[-1] < end:
            tx = np.append(tx, end)
            sy = np.append(sy, np.interp(end, t, signal))
    return max(0.0, float(trapezoid(sy, tx)))


def build_manual_format_excel(time_min: np.ndarray, radioactivity: np.ndarray) -> bytes:
    """Create the same compact two-column workbook as the user's manual template.

    The sheet is deliberately limited to the original raw time and detector
    values. It does not apply baseline correction, smoothing, or decay correction.
    """
    from openpyxl import Workbook
    from openpyxl.chart import ScatterChart, Reference, Series

    x = np.asarray(time_min, dtype=float)
    y = np.asarray(radioactivity, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2:
        raise ValueError("At least two valid time/radioactivity measurements are needed to create the Excel chromatogram.")
    x = x - x[0]
    order = np.argsort(x)
    x, y = x[order], y[order]

    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(["Time (min)", "Radioactivity (MBq/mL)"])
    for tx, sy in zip(x, y):
        ws.append([float(tx), float(sy)])

    # Match the supplied manually prepared workbook's compact column widths.
    ws.column_dimensions["A"].width = 12.0
    ws.column_dimensions["B"].width = 21.71

    # Reproduce its smooth XY scatter chart using columns A and B.
    chart = ScatterChart()
    chart.scatterStyle = "smoothMarker"
    chart.width = 15
    chart.height = 7.5
    xvalues = Reference(ws, min_col=1, min_row=2, max_row=ws.max_row)
    yvalues = Reference(ws, min_col=2, min_row=2, max_row=ws.max_row)
    series = Series(yvalues, xvalues, title_from_data=False)
    series.smooth = True
    chart.series.append(series)
    ws.add_chart(chart, "D3")

    out = BytesIO()
    wb.save(out)
    return out.getvalue()


def build_excel(raw_df: pd.DataFrame, analysis_df: pd.DataFrame,
                peak_df: pd.DataFrame, metadata: dict) -> bytes:
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        raw_df.to_excel(writer, sheet_name="Raw data", index=False)
        analysis_df.to_excel(writer, sheet_name="Processed trace", index=False)
        peak_df.to_excel(writer, sheet_name="Peak results", index=False)
        pd.DataFrame([metadata]).to_excel(writer, sheet_name="Analysis settings", index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 2, 12), 34)
    return out.getvalue()


def build_pdf(plot_png: bytes | None, peaks: pd.DataFrame, summary: dict,
              metadata: dict, notes: list[str]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
    out = BytesIO()
    doc = SimpleDocTemplate(out, pagesize=landscape(A4), rightMargin=14*mm, leftMargin=14*mm,
                            topMargin=12*mm, bottomMargin=12*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=10))
    story = [Paragraph("Radio-HPLC analysis report", styles["Title"]),
             Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]),
             Spacer(1, 4*mm)]
    info = [["File", str(metadata.get("File", "")), "Time range", str(metadata.get("Time range", ""))],
            ["Signal column", str(metadata.get("Signal column", "")), "Baseline", str(metadata.get("Baseline", ""))],
            ["Peak detection", str(metadata.get("Peak detection", "")), "Isotope / decay", str(metadata.get("Radionuclide", "") + " / " + metadata.get("Decay correction", "Off"))]]
    it = Table(info, colWidths=[28*mm, 80*mm, 30*mm, 100*mm])
    it.setStyle(TableStyle([("BACKGROUND", (0,0), (0,-1), colors.whitesmoke),
                            ("BACKGROUND", (2,0), (2,-1), colors.whitesmoke),
                            ("GRID", (0,0), (-1,-1), .3, colors.lightgrey),
                            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
                            ("FONTSIZE", (0,0), (-1,-1), 8)]))
    story += [it, Spacer(1, 4*mm)]
    sm = [["Detected peaks", str(summary.get("Detected peaks", 0)), "Product peak", str(summary.get("Product peak", "Not assigned")),
           str(summary.get("Chromatographic metric", "Product area share")), str(summary.get("Chromatographic product fraction", "Not calculated"))],
          ["Activity yield (AY)", str(summary.get("Activity yield", "Not calculated")), "Decay-corrected RCY",
           str(summary.get("Decay-corrected RCY", "Not calculated")), "Sample stage", str(metadata.get("Sample stage", "Not specified"))]]
    stbl = Table(sm, colWidths=[30*mm, 18*mm, 25*mm, 45*mm, 45*mm, 30*mm])
    stbl.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.whitesmoke),
                              ("GRID", (0,0), (-1,-1), .3, colors.lightgrey),
                              ("FONTSIZE", (0,0), (-1,-1), 8)]))
    story += [stbl, Spacer(1, 4*mm)]
    if plot_png:
        img = Image(BytesIO(plot_png), width=255*mm, height=83*mm)
        story += [img, Spacer(1, 3*mm)]
    if not peaks.empty:
        cols = ["Peak ID", "Peak label", "RT (min)", "FWHM (min)", "Start (min)", "End (min)", "Area", "Area (%)", "Include in total"]
        data = [[str(c) for c in cols]]
        for _, r in peaks.iterrows():
            data.append([str(r.get(c, "")) if not isinstance(r.get(c), (float, np.floating))
                         else (f"{r.get(c):.4g}" if np.isfinite(r.get(c)) else "") for c in cols])
        tbl = Table(data, repeatRows=1)
        tbl.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e9eef5")),
                                 ("GRID", (0,0), (-1,-1), .25, colors.lightgrey),
                                 ("FONTSIZE", (0,0), (-1,-1), 7),
                                 ("VALIGN", (0,0), (-1,-1), "MIDDLE")]))
        story += [tbl, Spacer(1, 3*mm)]
    story.append(Paragraph("Interpretation and limitations", styles["Heading2"]))
    for n in notes:
        story.append(Paragraph("- " + n, styles["SmallNote"]))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph("This report is an analytical aid for research use. It does not establish chemical identity, validate the method, demonstrate total activity recovery, or authorise batch release. Verify peak assignments, integration limits, detector delay, baseline, decay correction and method suitability independently.", styles["SmallNote"]))
    doc.build(story)
    return out.getvalue()




def chromatographic_peak_shape_metrics(t: np.ndarray, signal: np.ndarray, rt: float,
                                        fwhm: float, start: float | None = None,
                                        end: float | None = None) -> dict:
    """Estimate peak asymmetry at 10% height and Gaussian-equivalent plate number.

    Asymmetry is b/a at 10% peak height, where a and b are the distances from
    the apex to the leading/trailing crossings. N=5.54*(tR/FWHM)^2 assumes a
    Gaussian peak. These are descriptive estimates, not validated USP system
    suitability results for strongly asymmetric or overlapping peaks.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(signal, dtype=float)
    out = {"Asymmetry (b/a, 10%)": np.nan, "Tailing factor (10%)": np.nan,
           "Plate number N (Gaussian/FWHM)": np.nan,
           "Estimated baseline width (min)": np.nan}
    if len(t) < 3 or len(t) != len(y) or not np.isfinite(rt) or not np.isfinite(fwhm) or fwhm <= 0:
        return out
    lo = float(start) if start is not None and np.isfinite(start) else max(float(t[0]), rt - 4*fwhm)
    hi = float(end) if end is not None and np.isfinite(end) else min(float(t[-1]), rt + 4*fwhm)
    if hi <= lo:
        return out
    mask = (t >= lo) & (t <= hi) & np.isfinite(y)
    ids = np.flatnonzero(mask)
    if len(ids) < 3:
        return out
    local = y[ids]
    apex_local = int(np.nanargmax(local))
    apex_idx = int(ids[apex_local])
    # Estimate the local baseline using the edges of the selected peak window.
    edge_n = max(1, min(5, len(local)//4))
    edge_vals = np.r_[local[:edge_n], local[-edge_n:]]
    base = float(np.nanmedian(edge_vals))
    apex = float(y[apex_idx])
    amplitude = apex - base
    if not np.isfinite(amplitude) or amplitude <= 0:
        return out
    level = base + 0.10 * amplitude

    left_cross = np.nan
    for j in range(apex_idx, ids[0], -1):
        y1, y0 = y[j], y[j-1]
        if np.isfinite(y1) and np.isfinite(y0) and y0 <= level <= y1:
            frac = 0.0 if y1 == y0 else (level-y0)/(y1-y0)
            left_cross = float(t[j-1] + frac*(t[j]-t[j-1]))
            break
    right_cross = np.nan
    for j in range(apex_idx, ids[-1]):
        y0, y1 = y[j], y[j+1]
        if np.isfinite(y1) and np.isfinite(y0) and y0 >= level >= y1:
            frac = 0.0 if y1 == y0 else (level-y0)/(y1-y0)
            right_cross = float(t[j] + frac*(t[j+1]-t[j]))
            break
    if np.isfinite(left_cross) and np.isfinite(right_cross):
        a = float(t[apex_idx] - left_cross)
        b = float(right_cross - t[apex_idx])
        if a > 0 and b > 0:
            out["Asymmetry (b/a, 10%)"] = b/a
            out["Tailing factor (10%)"] = (a+b)/(2*a)
    if rt > 0:
        out["Plate number N (Gaussian/FWHM)"] = 5.54 * (rt/fwhm)**2
    out["Estimated baseline width (min)"] = 1.699 * fwhm
    return out


def split_gaussian_peak(x: np.ndarray, center: float, fwhm: float,
                        height: float, tailing_factor: float = 1.0) -> np.ndarray:
    """Simple asymmetric Gaussian-like peak; tailing_factor >1 broadens right side."""
    x = np.asarray(x, dtype=float)
    fwhm = max(float(fwhm), 1e-9)
    height = max(float(height), 0.0)
    tf = float(np.clip(tailing_factor, 0.3, 4.0))
    half_left = fwhm/(1.0+tf)
    half_right = fwhm*tf/(1.0+tf)
    sigma_left = max(half_left/1.1774100225, 1e-9)
    sigma_right = max(half_right/1.1774100225, 1e-9)
    sigma = np.where(x < center, sigma_left, sigma_right)
    return height * np.exp(-0.5*((x-float(center))/sigma)**2)


def van_deemter_height(u: np.ndarray, A_mm: float, B_mm2_s: float, C_s: float) -> np.ndarray:
    """Van Deemter plate-height model H=A+B/u+C*u (units yield mm)."""
    u = np.asarray(u, dtype=float)
    safe_u = np.maximum(u, 1e-12)
    return float(A_mm) + float(B_mm2_s)/safe_u + float(C_s)*safe_u


def vanthoff_retention_time(t_r_ref: float, t0: float, temp_ref_c: float,
                            temp_scenario_c: float, delta_h_kj_mol: float) -> float:
    """Illustrative Van't Hoff retention shift for one analyte.

    delta_h is the signed apparent enthalpy of retention. A measured dead time
    and analyte-specific fitted enthalpy are required for quantitative use.
    """
    gas_constant = 8.314462618
    if t0 <= 0 or t_r_ref <= t0:
        raise ValueError("Reference retention time must be greater than a positive column dead time.")
    tref = float(temp_ref_c) + 273.15
    tnew = float(temp_scenario_c) + 273.15
    if tref <= 0 or tnew <= 0:
        raise ValueError("Temperatures must be above absolute zero.")
    k_ref = (float(t_r_ref)-float(t0))/float(t0)
    exponent = -(float(delta_h_kj_mol)*1000.0/gas_constant)*(1.0/tnew-1.0/tref)
    # Limit exponent to avoid overflow in exploratory sliders.
    k_new = k_ref * math.exp(float(np.clip(exponent, -50, 50)))
    return float(t0*(1.0+k_new))


def chromatographic_run_peaks(run_t: np.ndarray, run_y: np.ndarray,
                              prominence_pct: float = 2.0,
                              min_distance_min: float = 0.15) -> pd.DataFrame:
    """Standardised automatic peak summary for optional multi-run comparison."""
    run_t = np.asarray(run_t, dtype=float)
    run_y = np.asarray(run_y, dtype=float)
    if len(run_t) < 10 or len(run_t) != len(run_y):
        return pd.DataFrame()
    base = asls_baseline(run_y, lam=1e6, p=0.01)
    corrected_run = run_y-base
    smoothed = smooth_signal(corrected_run, 7)
    prom = max(0.0, float(np.nanpercentile(smoothed, 99)-np.nanpercentile(smoothed, 1))*float(prominence_pct)/100.0)
    peaks_run = estimate_peaks(run_t, smoothed, prom, min_distance_min)
    if peaks_run.empty:
        return peaks_run
    areas = []
    metric_rows = []
    for _, p in peaks_run.iterrows():
        start, end = float(p["Start (min)"]), float(p["End (min)"])
        areas.append(integrate_window(run_t, corrected_run, start, end))
        metric_rows.append(chromatographic_peak_shape_metrics(run_t, corrected_run,
                          float(p["RT (min)"],), float(p["FWHM (min)"],), start, end))
    peaks_run["Area"] = areas
    peaks_run = pd.concat([peaks_run.reset_index(drop=True), pd.DataFrame(metric_rows)], axis=1)
    return peaks_run

GAS_CONSTANT = 8.314462618  # J mol-1 K-1
AVOGADRO = 6.02214076e23

def arrhenius_relative_factor(ea_kj_mol: float, temp_c: float, ref_temp_c: float) -> float:
    """Rate multiplier relative to reference temperature using Arrhenius equation."""
    t = float(temp_c) + 273.15
    tr = float(ref_temp_c) + 273.15
    if t <= 0 or tr <= 0:
        raise ValueError("Temperature must be above absolute zero.")
    return float(np.exp(-(float(ea_kj_mol) * 1000.0 / GAS_CONSTANT) * (1.0 / t - 1.0 / tr)))


def calibrated_first_order_rcy(temp_c: float, reaction_time_min: float,
                               baseline_temp_c: float, baseline_time_min: float,
                               baseline_rcy_pct: float, ea_kj_mol: float,
                               max_rcy_pct: float = 100.0) -> float:
    """Empirical first-order approach-to-plateau, calibrated to a measured baseline RCY."""
    t0 = max(float(baseline_time_min), 1e-9)
    rmax = min(max(float(max_rcy_pct), 0.01), 100.0)
    raw_r0 = max(float(baseline_rcy_pct), 0.0)
    if raw_r0 <= 0:
        return 0.0
    if raw_r0 >= rmax - 1e-10:
        # The measured baseline is already at the assumed ceiling; a finite
        # first-order rate cannot be identified from that single point.
        return float(rmax)
    r0 = min(raw_r0, rmax * 0.999999)
    k_ref = -math.log(1.0 - r0 / rmax) / t0
    k_now = k_ref * arrhenius_relative_factor(ea_kj_mol, temp_c, baseline_temp_c)
    value = rmax * (1.0 - math.exp(-k_now * max(float(reaction_time_min), 0.0)))
    return float(np.clip(value, 0.0, 100.0))


def calibrated_competing_pathway_rcp(temp_c: float, reaction_time_min: float,
                                     baseline_temp_c: float, baseline_time_min: float,
                                     baseline_rcp_pct: float, delta_ea_kj_mol: float,
                                     degradation_k_ref_min: float = 0.0,
                                     degradation_ea_kj_mol: float = 0.0) -> float:
    """Competitive product/impurity selectivity calibrated to measured baseline RCP.

    Temperature shifts the product/impurity rate-constant ratio through delta-Ea.
    Optional first-order product degradation lowers the product fraction for longer
    reaction holds. Both sensitivities are assumptions to be fitted to tracer-specific
    time-course data; zero degradation means parallel-pathway selectivity is time-invariant.
    """
    p0 = float(np.clip(float(baseline_rcp_pct) / 100.0, 1e-6, 1.0 - 1e-6))
    odds0 = p0 / (1.0 - p0)
    t = float(temp_c) + 273.15
    tr = float(baseline_temp_c) + 273.15
    delta_ea = float(delta_ea_kj_mol) * 1000.0
    log_odds = math.log(odds0) - (delta_ea / GAS_CONSTANT) * (1.0 / t - 1.0 / tr)
    dt = max(float(reaction_time_min) - float(baseline_time_min), 0.0)
    if degradation_k_ref_min > 0 and dt > 0:
        kdeg = float(degradation_k_ref_min) * arrhenius_relative_factor(degradation_ea_kj_mol, temp_c, baseline_temp_c)
        log_odds -= kdeg * dt
    # Stable logistic transform.
    if log_odds >= 0:
        p = 1.0 / (1.0 + math.exp(-min(log_odds, 700.0)))
    else:
        e = math.exp(max(log_odds, -700.0))
        p = e / (1.0 + e)
    return float(np.clip(p * 100.0, 0.0, 100.0))


def product_activity_from_vial(total_activity_mbq: float, rcp_pct: float | None,
                                already_product_specific: bool) -> float:
    """Return product-attributable activity, applying RCP only when appropriate."""
    a = max(float(total_activity_mbq), 0.0)
    if already_product_specific:
        return a
    if rcp_pct is None:
        raise ValueError("A valid RCP is required when starting from total formulation activity.")
    return a * float(np.clip(rcp_pct, 0.0, 100.0)) / 100.0


def decay_corrected_rcy(start_activity_mbq: float, recovered_product_activity_mbq: float,
                         elapsed_min: float, half_life_min: float) -> float:
    """Calculate activity-based RCY with both activities referred to the start time.

    recovered_product_activity_mbq must already be product-specific. If a total
    formulation activity is entered, apply the validated final-vial RCP once
    before calling this function.
    """
    start = float(start_activity_mbq)
    recovered = float(recovered_product_activity_mbq)
    elapsed = float(elapsed_min)
    half_life = float(half_life_min)
    if start <= 0:
        raise ValueError("Starting activity must be greater than zero MBq.")
    if recovered < 0:
        raise ValueError("Recovered product activity cannot be negative.")
    if elapsed < 0:
        raise ValueError("Recovered activity reference time cannot precede starting activity reference time.")
    if half_life <= 0:
        raise ValueError("Radionuclide half-life must be greater than zero.")
    return recovered * 2.0 ** (elapsed / half_life) / start * 100.0


def molar_and_specific_activity(activity_mbq: float, mass_ug: float,
                                molecular_weight_g_mol: float) -> dict:
    """Calculate molar activity and mass-specific activity from measured compound mass."""
    a_gbq = max(float(activity_mbq), 0.0) / 1000.0
    m_ug = float(mass_ug)
    mw = float(molecular_weight_g_mol)
    if m_ug <= 0 or mw <= 0:
        raise ValueError("Measured tracer mass and molecular mass must both be positive.")
    n_umol = m_ug / mw  # 1 ug / (g mol-1) numerically equals umol.
    mass_mg = m_ug / 1000.0
    return {
        "amount_umol": n_umol,
        "molar_activity_GBq_per_umol": a_gbq / n_umol,
        "specific_activity_GBq_per_mg": a_gbq / mass_mg,
    }

st.set_page_config(page_title=APP_TITLE, page_icon="🧪", layout="wide")

# -----------------------------------------------------------------------------
# Visual presentation layer (v15)
# Dark radiochemistry theme. Styling only; analytical calculations are unchanged.
# -----------------------------------------------------------------------------
import plotly.io as pio
pio.templates.default = "plotly_dark"

st.markdown("""
<style>
:root {
  --rh-bg: #07111f;
  --rh-bg-2: #0a1728;
  --rh-surface: #101f33;
  --rh-surface-2: #152840;
  --rh-surface-3: #1b334d;
  --rh-border: #29435d;
  --rh-text: #edf5ff;
  --rh-muted: #b8c8da;
  --rh-subtle: #91a8bf;
  --rh-teal: #39e0c4;
  --rh-cyan: #5bc8ff;
  --rh-blue: #68aaff;
  --rh-purple: #b69aff;
  --rh-amber: #ffd166;
  --rh-green: #67e8a5;
  --rh-red: #ff8585;
}

.stApp {
  background:
    radial-gradient(ellipse at 12% 0%, rgba(36, 105, 145, .19), transparent 38%),
    radial-gradient(ellipse at 88% 3%, rgba(23, 146, 131, .13), transparent 34%),
    linear-gradient(180deg, var(--rh-bg) 0%, #091625 55%, #07111f 100%);
  color: var(--rh-text);
}
.block-container {
  max-width: 1700px;
  padding-top: 1.35rem;
  padding-bottom: 3rem;
}

/* Typography: high contrast on all dark surfaces. */
html, body, [class*="css"], p, li, label, small,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] {
  color: var(--rh-text);
}
h1, h2, h3 {
  color: #f5f9ff !important;
  letter-spacing: -.025em;
  font-weight: 780 !important;
}
h1 { text-shadow: 0 0 24px rgba(91, 200, 255, .13); }
h4, h5, h6 { color: #bceee8 !important; font-weight: 720 !important; }
[data-testid="stCaptionContainer"] p,
.stCaption, .stMarkdown small {
  color: var(--rh-muted) !important;
}
code, pre { color: #d9f4ff !important; }

/* Sidebar: deep instrument-console surface. */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0c1b2d 0%, #0a1726 100%);
  border-right: 1px solid #1e3a53;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 1rem;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #f1f7ff !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
  background: #12243a;
  border: 1px dashed #4b7d95;
  border-radius: 13px;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
  color: #eaf5ff !important;
}

/* Main and nested navigation tabs: luminous active state, restrained glow. */
.stTabs [data-baseweb="tab-list"] {
  gap: .48rem;
  background: rgba(12, 28, 46, .94);
  border: 1px solid #26445e;
  border-radius: 15px;
  padding: .46rem;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.035), 0 8px 24px rgba(0,0,0,.16);
}
.stTabs [data-baseweb="tab"] {
  height: 2.9rem;
  border-radius: 10px;
  color: #c2d2e4 !important;
  font-weight: 680;
  padding: 0 1.05rem;
  background: transparent;
  border: 1px solid transparent;
  transition: all .18s ease;
}
.stTabs [data-baseweb="tab"] p { color: inherit !important; }
.stTabs [data-baseweb="tab"]:hover {
  color: #f4ffff !important;
  background: rgba(57, 224, 196, .09);
  border-color: rgba(57, 224, 196, .28);
  box-shadow: 0 0 13px rgba(57, 224, 196, .10);
}
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [aria-selected="true"] {
  color: #f4ffff !important;
  background: linear-gradient(120deg, rgba(20, 123, 133, .94), rgba(28, 93, 137, .96)) !important;
  border: 1px solid rgba(77, 238, 218, .72) !important;
  box-shadow: 0 0 0 1px rgba(57, 224, 196, .13),
              0 0 17px rgba(57, 224, 196, .26),
              0 5px 18px rgba(0,0,0,.28) !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] p,
.stTabs [aria-selected="true"] p { color: #ffffff !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--rh-teal) !important; }
.stTabs [data-baseweb="tab-border"] { background: transparent !important; }

/* KPI cards. */
[data-testid="stMetric"] {
  background: linear-gradient(145deg, #142940 0%, #102136 100%);
  border: 1px solid #294b65;
  border-top: 3px solid var(--rh-teal);
  border-radius: 14px;
  padding: .9rem 1rem .82rem;
  box-shadow: 0 5px 18px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.035);
  min-height: 108px;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
  color: #c4d5e6 !important;
  font-weight: 650 !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
  color: #f4fbff !important;
  font-weight: 780 !important;
}
[data-testid="stMetricDelta"] { font-weight: 680; }

/* Expanders, cards and bordered sections. */
[data-testid="stExpander"] {
  border: 1px solid #2a4761;
  border-radius: 13px;
  background: rgba(16, 31, 51, .88);
  overflow: hidden;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
  color: #eaf5ff !important;
  font-weight: 700;
}
[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: #2a4761 !important;
  border-radius: 14px !important;
  background: rgba(16, 31, 51, .50);
}

/* Buttons and downloads. */
.stButton > button, .stDownloadButton > button {
  border-radius: 10px;
  border: 1px solid #39718a;
  color: #eafaff !important;
  background: linear-gradient(145deg, #18364c, #142b40);
  font-weight: 700;
  transition: all .16s ease-in-out;
  box-shadow: 0 3px 10px rgba(0,0,0,.19);
}
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
  background: linear-gradient(130deg, #087f82 0%, #176e9a 100%);
  border-color: #48d9ca;
  color: #ffffff !important;
  box-shadow: 0 0 15px rgba(57,224,196,.18), 0 4px 12px rgba(0,0,0,.22);
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #54ebd5;
  color: #ffffff !important;
  transform: translateY(-1px);
  box-shadow: 0 0 16px rgba(57,224,196,.22), 0 5px 14px rgba(0,0,0,.22);
}

/* Status boxes retain distinct, accessible contrast. */
[data-testid="stAlert"] {
  border-radius: 12px;
  border-width: 1px;
  box-shadow: 0 3px 12px rgba(0,0,0,.12);
}
[data-testid="stAlert"] * { color: #edf6ff !important; }
div[data-testid="stAlert"][kind="info"] { background: #112d43; border-color: #367b9d; }
div[data-testid="stAlert"][kind="success"] { background: #10372f; border-color: #2d9c78; }
div[data-testid="stAlert"][kind="warning"] { background: #3a2d17; border-color: #b88a36; }
div[data-testid="stAlert"][kind="error"] { background: #3c2028; border-color: #bb5665; }

/* Tables: dark headers and alternating high-contrast rows. */
[data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stDataEditor"] {
  border: 1px solid #2b4a64;
  border-radius: 12px;
  overflow: hidden;
  box-shadow: 0 4px 15px rgba(0,0,0,.18);
  background: #102136;
}
[data-testid="stDataFrame"] > div { border-radius: 12px; }
[data-testid="stDataFrame"] canvas { border-radius: 10px; }
[data-testid="stTable"] table { border-collapse: separate; border-spacing: 0; }
[data-testid="stTable"] thead tr th {
  background: #16445a !important;
  color: #f3fcff !important;
  font-weight: 750 !important;
  border-bottom: 1px solid #3a7187 !important;
  padding: 10px 12px !important;
}
[data-testid="stTable"] tbody tr { background: #102136; }
[data-testid="stTable"] tbody tr:nth-child(even) { background: #162b42; }
[data-testid="stTable"] tbody tr td { color: #e2edf8 !important; border-bottom: 1px solid #263e55; }
[data-testid="stTable"] tbody tr:hover { background: #1b4052; }

/* Inputs: dark fields with bright, readable values and labels. */
.stTextInput label, .stNumberInput label, .stSelectbox label,
.stMultiSelect label, .stDateInput label, .stTimeInput label,
.stSlider label, .stRadio label, .stCheckbox label,
.stTextArea label, .stFileUploader label {
  color: #dce9f6 !important;
  font-weight: 640;
}
.stTextInput input, .stNumberInput input, .stDateInput input,
.stTimeInput input, .stTextArea textarea {
  color: #f3f8ff !important;
  background: #12263b !important;
  border: 1px solid #36536d !important;
  border-radius: 9px;
  caret-color: var(--rh-teal);
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder {
  color: #9eb3c9 !important;
  opacity: 1;
}
.stSelectbox [data-baseweb="select"] > div,
.stMultiSelect [data-baseweb="select"] > div {
  color: #f0f7ff !important;
  background: #12263b !important;
  border-color: #36536d !important;
  border-radius: 9px;
}
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="menu"] {
  background: #13283e !important;
  border: 1px solid #36536d !important;
}
[data-baseweb="popover"] [role="option"], [data-baseweb="menu"] * {
  color: #edf5ff !important;
}
[data-baseweb="popover"] [role="option"]:hover { background: #1c4054 !important; }
[data-baseweb="slider"] [role="slider"] { border-color: var(--rh-teal); box-shadow: 0 0 8px rgba(57,224,196,.35); }
[data-testid="stFileUploaderDropzone"] { background: #12263b !important; border-color: #456a83 !important; }
[data-testid="stFileUploaderDropzone"] * { color: #eaf5ff !important; }

/* Plotly chart panels blend into dark workspace. Plotly dark template is applied above. */
[data-testid="stPlotlyChart"] {
  background: #0e1d2f;
  border: 1px solid #29455f;
  border-radius: 14px;
  padding: .35rem .35rem .1rem;
  box-shadow: 0 5px 18px rgba(0,0,0,.19);
}
hr { border-color: #2b435a !important; margin: 1.1rem 0; }
footer { visibility: hidden; }

@media (max-width: 900px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .stTabs [data-baseweb="tab"] { padding: 0 .65rem; font-size: .9rem; }
}


/* -------------------------------------------------------------------------
   Cross-platform heading contrast patch.
   Explicitly target Streamlit's rendered heading elements and their children
   so browser/OS theme defaults cannot leave headings low-contrast.
   ------------------------------------------------------------------------- */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6,
.stApp [data-testid="stHeading"],
.stApp [data-testid="stHeading"] h1,
.stApp [data-testid="stHeading"] h2,
.stApp [data-testid="stHeading"] h3,
.stApp [data-testid="stHeading"] h4,
.stApp [data-testid="stHeading"] h5,
.stApp [data-testid="stHeading"] h6,
.stApp [data-testid="stMarkdownContainer"] h1,
.stApp [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stMarkdownContainer"] h3,
.stApp [data-testid="stMarkdownContainer"] h4,
.stApp [data-testid="stMarkdownContainer"] h5,
.stApp [data-testid="stMarkdownContainer"] h6,
.stApp .stMarkdown h1,
.stApp .stMarkdown h2,
.stApp .stMarkdown h3,
.stApp .stMarkdown h4,
.stApp .stMarkdown h5,
.stApp .stMarkdown h6,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] h5,
section[data-testid="stSidebar"] h6 {
  color: #F7FBFF !important;
  -webkit-text-fill-color: #F7FBFF !important;
  opacity: 1 !important;
  font-weight: 760 !important;
  text-shadow: 0 0 10px rgba(91, 200, 255, 0.12);
}

/* Inline emphasis inside headings must inherit the same readable colour. */
.stApp [data-testid="stHeading"] *,
.stApp [data-testid="stMarkdownContainer"] h1 *,
.stApp [data-testid="stMarkdownContainer"] h2 *,
.stApp [data-testid="stMarkdownContainer"] h3 *,
.stApp [data-testid="stMarkdownContainer"] h4 *,
.stApp [data-testid="stMarkdownContainer"] h5 *,
.stApp [data-testid="stMarkdownContainer"] h6 *,
.stApp .stMarkdown h1 *,
.stApp .stMarkdown h2 *,
.stApp .stMarkdown h3 *,
.stApp .stMarkdown h4 *,
.stApp .stMarkdown h5 *,
.stApp .stMarkdown h6 * {
  color: inherit !important;
  -webkit-text-fill-color: currentColor !important;
  opacity: 1 !important;
}

/* Secondary headings receive a subtle teal edge, not a low-contrast pastel. */
.stApp h4,
.stApp h5,
.stApp h6,
.stApp [data-testid="stMarkdownContainer"] h4,
.stApp [data-testid="stMarkdownContainer"] h5,
.stApp [data-testid="stMarkdownContainer"] h6 {
  color: #C9FFF4 !important;
  -webkit-text-fill-color: #C9FFF4 !important;
}

/* Ensure sidebar section headings remain bright on its darker surface. */
section[data-testid="stSidebar"] [data-testid="stHeading"],
section[data-testid="stSidebar"] [data-testid="stHeading"] * {
  color: #F7FBFF !important;
  -webkit-text-fill-color: #F7FBFF !important;
  opacity: 1 !important;
}

</style>
""", unsafe_allow_html=True)

# Theme every pandas-backed table consistently. Styling remains presentational.
_original_st_dataframe = st.dataframe

def _radiohplc_table_style(data):
    table_styles = [
        {"selector": "th", "props": [
            ("background-color", "#16445a"), ("color", "#f3fcff"),
            ("font-weight", "750"), ("border", "0"),
            ("padding", "10px 12px")
        ]},
        {"selector": "td", "props": [
            ("color", "#e2edf8"), ("padding", "8px 12px"),
            ("border-bottom", "1px solid #294158"),
            ("vertical-align", "middle")
        ]},
        {"selector": "tbody tr", "props": [("background-color", "#102136")]},
        {"selector": "tbody tr:nth-child(even)", "props": [("background-color", "#162b42")]},
        {"selector": "tbody tr:hover", "props": [("background-color", "#1b4052")]},
    ]
    if isinstance(data, pd.DataFrame):
        return data.style.set_table_styles(table_styles, overwrite=False)
    if hasattr(data, "set_table_styles"):
        return data.set_table_styles(table_styles, overwrite=False)
    return data

def _radiohplc_styled_dataframe(data=None, *args, **kwargs):
    return _original_st_dataframe(_radiohplc_table_style(data), *args, **kwargs)

st.dataframe = _radiohplc_styled_dataframe
st.title("🧪 Radio-HPLC Workbench")
st.caption("RADIOCHEMISTRY ANALYTICS  ·  CHROMATOGRAPHIC CHARACTERISATION  ·  QC & METHOD DEVELOPMENT")

with st.sidebar:
    st.header("📥 1. Import data")
    uploaded = st.file_uploader("Upload chromatogram or AllinOne report", type=["rtf", "xlsx", "xlsm", "xls", "csv", "txt"])
    st.divider()
    st.header("☢️ 2. Radionuclide and decay")
    suggested_isotope = "Ga-68"
    if uploaded is not None:
        uploaded_name = uploaded.name.lower().replace(" ", "")
        for token, isotope_name in [("18f", "F-18"), ("f18", "F-18"), ("11c", "C-11"), ("c11", "C-11"),
                                    ("68ga", "Ga-68"), ("ga68", "Ga-68"), ("89zr", "Zr-89"), ("zr89", "Zr-89"),
                                    ("64cu", "Cu-64"), ("cu64", "Cu-64"), ("177lu", "Lu-177"), ("lu177", "Lu-177")]:
            if token in uploaded_name:
                suggested_isotope = isotope_name
                break
    isotope = st.selectbox("Radionuclide", list(ISOTOPES_MIN.keys()), index=list(ISOTOPES_MIN.keys()).index(suggested_isotope), help="The selected isotope supplies the half-life used by both chromatogram decay correction and the isolated-yield calculation. The initial choice may be suggested from the filename; confirm it before analysis.")
    half_life_min = float(ISOTOPES_MIN[isotope])
    half_life_text = (f"{half_life_min / 60.0:.3f} h" if half_life_min >= 60 else f"{half_life_min:.2f} min")
    st.caption(f"Reference half-life: {half_life_text} ({half_life_min:.2f} min).")
    decay_on = st.checkbox(
        "Decay-correct the radio-HPLC trace during the chromatogram",
        value=False,
        help=("This corrects each chromatogram time point back to the selected activity reference time. "
              "It is intended for raw detector data that have NOT already been decay-corrected by the instrument. "
              "The separate Batch RCY calculation always uses the dose-calibrator measurement timestamps; do not pre-correct those activity readings yourself.")
    )
    time_offset_min = st.number_input("Time from activity reference to first chromatogram sample (min)", min_value=0.0, value=0.0, step=0.5, disabled=not decay_on, help="Enter the elapsed time from the reference activity time (for example, end of synthesis or activity measurement) to the first chromatogram sample. The app then corrects each point back to that reference time.")
    st.divider()
    st.header("〰️ 3. Signal processing")
    baseline_mode = st.selectbox("Baseline correction method", ["Asymmetric least squares (AsLS)", "Rolling lower-quantile", "None"], index=0, help="Baseline correction estimates the slowly varying background beneath the chromatographic peaks. The corrected signal is raw signal minus this estimate.")
    if baseline_mode.startswith("Asymmetric"):
        asls_lam = st.number_input("AsLS smoothness (lambda)", min_value=1000.0, max_value=1e9, value=1e6, step=100000.0, format="%.0f", help="Controls how smoothly the baseline can bend. Larger values produce a flatter/smoother baseline; smaller values allow it to follow local background changes more closely.")
        asls_p = st.number_input("AsLS asymmetry (p)", min_value=0.001, max_value=0.2, value=0.01, step=0.001, format="%.3f", help="Controls how strongly points above the estimated baseline are down-weighted. Smaller p values generally push the baseline below positive peaks. These are method-tuning parameters, not physical constants.")
    elif baseline_mode == "Rolling lower-quantile":
        baseline_window = st.slider("Baseline window (points)", min_value=11, max_value=501, value=151, step=10, help="The rolling window sets the local time span used to estimate the lower envelope. Increase it for broad peaks; reduce it for rapidly changing background.")
        baseline_quantile = st.slider("Lower quantile", min_value=0.01, max_value=0.40, value=0.10, step=0.01, help="A lower quantile follows the lower signal envelope while being less sensitive to upward peaks. Inspect the plotted baseline before accepting it.")
    smooth_window = st.slider("Detection smoothing window (points; 1 = off)", min_value=1, max_value=101, value=7, step=2, help="Savitzky-Golay smoothing is used only to make peak finding less sensitive to point-to-point noise. Integration still uses the corrected, unsmoothed signal.")
    st.divider()
    st.header("🎯 4. Peak detection")
    prominence_mode = st.selectbox("Prominence threshold units", ["Relative (% of signal range)", "Absolute signal units"], index=0, help="Prominence is how far a peak rises above its local surroundings. A peak must meet this threshold to be detected. This does not change peak integration limits.")
    if prominence_mode.startswith("Relative"):
        prominence_input = st.number_input("Minimum prominence (% of corrected range)", min_value=0.01, max_value=100.0, value=2.0, step=0.25, help="The app converts this percentage into the detector's current signal units after baseline correction.")
    else:
        prominence_input = st.number_input("Minimum prominence (signal units)", min_value=0.0, value=10.0, step=1.0)
    min_distance = st.number_input("Minimum distance between peaks (min)", min_value=0.01, value=0.15, step=0.05, format="%.2f", help="Peaks closer together than this are treated as one candidate by the peak finder. Reduce it to detect closely spaced peaks; increase it to suppress small shoulders/noise features.")
    boundary_mode = st.selectbox("Suggested initial integration limits", ["Valley/base-to-valley/base (recommended)", "FWHM window (half-prominence)"])
    use_ref = st.checkbox("Compare peaks with a UV/reference-standard retention time", value=False,
                          help="Optional identity-support tool. This does not assign chemical identity; confirm the product using an appropriate reference standard and detector-delay information.")
    if use_ref:
        ref_rt = st.number_input("Reference-standard retention time (min)", min_value=0.0, value=5.0, step=0.05, format="%.3f")
        detector_delay = st.number_input("UV-to-radio detector delay (min)", min_value=0.0, value=0.0, step=0.01, format="%.3f")
        rt_tolerance = st.number_input("Retention-time tolerance (%)", min_value=0.1, max_value=50.0, value=5.0, step=0.5)
    else:
        # Always initialise optional reference-matching values. Downstream report
        # metadata and peak annotations can then safely use these defaults.
        ref_rt = 0.0
        detector_delay = 0.0
        rt_tolerance = 5.0
    log_y_scale = st.checkbox("Use logarithmic y-axis for raw chromatogram", value=False, help="Useful when peaks differ greatly in height. It is applied to the raw chromatogram panel; corrected signals can cross zero and therefore remain linear.")

if uploaded is None:
    st.info("Upload the original AllinOne RTF report to use it as the primary input. The app extracts its timestamps and detector channels, prepares the same two-column chromatogram as your manual Excel, and uses that dataset directly for analysis. Prepared CSV/Excel exports are optional. Existing Excel and CSV chromatograms are also supported.")
    st.markdown("""**Recommended workflow**  
    1. Upload the original AllinOne RTF synthesis report. The app extracts its timestamped channel table directly.  
    2. Confirm the radioactivity detector channel (314296 is preselected to match your manual workbook).  
    3. The app creates the two-column Time (min) / Radioactivity (MBq/mL) analysis input internally; no intermediate CSV is needed.  
    4. Select the radionuclide; enable decay correction only when you know the activity time reference.  
    5. Inspect the baseline, corrected signal and smoothed detection trace; review and adjust peak integrations.  
    6. Optionally export the exact prepared analysis data as CSV or matching Excel, as well as the analysis workbook and PDF report.""")
    st.stop()

try:
    source_df, source_desc = read_chromatogram(uploaded)
except Exception as exc:
    st.error(f"Could not read the uploaded file: {exc}")
    st.stop()

# The source dataframe is only available after the upload has been parsed. Keep
# chromatogram decay guidance here (rather than in the earlier sidebar setup),
# so every supported input path is safe and the AllinOne duration is available.
if isinstance(source_df, pd.DataFrame) and "Elapsed time (min)" in source_df.columns:
    _elapsed = pd.to_numeric(source_df["Elapsed time (min)"], errors="coerce").dropna()
    if not _elapsed.empty:
        _chrom_duration = float(_elapsed.max() - _elapsed.min())
        _decay_factor_run = 2.0 ** (_chrom_duration / half_life_min)
        st.sidebar.caption(
            f"Imported chromatogram duration: {_chrom_duration:.2f} min. If the trace is raw and uncorrected, "
            f"the final point is approximately {_decay_factor_run:.3f}× when referred back to the first point "
            f"for {isotope}. Do not enable chromatogram decay correction if the instrument/export has already "
            "corrected the signal. Batch activity-based RCY is corrected separately using dose-calibrator timestamps."
        )
else:
    st.sidebar.caption(
        "Batch activity-based RCY is corrected separately using dose-calibrator timestamps. "
        "Chromatogram decay correction is only for raw detector traces that have not already been corrected."
    )

st.subheader("📂 Prepare analysis input")
if source_desc.startswith("AllinOne RTF"):
    # The RTF report is the primary input. Convert its timestamp/channel table
    # directly to the same canonical two-column format as the manual workbook,
    # then use that exact dataframe as the source for every analysis calculation.
    channel_options = [c for c in source_df.columns
                       if c not in {"Date", "Elapsed time (min)", "Elapsed time (s)"}
                       and pd.api.types.is_numeric_dtype(source_df[c])]
    if not channel_options:
        st.error("No numeric instrument channels were found in the embedded AllinOne data table.")
        st.stop()
    preferred_signal = "314296" if "314296" in channel_options else channel_options[0]
    signal_col = st.selectbox(
        "Radioactivity / detector channel",
        channel_options,
        index=channel_options.index(preferred_signal),
        help="The app extracts the timestamped AllinOne channel table and converts the selected channel to the canonical Time (min) / Radioactivity (MBq/mL) analysis input. Channel 314296 is preselected because it matches your manual reference workbook.",
    )
    try:
        analysis_input_df = prepare_allinone_analysis_input(source_df, signal_col)
    except Exception as exc:
        st.error(f"Could not prepare the AllinOne analysis input: {exc}")
        st.stop()
    st.success(
        f"Raw AllinOne report converted directly for analysis: {len(analysis_input_df):,} valid readings, "
        f"channel {signal_col}, {source_df['Date'].iloc[0]:%Y-%m-%d %H:%M:%S} to "
        f"{source_df['Date'].iloc[-1]:%Y-%m-%d %H:%M:%S}."
    )
    st.caption("The original report is the input. The app extracts elapsed time from the timestamps, selects the detector channel, builds the two-column chromatogram internally, and runs peak analysis on that prepared dataset. No intermediate CSV upload is required.")

    # Provisional process-channel interpretations. Channel IDs remain visible and
    # editable because the RTF export does not provide sensor names or engineering units.
    default_channel_info = {
        "314299": ("Pressure-like channel (provisional)", "Unit unverified", True),
        "314320": ("Auxiliary channel (unidentified)", "Unverified", False),
        "314323": ("Temperature-like channel (provisional)", "Unit unverified", True),
    }
    monitor_channel_info = {}
    with st.expander("AllinOne process-monitoring channels", expanded=True):
        st.markdown(
            "The channel labels below are **working hypotheses based on signal behaviour**, not confirmed AllinOne metadata. "
            "314299 is provisionally labelled pressure and 314323 temperature; their units and sensor locations must be verified "
            "against the instrument configuration. The original channel IDs and values are retained."
        )
        for channel_id in channel_options:
            if channel_id == signal_col:
                continue
            default_label, default_unit, default_show = default_channel_info.get(
                str(channel_id), (f"Auxiliary channel {channel_id}", "Unverified", False)
            )
            label_col, unit_col, show_col = st.columns([2.2, 2.0, 1.0])
            with label_col:
                display_label = st.text_input(
                    f"Channel {channel_id} name", value=default_label,
                    key=f"channel_label_{channel_id}",
                )
            with unit_col:
                display_unit = st.text_input(
                    f"Channel {channel_id} unit", value=default_unit,
                    key=f"channel_unit_{channel_id}",
                )
            with show_col:
                show_channel = st.checkbox(
                    "Plot", value=default_show, key=f"channel_show_{channel_id}"
                )
            monitor_channel_info[str(channel_id)] = {
                "label": display_label.strip() or f"Channel {channel_id}",
                "unit": display_unit.strip() or "Unit not specified",
                "show": bool(show_channel),
            }
        st.caption("These channels are displayed on separate, time-aligned axes so their different scales do not obscure one another. They are not used in radio-HPLC peak integration.")

    time_col = "Time (min)"
    time_unit = "min"
else:
    monitor_channel_info = {}
    map1, map2, map3 = st.columns([1, 1, 1])
    with map1:
        time_default = list(source_df.columns).index("Time (min)") if "Time (min)" in source_df.columns else 0
        time_col = st.selectbox("Time column", list(source_df.columns), index=time_default)
    with map2:
        signal_options = [c for c in source_df.columns if c != time_col]
        preferred_signal = "Radioactivity (MBq/mL)" if "Radioactivity (MBq/mL)" in signal_options else signal_options[0]
        signal_default = signal_options.index(preferred_signal)
        signal_col = st.selectbox("Radioactivity / detector column", signal_options, index=signal_default)
    with map3:
        time_unit = st.selectbox("Time unit", ["min", "s"], index=0, disabled=(time_col == "Time (min)"))
    try:
        analysis_input_df = prepare_tabular_analysis_input(source_df, time_col, signal_col, time_unit)
    except Exception as exc:
        st.error(f"Could not prepare the chromatogram for analysis: {exc}")
        st.stop()

# IMPORTANT: all calculations below consume this canonical two-column dataframe.
# The raw report is parsed once, then converted to Time (min) and Radioactivity
# (MBq/mL); the generated CSV/Excel are exports of the same data used for analysis.
t = analysis_input_df["Time (min)"].to_numpy(dtype=float)
y = analysis_input_df["Radioactivity (MBq/mL)"].to_numpy(dtype=float)
if len(t) < 10 or np.any(np.diff(t) <= 0):
    st.error("At least 10 valid readings with strictly increasing, non-duplicated time values are required.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Data points", f"{len(t):,}")
c2.metric("Run duration", f"{t[-1]-t[0]:.2f} min")
c3.metric("Sampling interval", f"{np.median(np.diff(t))*60:.2f} s")
c4.metric("Signal maximum", f"{np.max(y):.3g} MBq/mL")

analysis_tab, batch_tab, process_tab = st.tabs(["📈 Radio-HPLC analysis", "🧪 Batch preparation", "🔬 Chromatographic exploration"])

with analysis_tab:
    with st.expander("Preview the exact data used for analysis", expanded=False):
        st.dataframe(analysis_input_df.head(20), use_container_width=True, hide_index=True)
        st.caption(f"Analysis input: {len(analysis_input_df):,} rows × 2 columns. Time starts at 0 min; detector values are the original selected channel values. Baseline correction, smoothing and optional decay correction are applied later in the analysis pipeline, not during import.")

    # Preserve the complete raw AllinOne extraction as an optional archive export.
    # This is distinct from the canonical two-column dataset used by the analysis.
    if source_desc.startswith("AllinOne RTF"):
        full_raw_export = source_df.copy()
        full_raw_export["Date"] = pd.to_datetime(full_raw_export["Date"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
        full_raw_csv_bytes = full_raw_export.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download extracted AllinOne data (all channels + timestamps, CSV)",
            data=full_raw_csv_bytes,
            file_name=f"{Path(uploaded.name).stem}_all_channels.csv",
            mime="text/csv",
            help="Archives the extracted timestamp and all instrument channels. This is not the two-column chromatogram; that is available below.",
        )

    # Optional exports of the exact two-column canonical input consumed by analysis.
    analysis_input_csv_bytes = analysis_input_df.to_csv(index=False, float_format="%.10g").encode("utf-8")
    st.download_button(
        "Export prepared analysis data (CSV: Time + Radioactivity)",
        data=analysis_input_csv_bytes,
        file_name=f"{Path(uploaded.name).stem}_analysis_input.csv",
        mime="text/csv",
        help="Exports the exact two-column dataset currently used by the peak analysis. No baseline, smoothing or decay correction is applied in this import/export step.",
    )

    try:
        manual_format_bytes = build_manual_format_excel(t, y)
        st.download_button(
            "Export prepared analysis data (Excel + chromatogram)",
            data=manual_format_bytes,
            file_name=f"{Path(uploaded.name).stem}_analysis_input.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            help="Exports the exact Time (min) and Radioactivity (MBq/mL) data used by analysis, with the XY scatter chromatogram in the same layout as your manual workbook.",
        )
    except Exception as exc:
        st.warning(f"Could not create the prepared analysis Excel export: {exc}")

    if baseline_mode == "Asymmetric least squares (AsLS)":
        with st.spinner("Estimating baseline with AsLS..."):
            baseline = asls_baseline(y, lam=float(asls_lam), p=float(asls_p))
    elif baseline_mode == "Rolling lower-quantile":
        baseline = rolling_quantile_baseline(y, window_points=int(baseline_window), quantile=float(baseline_quantile))
    else:
        baseline = np.zeros_like(y)
    corrected = y - baseline
    if decay_on:
        corrected = corrected * np.power(2.0, (t - t[0] + float(time_offset_min)) / float(half_life_min))
    processed_for_detection = smooth_signal(corrected, int(smooth_window))
    corrected_range = float(np.nanpercentile(processed_for_detection, 99) - np.nanpercentile(processed_for_detection, 1))
    if prominence_mode.startswith("Relative"):
        prominence = max(0.0, corrected_range * float(prominence_input) / 100.0)
    else:
        prominence = float(prominence_input)
    peaks = estimate_peaks(t, processed_for_detection, float(prominence), float(min_distance))
    if not peaks.empty and boundary_mode.startswith("FWHM"):
        peaks["Start (min)"] = peaks["FWHM start (min)"]
        peaks["End (min)"] = peaks["FWHM end (min)"]

    if use_ref and not peaks.empty:
        expected_rt = float(ref_rt) + float(detector_delay)
        tol_abs = abs(expected_rt) * float(rt_tolerance) / 100.0
        peaks["Reference match"] = np.where(np.abs(peaks["RT (min)"].astype(float) - expected_rt) <= tol_abs,
                                            "Within tolerance", "Outside tolerance")

    # Set up editable integration table, preserving auto-detected values.
    st.subheader("🎯 Detected peaks and integration boundaries")
    st.caption(f"Peak finder is working on the {smooth_window}-point smoothed, baseline-corrected detection trace. Current minimum prominence = {prominence:.4g} signal units; minimum peak spacing = {min_distance:.3f} min. Changing either value re-runs detection. FWHM is calculated at half prominence. Valley/base limits are the recommended starting point for full-area integration; an FWHM-only window usually excludes peak tails.")
    if peaks.empty:
        st.warning("No peaks were detected with the current prominence and spacing settings. Reduce the prominence threshold or adjust the signal processing settings.")
        st.stop()

    edit_cols = ["Peak ID", "Peak label", "RT (min)", "Height", "Prominence", "FWHM (min)",
                 "Start (min)", "End (min)", "Include in total", "Reference match"]
    editable = peaks[edit_cols].copy()
    for col in ["RT (min)", "Height", "Prominence", "FWHM (min)", "Start (min)", "End (min)"]:
        editable[col] = pd.to_numeric(editable[col], errors="coerce").round(4)
    edited = st.data_editor(editable, use_container_width=True, num_rows="dynamic", hide_index=True,
                            disabled=["Height", "Prominence", "FWHM (min)", "Reference match"],
                            column_config={
                                "Peak label": st.column_config.TextColumn("Peak label", help="Rename as product, free 68Ga, precursor, impurity, solvent/system peak, etc. only when supported by evidence."),
                                "Start (min)": st.column_config.NumberColumn("Start (min)", min_value=float(t[0]), max_value=float(t[-1]), format="%.4f"),
                                "End (min)": st.column_config.NumberColumn("End (min)", min_value=float(t[0]), max_value=float(t[-1]), format="%.4f"),
                                "Include in total": st.column_config.CheckboxColumn("Include in total", help="Include this peak in the denominator used for the product area share / RCP calculation."),
                            })

    # Fill identifiers for user-added rows and derive height when a manual RT was entered.
    result = edited.copy()
    manual_no = 1
    used_ids = {str(v) for v in result["Peak ID"].dropna().tolist() if str(v).strip()}
    for ridx in result.index:
        if pd.isna(result.at[ridx, "Peak ID"]) or str(result.at[ridx, "Peak ID"]).strip() == "":
            while f"M{manual_no}" in used_ids:
                manual_no += 1
            result.at[ridx, "Peak ID"] = f"M{manual_no}"
            used_ids.add(f"M{manual_no}")
            manual_no += 1
        if pd.isna(result.at[ridx, "Peak label"]) or str(result.at[ridx, "Peak label"]).strip() == "":
            result.at[ridx, "Peak label"] = f"Manual peak {manual_no - 1}"
        if pd.notna(result.at[ridx, "RT (min)"]):
            result.at[ridx, "Height"] = float(np.interp(float(result.at[ridx, "RT (min)"]), t, corrected))
        else:
            result.at[ridx, "Height"] = np.nan

    # Integrate editable windows using the baseline-corrected (and optionally decay-corrected) signal.
    areas = []
    for _, row in result.iterrows():
        areas.append(integrate_window(t, corrected, float(row["Start (min)"]), float(row["End (min)"]))
                      if pd.notna(row["Start (min)"]) and pd.notna(row["End (min)"]) else 0.0)
    result["Area"] = areas
    included = result["Include in total"].fillna(False).astype(bool)
    total_peak_area = float(result.loc[included, "Area"].sum())
    result["Area (%)"] = np.where(included & (total_peak_area > 0), result["Area"] / total_peak_area * 100.0, 0.0)

    # The product is never assigned automatically based on peak order or height.
    def peak_choice_label(row: pd.Series) -> str:
        rt_value = row.get("RT (min)")
        rt_text = f"{float(rt_value):.3f} min" if pd.notna(rt_value) else "RT pending"
        return f"{row['Peak ID']} — {row['Peak label']} ({rt_text})"

    choices = ["Not assigned"] + [peak_choice_label(r) for _, r in result.iterrows()]
    product_choice = st.selectbox("Select the peak identified as the desired radioactive product", choices, index=0)
    product_id = None
    if product_choice != "Not assigned":
        product_id = product_choice.split(" — ")[0]
        selected_rows = result.index[result["Peak ID"].astype(str) == product_id].tolist()
        if selected_rows:
            selected_idx = selected_rows[0]
            selected_row = result.loc[selected_idx]
            st.markdown("**Adjust the selected product's integration highlight**")
            st.caption("Move either end of the highlighted range. The product peak area and area percentages are recalculated from the corrected (not smoothed) signal.")
            default_start = float(selected_row["Start (min)"])
            default_end = float(selected_row["End (min)"])
            if default_end <= default_start:
                default_start, default_end = max(float(t[0]), float(selected_row["RT (min)"]) - 0.05), min(float(t[-1]), float(selected_row["RT (min)"]) + 0.05)
            slider_step = max(float(np.median(np.diff(t))), 0.0001)
            chosen_window = st.slider("Product integration range (min)", min_value=float(t[0]), max_value=float(t[-1]),
                                      value=(default_start, default_end), step=slider_step, key=f"product_window_{product_id}")
            result.loc[selected_idx, "Start (min)"] = float(chosen_window[0])
            result.loc[selected_idx, "End (min)"] = float(chosen_window[1])
            # Re-integrate every peak after a product-window edit so area normalisation remains consistent.
            result["Area"] = [integrate_window(t, corrected, float(r["Start (min)"]), float(r["End (min)"]))
                              if pd.notna(r["Start (min)"]) and pd.notna(r["End (min)"]) else 0.0 for _, r in result.iterrows()]
            included_now = result["Include in total"].fillna(False).astype(bool)
            total_now = float(result.loc[included_now, "Area"].sum())
            total_peak_area = total_now
            result["Area (%)"] = np.where(included_now & (total_now > 0), result["Area"] / total_now * 100.0, 0.0)
    product_area = None
    product_included = False
    if product_choice != "Not assigned":
        pr = result[result["Peak ID"] == product_id]
        if not pr.empty:
            product_area = float(pr.iloc[0]["Area"])
            product_included = pd.notna(pr.iloc[0]["Include in total"]) and bool(pr.iloc[0]["Include in total"])

    # Chromatographic product fraction: terminology depends on whether the sample is crude or purified.
    st.subheader("☢️ Radiochemical purity and yield")
    sample_stage = st.selectbox(
        "What material was injected onto the radio-HPLC?",
        ["Purified final product / QC sample", "Crude reaction mixture / pre-purification", "Other / stage not specified"],
        index=0,
        help="Initial example selection is purified final product / QC sample so the RCP and batch examples calculate immediately. Confirm this is the actual material injected; choose crude reaction mixture for RCC instead."
    )
    st.caption("Example workflow default: purified final product / QC sample. Confirm the actual sample stage before using the reported RCP.")
    area_fraction = (product_area / total_peak_area * 100.0) if product_area is not None and product_included and total_peak_area > 0 else None
    if sample_stage == "Purified final product / QC sample":
        chrom_metric_label = "Estimated radiochemical purity (RCP)"
        rcp = area_fraction
        rcc = None
    elif sample_stage == "Crude reaction mixture / pre-purification":
        chrom_metric_label = "Apparent radiochemical conversion (RCC estimate)"
        rcp = None
        rcc = area_fraction
    else:
        chrom_metric_label = "Product fraction of included peak area"
        rcp = None
        rcc = None
    chrom_value = area_fraction

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.metric(chrom_metric_label, f"{chrom_value:.2f}%" if chrom_value is not None else "Not calculated")
    with rc2:
        impurity_share = 100.0 - chrom_value if chrom_value is not None else None
        st.metric("Other included peak area", f"{impurity_share:.2f}%" if impurity_share is not None else "—")
    with rc3:
        st.metric("Integrated included peak area", f"{total_peak_area:.4g}")
    st.caption("The product peak selected above is used throughout. The denominator is the sum of integrated areas for peaks marked 'Include in total'. Area units are detector-signal units × minutes (for example, MBq·min/mL).")

    if product_area is None:
        st.info("Select the radioactive product peak above after checking its identity against an appropriate reference standard.")
    elif not product_included:
        st.warning("The selected product peak is excluded from the total-area denominator. Include it before calculating the chromatographic product fraction.")
    elif total_peak_area <= 0:
        st.warning("The included peak-area denominator is zero. Check the baseline and integration boundaries.")
    elif sample_stage == "Purified final product / QC sample":
        st.caption("RCP estimate = selected product peak area ÷ total included radioactive peak area × 100. This assumes the chromatogram represents the purified final product and that relevant radioactive peaks are detected, integrated and recovered from the column.")
    elif sample_stage == "Crude reaction mixture / pre-purification":
        st.caption("This is an RCC-style chromatographic product fraction in a crude reaction mixture, not the RCP of an isolated final product. It does not include losses during purification, transfer or formulation.")
    else:
        st.caption("Because the sample stage is unspecified, this is reported only as a product fraction of the included chromatographic peak area, not as RCP or RCC.")

    # Pairwise comparison is presented inside the same purity/yield section, but explicitly distinguished from RCP/RCC.
    if product_id and not result.empty:
        st.markdown("**Optional product-to-comparison peak assessment**")
        ratio_options = ["No comparison"] + [f"{r['Peak ID']} — {r['Peak label']}" for _, r in result.iterrows() if r['Peak ID'] != product_id]
        compare_choice = st.selectbox("Comparison peak", ratio_options, index=0, key="comparison_peak_in_quality_section")
        if compare_choice != "No comparison":
            compare_id = compare_choice.split(" — ")[0]
            compare_area = float(result.loc[result["Peak ID"] == compare_id, "Area"].iloc[0])
            if compare_area > 0 and product_area is not None:
                pair_ratio = float(product_area) / compare_area
                pair_share = float(product_area) / (float(product_area) + compare_area) * 100.0 if (float(product_area) + compare_area) > 0 else np.nan
                p1, p2 = st.columns(2)
                p1.metric("Product / comparison peak area ratio", f"{pair_ratio:.4g}:1")
                p2.metric("Product fraction of this pair only", f"{pair_share:.2f}%")
                st.caption("This pairwise percentage uses only the selected product and comparison peaks. It is not RCP/RCC unless those are the only relevant radioactive peaks included in the analysis.")
            else:
                st.warning("The comparison peak has zero integrated area, or the product peak has not been selected. Check both integration windows.")

    with st.expander("Isolated radiochemical yield (RCY): activity-based calculation", expanded=False):
        st.write("RCY measures the activity of isolated, purified product relative to the related starting activity, with both activities decay-corrected to the same reference time. A chromatographic area ratio alone cannot provide isolated RCY.")
        if sample_stage != "Purified final product / QC sample":
            st.warning("For isolated RCY, use activity measurements from the isolated/purified product. The current chromatogram is marked as crude or unspecified, so its area fraction is not automatically used as final-product RCP.")
        sos_for_rcy = source_df.attrs.get("synthesis_start_datetime")
        eos_for_rcy = source_df.attrs.get("synthesis_end_datetime")
        report_activity_elapsed = (
            (eos_for_rcy - sos_for_rcy).total_seconds() / 60.0
            if isinstance(sos_for_rcy, datetime) and isinstance(eos_for_rcy, datetime) and eos_for_rcy >= sos_for_rcy
            else 0.0
        )
        report_start_activity = source_df.attrs.get("reported_starting_activity_mbq")
        report_recovered_activity = source_df.attrs.get("reported_final_product_activity_mbq")
        # The supplied AllinOne report has blank activity cells. Use editable, clearly
        # labelled example values so the downstream batch and process modules can be
        # explored immediately. These are placeholders, never instrument-derived data.
        activity_placeholders_needed = report_start_activity is None or report_recovered_activity is None
        start_default = float(report_start_activity) if report_start_activity is not None else 250.0
        recovered_default_hplc = float(report_recovered_activity) if report_recovered_activity is not None else 100.0
        yy1, yy2, yy3 = st.columns(3)
        with yy1:
            start_activity = st.number_input(
                "Starting activity at reference time (MBq; example default if report blank)", min_value=0.0,
                value=start_default, step=1.0, key="hplc_start_activity_mbq",
                help="Enter the measured total activity added to the reaction. It is not available from the radio-HPLC channel unless explicitly recorded in the synthesis report."
            )
        with yy2:
            recovered_activity = st.number_input(
                "Total recovered-vial activity (MBq; example default if report blank)", min_value=0.0,
                value=recovered_default_hplc, step=1.0, key="hplc_recovered_activity_mbq",
                help="Enter the dose-calibrator activity of the isolated final vial, at the reference time below."
            )
        with yy3:
            elapsed_min = st.number_input(
                "Time from starting-activity reference to vial activity measurement (min)", min_value=0.0,
                value=float(report_activity_elapsed if report_activity_elapsed > 0 else 50.0), step=1.0, key="hplc_activity_elapsed_min",
                help=(f"Prefilled from AllinOne Start of Synthesis to End of Synthesis: {report_activity_elapsed:.2f} min. "
                      "This is the correct interval only when starting activity was measured at SoS and recovered vial activity at EoS; edit if the actual activity measurements were made at different times.")
            )
        if source_desc.startswith("AllinOne RTF"):
            if report_start_activity is None or report_recovered_activity is None:
                st.warning("The uploaded AllinOne report has blank Starting Activity and Final Product Activity fields. To let you explore the full workflow, the editable example inputs below are prefilled with 250 MBq starting activity and 100 MBq total recovered-vial activity. These are not extracted measurements; replace them with your dose-calibrator records before reporting or dispensing.")
            if report_activity_elapsed > 0:
                st.info(f"Activity reference interval prefilled from the report: SoS {sos_for_rcy:%Y-%m-%d %H:%M:%S} to EoS {eos_for_rcy:%Y-%m-%d %H:%M:%S} = {report_activity_elapsed:.2f} min. Confirm these are the actual activity measurement reference times.")
        activity_input_basis = st.radio(
            "Activity input status",
            ["Illustrative example placeholders — replace with measured values", "Measured dose-calibrator values / verified report values"],
            index=0 if activity_placeholders_needed else 1,
            key="hplc_activity_input_basis",
            help="The supplied report has blank starting and final activity fields. Example defaults (250 MBq starting, 100 MBq recovered, 50 min) are provided only to exercise the calculations. Select measured values only after replacing them with actual dose-calibrator records."
        )
        activity_inputs_are_placeholders = activity_input_basis.startswith("Illustrative")
        if activity_inputs_are_placeholders:
            st.warning("EXAMPLE DATA ONLY: the current activity inputs are placeholders (250 MBq starting activity, 100 MBq total recovered-vial activity and the report-derived 50 min interval). The calculated RCY is illustrative and must not be used for batch release, reporting or dispensing. Replace both activity values with measured dose-calibrator results and change the status to measured.")
        else:
            st.success("Activity input status set to measured/verified. Confirm that the two activity values and reference timestamps come from dose-calibrator records.")

        recovered_basis = st.radio(
            "How should recovered-vial activity be interpreted?",
            ["Total activity of the final formulation (apply measured RCP)", "Already product-specific activity (do not apply RCP)"],
            index=0,
            help="Choose the first option when the dose calibrator measures all activity in a vial containing product plus radioactive impurities; the selected final-product RCP is then used to estimate product activity. Choose the second only when the entered activity has already been corrected to the product component."
        )
        use_quality_fraction = recovered_basis.startswith("Total activity")
        recovered_product_activity = None
        non_decay_yield = None
        decay_corrected_yield = None
        if start_activity > 0:
            recovered_product_activity = recovered_activity * (area_fraction / 100.0) if use_quality_fraction and area_fraction is not None and sample_stage == "Purified final product / QC sample" else (recovered_activity if not use_quality_fraction else None)
            if recovered_product_activity is not None:
                non_decay_yield = recovered_product_activity / start_activity * 100.0
                decay_corrected_yield = decay_corrected_rcy(
                    start_activity, recovered_product_activity, elapsed_min, half_life_min
                )
        yc1, yc2, yc3 = st.columns(3)
        yc1.metric("Product activity used for RCY", f"{recovered_product_activity:.3g} MBq" if recovered_product_activity is not None else "Check inputs / RCP")
        yc2.metric("Non-decay-corrected activity yield (AY)", f"{non_decay_yield:.2f}%" if non_decay_yield is not None else "Not calculated")
        rcy_metric_title = f"{'Illustrative ' if activity_inputs_are_placeholders else ''}Decay-corrected RCY ({isotope})"
        yc3.metric(rcy_metric_title, f"{decay_corrected_yield:.2f}%" if decay_corrected_yield is not None else "Not calculated")
        st.session_state["radiohplc_activity_inputs_are_placeholders"] = bool(activity_inputs_are_placeholders)
        st.caption(f"Decay correction brings recovered product activity back to the starting-activity reference time using the selected {isotope} half-life ({half_life_text}). Formula: RCY = [A_recovered,product × 2^(Δt/T½)] / A_start × 100. Δt is the elapsed time between the actual activity measurements. The 'decay correction' option for the chromatogram only adjusts the HPLC trace; it does not supply either activity measurement required for RCY.")
        if recovered_product_activity is None and start_activity > 0:
            st.warning("To apply RCP, select 'Purified final product / QC sample', assign the product peak and calculate a valid product area share. Otherwise choose product-specific activity only if that value is independently known.")
        if decay_corrected_yield is not None and activity_inputs_are_placeholders:
            st.warning(f"Illustrative RCY = {decay_corrected_yield:.2f}% using example activity inputs. This value is computationally valid for the entered numbers but is NOT an experimental result.")
        if decay_corrected_yield is not None and decay_corrected_yield > 100:
            st.warning("The decay-corrected RCY exceeds 100%. Check activity calibration, timing, geometry, volume, transfer losses and whether both activities refer to the same radionuclide and reference time.")

    # Rebuild full output dataframe with area values and calculated percentages.
    result["Product peak"] = result["Peak ID"].eq(product_id) if product_id else False
    result["Area (%)"] = result["Area (%)"].round(3)

    with st.expander("What do the baseline, corrected signal and detection trace mean?", expanded=False):
        st.markdown("**Estimated baseline:** the algorithm's estimate of the slowly varying background beneath the peaks. It is subtracted from the raw detector response; it is an estimate, not a measured blank. Inspect it against the raw trace.\n\n**Corrected signal:** raw signal minus estimated baseline. When decay correction is enabled, the corrected signal is also decay-adjusted using the selected isotope and entered time reference. Peak areas are integrated from this unsmoothed corrected signal.\n\n**Smoothed detection trace:** a Savitzky-Golay-filtered version of the corrected signal. The peak finder uses it to reduce noise-related false detections. The orange trace is displayed separately; it does not replace the corrected signal for area integration.")

    # Plot raw data with estimated baseline, then make the detection trace unmistakable
    # by overlaying it on the corrected signal in its own clearly labelled panel.
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
                        row_heights=[0.62, 0.38],
                        subplot_titles=("Raw radio-HPLC signal and estimated baseline",
                                        "Baseline-corrected signal and smoothed peak-detection trace"))
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", name="Raw signal", line=dict(width=1.35)), row=1, col=1)
    if baseline_mode != "None":
        fig.add_trace(go.Scatter(x=t, y=baseline, mode="lines", name="Estimated baseline", line=dict(width=2, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=corrected, mode="lines", name="Corrected signal (used for integration)",
                             line=dict(width=1.15, color="#65758b"), opacity=0.78), row=2, col=1)
    fig.add_trace(go.Scatter(x=t, y=processed_for_detection, mode="lines", name="Smoothed detection trace (used to find peaks)",
                             line=dict(width=2.7, color="#e87524")), row=2, col=1)
    for _, row in result.iterrows():
        if pd.notna(row["Start (min)"]) and pd.notna(row["End (min)"]) and float(row["End (min)"]) > float(row["Start (min)"]):
            x0, x1 = float(row["Start (min)"]), float(row["End (min)"])
            is_product = bool(row.get("Product peak", False)) or (product_id is not None and str(row["Peak ID"]) == str(product_id))
            fill = "rgba(0,160,90,0.20)" if is_product else "rgba(70,120,210,0.10)"
            fig.add_vrect(x0=x0, x1=x1, fillcolor=fill, line_width=1 if is_product else 0,
                          line_color="green" if is_product else "rgba(70,120,210,0.35)", row="all", col=1)
            if pd.notna(row["RT (min)"]):
                fig.add_vline(x=float(row["RT (min)"]), line_dash="dot", line_width=1,
                              line_color="green" if is_product else "grey", row="all", col=1)
                fig.add_annotation(x=float(row["RT (min)"]), y=float(row["Height"]) if pd.notna(row["Height"]) else 0.0,
                                   text=str(row["Peak ID"]), showarrow=True, arrowhead=2, yshift=8, row=1, col=1)
    fig.update_layout(height=790, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      margin=dict(l=25, r=20, t=95, b=25))
    fig.update_xaxes(title_text="Retention time (min)", row=2, col=1)
    fig.update_yaxes(title_text=str(signal_col), row=1, col=1)
    fig.update_yaxes(title_text="Baseline-corrected signal", row=2, col=1)
    if log_y_scale:
        if np.all(y > 0):
            fig.update_yaxes(type="log", row=1, col=1)
        else:
            st.warning("Log scale was requested, but the raw signal includes zero or negative values. The raw panel remains linear because a standard logarithmic axis cannot display those points.")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Peak results")
    display_cols = ["Peak ID", "Peak label", "RT (min)", "Height", "Prominence", "FWHM (min)", "Start (min)", "End (min)", "Area", "Area (%)", "Include in total", "Product peak", "Reference match"]
    st.dataframe(result[display_cols], use_container_width=True, hide_index=True)
    window_rows = result.loc[result["Include in total"].fillna(False).astype(bool) & result["Start (min)"].notna() & result["End (min)"].notna()].sort_values("Start (min)")
    previous_end = None
    has_overlap = False
    for _, wrow in window_rows.iterrows():
        if previous_end is not None and float(wrow["Start (min)"]) < previous_end:
            has_overlap = True
            break
        previous_end = float(wrow["End (min)"])
    if has_overlap:
        st.warning("Some included integration windows overlap. This can double-count activity in the total-area denominator; review and separate the boundaries before interpreting area percentages.")

    # Summary, exports and assumptions.
    channel_mapping_text = "Not applicable (non-AllinOne input)"
    if source_desc.startswith("AllinOne RTF"):
        channel_mapping_text = "; ".join(
            f"{ch}: {cfg['label']} [{cfg['unit']}] (provisional interpretation)"
            for ch, cfg in monitor_channel_info.items()
        ) or "No auxiliary channels configured"
    metadata = {
        "File": uploaded.name,
        "Input pipeline": ("AllinOne RTF -> timestamp/channel extraction -> canonical two-column analysis input" if source_desc.startswith("AllinOne RTF") else "Tabular file -> canonical two-column analysis input"),
        "Signal column": str(signal_col),
        "Auxiliary channel assignments": channel_mapping_text,
        "Time range": f"{t[0]:.4f}–{t[-1]:.4f} min",
        "Radionuclide": isotope,
        "Half-life (min)": half_life_min,
        "Baseline": (baseline_mode + (f" (lambda={asls_lam:g}, p={asls_p:g})" if baseline_mode.startswith("Asymmetric") else (f" (window={baseline_window} points, quantile={baseline_quantile:g})" if baseline_mode == "Rolling lower-quantile" else ""))),
        "Smoothing window (points)": smooth_window,
        "Peak detection": f"prominence ≥ {prominence:g}; minimum spacing {min_distance} min",
        "Decay correction": (f"To activity reference; isotope={isotope}; half-life={half_life_min:g} min; reference offset={time_offset_min:g} min" if decay_on else f"Off (isotope selected: {isotope})"),
        "Reference match": (f"UV RT={ref_rt:g} min; delay={detector_delay:g} min; tolerance={rt_tolerance:g}%" if use_ref else "Not used"),
        "Product peak": product_choice,
        "Sample stage": sample_stage,
        "Chromatographic metric": chrom_metric_label,
        "Chromatographic product fraction (%)": (round(chrom_value, 4) if chrom_value is not None else "Not calculated"),
        "RCY product activity (MBq)": (round(recovered_product_activity, 6) if recovered_product_activity is not None else "Not calculated"),
        "Non-decay-corrected activity yield / AY (%)": (round(non_decay_yield, 4) if non_decay_yield is not None else "Not calculated"),
        "Decay-corrected RCY (%)": (round(decay_corrected_yield, 4) if decay_corrected_yield is not None else "Not calculated"),
    }
    summary = {"Detected peaks": len(result), "Product peak": product_choice,
               "Chromatographic metric": chrom_metric_label,
               "Chromatographic product fraction": f"{chrom_value:.2f}%" if chrom_value is not None else "Not calculated",
               "Activity yield": f"{non_decay_yield:.2f}%" if non_decay_yield is not None else "Not calculated",
               "Decay-corrected RCY": f"{decay_corrected_yield:.2f}%" if decay_corrected_yield is not None else "Not calculated"}
    analysis_df = pd.DataFrame({"Time (min)": t, "Raw signal": y, "Estimated baseline": baseline,
                                "Baseline-corrected signal": corrected, "Smoothed detection trace": processed_for_detection})
    # Preserve all extracted AllinOne channels and original timestamps in the
    # full analysis workbook. The Processed trace sheet remains the selected
    # radioactivity channel used for peak analysis.
    raw_export = source_df.copy() if source_desc.startswith("AllinOne RTF") else analysis_input_df.copy()

    st.subheader("📤 Download results and report")
    notes = [
        "Peak numbers are ordered by retention time for convenience; numbering does not assign chemical identity.",
        "Confirm product identity by comparison with an authentic non-radioactive reference standard and account for the UV-to-radio-detector delay; spiking/co-injection can be used when appropriate.",
        f"{chrom_metric_label} is based on integrated product peak area divided by the sum of areas of peaks marked 'Include in total'. It is not isolated RCY. Sample stage: {sample_stage}.",
        "A product-to-comparison peak ratio is a pairwise comparison only; its two-peak percentage is not the same as RCP/RCC when other radioactive peaks are present.",
        "FWHM is reported at half prominence and is used as a peak-shape/resolution descriptor. Valley/base limits are the recommended starting integration window; FWHM-only limits can omit peak tails.",
        f"Decay correction uses the selected radionuclide ({isotope}; half-life {half_life_min:.3f} min) and the entered time from the activity reference to the first chromatogram sample. Verify the timing convention before interpreting corrected values." if decay_on else f"Decay correction was not applied. Selected isotope for any activity-based yield calculation: {isotope} (half-life {half_life_min:.3f} min).",
        "An isolated radiochemical yield requires starting and recovered activity measurements; it cannot be inferred from a radio-HPLC peak-area ratio alone.",
    ]
    # Build a report plot image for the PDF.
    plot_png = None
    try:
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        figm, ax = plt.subplots(figsize=(12, 4.2))
        ax.plot(t, y, label="Raw signal", linewidth=1.0)
        if baseline_mode != "None":
            ax.plot(t, baseline, label="Estimated baseline", linestyle="--", linewidth=1)
        for _, row in result.iterrows():
            if pd.notna(row["Start (min)"]) and pd.notna(row["End (min)"]) and row["End (min)"] > row["Start (min)"]:
                ax.axvspan(row["Start (min)"], row["End (min)"], alpha=0.12)
                ax.axvline(row["RT (min)"], linestyle=":", linewidth=.8)
                ax.text(row["RT (min)"], row["Height"] if pd.notna(row["Height"]) else 0.0, row["Peak ID"], fontsize=8)
        ax.set_xlabel("Retention time (min)")
        ax.set_ylabel(str(signal_col))
        ax.set_title("Radio-HPLC chromatogram with integration windows")
        ax.grid(alpha=.2)
        ax.legend(loc="best")
        figm.tight_layout()
        bio = BytesIO()
        figm.savefig(bio, format="png", dpi=150)
        plot_png = bio.getvalue()
        plt.close(figm)
    except Exception as e:
        warnings.warn(f"Could not render PDF plot: {e}")

    excel_bytes = build_excel(raw_export, analysis_df, result, metadata)
    csv_bytes = result.to_csv(index=False).encode("utf-8")
    st.download_button("Download Excel analysis workbook", data=excel_bytes,
                       file_name=f"{Path(uploaded.name).stem}_radioHPLC_analysis.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Download peak results (CSV)", data=csv_bytes,
                       file_name=f"{Path(uploaded.name).stem}_peak_results.csv", mime="text/csv")
    try:
        pdf_bytes = build_pdf(plot_png, result, summary, metadata, notes)
        st.download_button("Download PDF report", data=pdf_bytes,
                           file_name=f"{Path(uploaded.name).stem}_radioHPLC_report.pdf", mime="application/pdf")
    except Exception as exc:
        st.warning(f"PDF report generation is unavailable in this environment: {exc}")

    with st.expander("Method notes and references", expanded=False):
        st.markdown("""
        **AllinOne process channels.** The app can plot non-radioactivity channels against elapsed time. Channel 314299 is provisionally labelled pressure and 314323 temperature based on their observed signal behaviour; channel 314320 remains unidentified. These are hypotheses, not confirmed sensor assignments. Channel units and sensor locations must be verified from the AllinOne configuration. Auxiliary channels are not used in radio-HPLC peak detection or integration.

        **Peak identification.** The peak corresponding to the labelled product must be assigned using an appropriate reference standard (typically the non-radioactive analogue detected by UV), after accounting for the delay between inline UV and radioactivity detectors. Peak order or peak height is not a universal identity rule. A sample may be spiked with reference standard where retention-time variability makes comparison uncertain.

        **Chromatographic product fraction.** The selected product peak area is divided by the sum of areas marked *Include in total*. For a purified final-product/QC sample this is an RCP estimate; for a crude reaction mixture it is an RCC-style estimate; for an unspecified stage it is labelled only as a product area fraction. These labels do not establish identity or total activity recovery.

        **Pairwise comparison.** Product/comparison area ratio and the product fraction of that pair use only two selected peaks. They are not RCP/RCC unless those two peaks are the only relevant radioactive peaks in the denominator.

        **Radiochemical yield (RCY).** RCY is activity-based: recovered isolated product activity and starting activity are decay-corrected to the same reference time. When the recovered activity is total formulation activity, the selected RCP may be applied to estimate product-specific activity. Do not apply RCP twice if the recovered activity is already product-specific.

        **Estimated baseline.** The baseline is an algorithmic estimate of the slowly varying background beneath the chromatographic signal. It is subtracted from the raw signal; it is not a measured blank and must be visually reviewed. AsLS uses a smoothness penalty (lambda) and an asymmetry weight (p). The rolling lower-quantile option estimates the local lower envelope over a selected window.

        **Corrected signal.** This is the raw detector signal minus the estimated baseline. If decay correction is enabled, the corrected signal is then multiplied by the isotope-specific decay factor to refer it to the selected activity reference time. Peak integration uses this corrected, unsmoothed signal.

        **Smoothed detection trace.** This is a Savitzky-Golay filtered version of the corrected signal used only by the automatic peak-finding algorithm. It is displayed as the orange trace. Smoothing helps reduce noise-related false peaks; the unsmoothed corrected signal remains the basis for the reported integrated areas.

        **Peak prominence and minimum spacing.** Prominence is the vertical separation of a local maximum from its surrounding baseline/contour. A candidate must meet the selected prominence threshold. Minimum spacing is the smallest permitted time separation between detected maxima. These controls affect which candidate peaks are detected, not the manually selected product's chemical identity.

        **FWHM.** Full width at half prominence is calculated from the detected trace. It is shown to help evaluate peak shape and separation; the suggested integration limits are based on local minima/base estimates and should be reviewed.

        **References**
        - Gillings N, et al. *EANM guideline on the validation of analytical methods for radiopharmaceuticals.* EJNMMI Radiopharmacy and Chemistry. 2020;5:7. [Open access article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7016057/).
        - Coenen HH, et al. *Consensus nomenclature rules for radiopharmaceutical chemistry.* Radiochemical conversion (RCC), radiochemical purity (RCP) and radiochemical yield (RCY) definitions. [Consensus nomenclature discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC6465410/).
        - Radiochemistry, PET Imaging, and the Internet of Chemical Things. ACS Central Science. 2017. Describes logged synthesis-module data including pressure, temperature and radioactivity signals. [Article](https://pubs.acs.org/doi/full/10.1021/acscentsci.6b00178).
        - Nelson BJB, et al. *Good practices for 68Ga radiopharmaceutical production.* EJNMMI Radiopharmacy and Chemistry. 2022;7:27. [Open access article](https://link.springer.com/article/10.1186/s41181-022-00180-1).
        - IAEA. *Quality Control in the Production of Radiopharmaceuticals.* IAEA TECDOC-1856. 2018. [Publication](https://www.iaea.org/publications/12208/quality-control-in-the-production-of-radiopharmaceuticals).
        - Holland JP. *Chemical Kinetics of Radiolabelling Reactions.* Chemistry. 2018;24:16472–16483. [PubMed](https://pubmed.ncbi.nlm.nih.gov/29956853/). Describes integrated rate laws modified for radionuclide decay and competing radiochemical pathways.
        - Luurtsema G, et al. *EANM guideline for harmonisation on molar activity or specific activity of radiopharmaceuticals.* 2021. [Open access](https://pmc.ncbi.nlm.nih.gov/articles/PMC8502193/).

        This application is a research-use prototype. Validate the processing method and acceptance criteria for each tracer, radionuclide, HPLC method, detector configuration and intended use before relying on it for QC or batch release.
        """)

    st.caption("Radio-HPLC Workbench v15 · Research-use prototype · Example placeholders are not measured batch data. Review all inputs before reporting.")


with batch_tab:
    st.subheader("🧪 Batch preparation and order feasibility")
    if st.button("Reset batch and process-scenario inputs for a new run", key="reset_batch_process_inputs"):
        for _key in list(st.session_state.keys()):
            if _key.startswith(("batch_", "order_", "kin_", "proc_", "lag_")):
                del st.session_state[_key]
        st.rerun()
    st.caption("This module carries the selected radionuclide and the current Radio-HPLC product assignment into a separate batch worksheet. Confirm the activity measurement time, vial volume, product RCP and mass data before using any calculated quantity.")

    # Pull analytical outputs forward without silently treating crude RCC as final RCP.
    analytical_rcp = float(rcp) if rcp is not None and np.isfinite(rcp) else None
    analytical_rcc = float(rcc) if rcc is not None and np.isfinite(rcc) else None
    analysis_rcy = float(decay_corrected_yield) if decay_corrected_yield is not None and np.isfinite(decay_corrected_yield) else None
    analysis_rcy_is_placeholder = bool(st.session_state.get("radiohplc_activity_inputs_are_placeholders", False))
    product_label = str(product_choice) if "product_choice" in globals() else "Not assigned"
    st.markdown("#### Transferred from Radio-HPLC analysis")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Radionuclide", isotope)
    k2.metric("Selected product", product_label.split(" — ")[0] if product_label != "Not assigned" else "Not assigned")
    k3.metric("Final-product RCP", f"{analytical_rcp:.2f}%" if analytical_rcp is not None else "Not available")
    k4.metric("Illustrative decay-corrected RCY" if analysis_rcy_is_placeholder else "Decay-corrected RCY",
              f"{analysis_rcy:.2f}%" if analysis_rcy is not None else "Awaiting activity inputs")
    if analysis_rcy_is_placeholder:
        st.warning("The transferred RCY is based on illustrative placeholder activity values, not measured batch activity. Batch calculations below are demonstration calculations until the placeholders are replaced.")
    if analysis_rcy_is_placeholder:
        st.warning("PLACEHOLDER MODE: Batch values are prefilled so you can test the calculations and order planner. Do not use these example outputs as measured batch results or dispensing instructions.")
    if analytical_rcp is None and analytical_rcc is not None:
        st.warning(f"The Radio-HPLC tab supplied an RCC-style crude-mixture value of {analytical_rcc:.2f}%, not a final-product RCP. It will not be applied as vial purity.")
    if source_desc.startswith("AllinOne RTF"):
        report_start_act = source_df.attrs.get("reported_starting_activity_mbq")
        report_final_act = source_df.attrs.get("reported_final_product_activity_mbq")
        if report_start_act is None or report_final_act is None:
            st.info("Automatic transfer from the uploaded report: radionuclide, selected product, RCP and synthesis timestamps are available. Starting Activity and Final Product Activity are blank placeholders in this report, so those two dose-calibrator values must be entered manually before activity-based RCY can be calculated.")

    with st.expander("1. Batch and reference details", expanded=True):
        bmeta1, bmeta2, bmeta3 = st.columns(3)
        with bmeta1:
            batch_id = st.text_input("Batch / production ID", value=Path(uploaded.name).stem[:60], key="batch_id")
            tracer_name = st.text_input("Tracer / product name", value=Path(uploaded.name).stem[:60], key="batch_tracer")
        with bmeta2:
            # Keep batch fields synchronised when the corresponding activity is changed
            # in the Radio-HPLC analysis tab, while preserving a manual Batch-tab edit
            # when the upstream analysis value has not changed.
            hplc_start_sync = float(st.session_state.get("hplc_start_activity_mbq", start_activity if "start_activity" in globals() else 0.0))
            hplc_start_last = st.session_state.get("_last_synced_hplc_start_activity")
            if hplc_start_last is not None and not math.isclose(hplc_start_sync, float(hplc_start_last), rel_tol=0.0, abs_tol=1e-12):
                st.session_state["batch_start_activity"] = hplc_start_sync
            st.session_state["_last_synced_hplc_start_activity"] = hplc_start_sync
            batch_start_from_report = source_df.attrs.get("reported_starting_activity_mbq")
            batch_start_prefill = float(batch_start_from_report) if batch_start_from_report is not None else (hplc_start_sync if hplc_start_sync > 0 else 250.0)
            starting_activity_batch = st.number_input("Starting activity (MBq)", min_value=0.0,
                value=batch_start_prefill, step=1.0, key="batch_start_activity",
                help="Prefilled from the AllinOne report if the Starting Activity field contains a numeric value; otherwise transferred from the Radio-HPLC activity calculator or entered here from the dose-calibrator record.")
            activity_reference = st.text_input("Starting-activity reference", value="Start of synthesis / reference time", key="batch_activity_ref")
            sos_default = source_df.attrs.get("synthesis_start_datetime")
            fallback_ref_dt = datetime.combine(source_df["Date"].iloc[0].date(), source_df["Date"].iloc[0].time()) if "Date" in source_df else datetime.now()
            ref_dt_default = sos_default if isinstance(sos_default, datetime) else fallback_ref_dt
            activity_ref_date = st.date_input("Starting-activity reference date", value=ref_dt_default.date(), key="batch_activity_ref_date")
            activity_ref_time = st.time_input("Starting-activity reference time", value=ref_dt_default.time().replace(microsecond=0), key="batch_activity_ref_time")
        with bmeta3:
            batch_volume_from_report = source_df.attrs.get("reported_final_product_volume_ml")
            vial_volume_default = float(batch_volume_from_report) if batch_volume_from_report is not None and batch_volume_from_report > 0 else 1.0
            vial_volume_ml = st.number_input("Final vial volume (mL; example default if report blank)", min_value=0.001, value=vial_volume_default, step=0.1, format="%.3f", key="batch_vial_volume")
            if batch_volume_from_report is None:
                st.warning("The AllinOne report's Final Product Volume field is blank. The displayed 1.000 mL is an editable placeholder only; replace it with the measured final-vial volume before calculating concentrations or order volumes.")
        vial_activity_source = st.radio("How is final-vial activity obtained?", [
            "Measured final-vial activity (dose calibrator)",
            "Estimate from starting activity × decay-corrected RCY (planning only)"],
            index=0, key="batch_vial_activity_source")
        forecast_vial_activity = vial_activity_source.startswith("Estimate")
        eos_default = source_df.attrs.get("synthesis_end_datetime")
        fallback_vial_dt = source_df["Date"].iloc[-1].to_pydatetime() if "Date" in source_df else datetime.now()
        vial_dt_default = eos_default if isinstance(eos_default, datetime) else fallback_vial_dt
        vial_ref_date = st.date_input("Final-vial activity reference date", value=vial_dt_default.date(), key="batch_vial_ref_date")
        vial_ref_time = st.time_input("Final-vial activity reference time", value=vial_dt_default.time().replace(microsecond=0), key="batch_vial_ref_time")
        vial_reference_dt = datetime.combine(vial_ref_date, vial_ref_time)
        activity_reference_dt = datetime.combine(activity_ref_date, activity_ref_time)
        time_start_to_vial = (vial_reference_dt - activity_reference_dt).total_seconds() / 60.0
        if forecast_vial_activity:
            if starting_activity_batch > 0 and analysis_rcy is not None and time_start_to_vial >= 0:
                vial_total_activity = starting_activity_batch * (analysis_rcy / 100.0) * 2.0 ** (-time_start_to_vial / half_life_min)
                st.info(f"Planning estimate: {vial_total_activity:.3g} MBq of product-specific activity at {vial_reference_dt:%Y-%m-%d %H:%M}, using measured RCY {analysis_rcy:.2f}% and {time_start_to_vial:.2f} min elapsed. This is not a measured vial activity.")
            else:
                vial_total_activity = 0.0
                if time_start_to_vial < 0:
                    st.warning("The final-vial reference time is earlier than the starting-activity reference time. Correct the timestamps before forecasting activity.")
                else:
                    st.warning("A positive starting activity and activity-based RCY from the Radio-HPLC analysis are required for this estimate.")
        else:
            hplc_recovered_sync = float(st.session_state.get("hplc_recovered_activity_mbq", recovered_activity if "recovered_activity" in globals() else 0.0))
            hplc_recovered_last = st.session_state.get("_last_synced_hplc_recovered_activity")
            if hplc_recovered_last is not None and not math.isclose(hplc_recovered_sync, float(hplc_recovered_last), rel_tol=0.0, abs_tol=1e-12):
                st.session_state["batch_vial_activity"] = hplc_recovered_sync
            st.session_state["_last_synced_hplc_recovered_activity"] = hplc_recovered_sync
            batch_final_from_report = source_df.attrs.get("reported_final_product_activity_mbq")
            recovered_default = float(batch_final_from_report) if batch_final_from_report is not None else (hplc_recovered_sync if hplc_recovered_sync > 0 else 100.0)
            vial_total_activity = st.number_input("Measured final vial activity (MBq)", min_value=0.0,
                value=recovered_default, step=1.0, key="batch_vial_activity",
                help="Prefilled from the report or Radio-HPLC activity calculator when supplied. Otherwise enter the dose-calibrator measurement at the selected final-vial reference time.")
        if analysis_rcy_is_placeholder:
            st.info("Batch activity fields are prefilled from the Radio-HPLC example inputs: 250 MBq starting activity and 100 MBq total recovered-vial activity. They remain editable; replace them with measured values. The 1.000 mL vial volume, 10 µg tracer mass and 500 g/mol molecular mass elsewhere are also example placeholders.")
        dead_volume_ml = st.number_input("Unavailable / dead volume to retain (mL)", min_value=0.0,
            value=0.0, step=0.01, format="%.3f", key="batch_dead_volume",
            help="Reserve volume that cannot be reliably withdrawn. Set from the vial, syringe and transfer configuration used locally.")
        transfer_recovery_pct = st.number_input("Assumed transfer recovery (%)", min_value=0.1, max_value=100.0,
            value=100.0, step=0.5, key="batch_transfer_recovery",
            help="Empirical fraction of activity/mass expected to reach the order after adsorption, residual volume and transfer losses. Default 100% is an ideal upper bound, not a validated recovery. Replace with a measured local value.")
        st.warning("Order feasibility initially uses ideal transfer assumptions (0 mL dead volume and 100% transfer recovery). Enter locally measured dead volume and transfer recovery before relying on the calculated supply.")
        batch_elapsed = st.number_input("Time from vial activity measurement to planned dispensing (min)",
            min_value=0.0, value=0.0, step=1.0, key="batch_elapsed_to_dispense")
        st.caption(f"Decay calculations use {isotope} half-life = {half_life_min:.3f} min. The vial-to-dispensing time is measured from the vial activity measurement. In forecast mode, the separate starting-reference-to-vial time is used only to estimate a future vial activity from RCY.")

    with st.expander("2. Product activity, concentration and molar/specific activity", expanded=True):
        if analytical_rcp is not None:
            rcp_for_batch = analytical_rcp
            st.info(f"Using final-product RCP transferred from Radio-HPLC: {rcp_for_batch:.2f}%.")
        else:
            use_manual_rcp = st.checkbox("Enter an independently measured final-vial RCP", value=False, key="batch_manual_rcp_enable")
            rcp_for_batch = st.number_input("Final-vial RCP (%)", min_value=0.0, max_value=100.0, value=95.0,
                step=0.1, key="batch_manual_rcp") if use_manual_rcp else None
        if forecast_vial_activity:
            already_specific = True
            st.caption("The forecast uses activity-based RCY to estimate desired-product activity directly. RCP is not applied again, preventing double correction.")
        else:
            activity_basis = st.radio("Final vial activity basis", [
                "Total formulation activity (apply RCP to estimate product activity)",
                "Already product-specific activity (do not apply RCP again)"],
                index=0, key="batch_activity_basis",
                help="Choose total formulation activity when the dose calibrator measures product plus radioactive impurities. Choose product-specific only when the activity has already been corrected for radioactive impurities.")
            already_specific = activity_basis.startswith("Already")
        try:
            product_activity_meas = product_activity_from_vial(vial_total_activity, rcp_for_batch, already_specific)
            product_activity_now = product_activity_meas * 2.0 ** (-batch_elapsed / half_life_min)
            total_conc = vial_total_activity / vial_volume_ml
            product_conc_now = product_activity_now / vial_volume_ml
            bc1, bc2, bc3 = st.columns(3)
            bc1.metric("Product-attributable activity at measurement", f"{product_activity_meas:.3g} MBq")
            bc2.metric("Product activity at planned dispensing", f"{product_activity_now:.3g} MBq")
            bc3.metric("Product activity concentration", f"{product_conc_now:.3g} MBq/mL")
        except ValueError as exc:
            product_activity_meas = product_activity_now = product_conc_now = None
            total_conc = vial_total_activity / vial_volume_ml
            st.warning(str(exc))
        if forecast_vial_activity:
            st.caption(f"Forecast product-specific activity concentration: {total_conc:.4g} MBq/mL. The RCY estimate is already product-specific; RCP is not applied again.")
        else:
            st.caption(f"Total-formulation activity concentration: {total_conc:.4g} MBq/mL. Product activity concentration applies the selected final-vial RCP once, then applies decay to the dispensing time.")

        # Compute an activity-based RCY directly from values entered in Batch preparation.
        # This supports users who enter dose-calibrator measurements here rather than
        # returning to the Radio-HPLC analysis tab. RCP is applied only to total-formulation
        # activity and only once; product-specific activity is not corrected again.
        batch_activity_yield = None
        batch_decay_corrected_rcy = None
        batch_rcy_product_activity = None
        if (not forecast_vial_activity and starting_activity_batch > 0 and
                product_activity_meas is not None and time_start_to_vial >= 0):
            batch_rcy_product_activity = float(product_activity_meas)
            batch_activity_yield = batch_rcy_product_activity / starting_activity_batch * 100.0
            batch_decay_corrected_rcy = decay_corrected_rcy(
                starting_activity_batch, batch_rcy_product_activity,
                time_start_to_vial, half_life_min
            )
            rcy_source_for_batch = "Calculated from Batch preparation activity inputs"
            by1, by2, by3 = st.columns(3)
            by1.metric("Product activity used for RCY", f"{batch_rcy_product_activity:.4g} MBq")
            by2.metric("Non-decay-corrected activity yield", f"{batch_activity_yield:.2f}%")
            by3.metric("Decay-corrected RCY", f"{batch_decay_corrected_rcy:.2f}%")
            st.caption(f"Batch-derived RCY uses {starting_activity_batch:.4g} MBq at {activity_reference_dt:%Y-%m-%d %H:%M} and {batch_rcy_product_activity:.4g} MBq product-attributable activity at {vial_reference_dt:%Y-%m-%d %H:%M}; Δt = {time_start_to_vial:.2f} min. This is the RCY value passed to Process exploration.")
            if batch_decay_corrected_rcy > 100.0:
                st.warning("Batch-derived decay-corrected RCY exceeds 100%. Check dose-calibrator settings, geometry, activity reference times, vial RCP and whether the input activity is already product-specific.")
        else:
            rcy_source_for_batch = "Transferred from Radio-HPLC analysis" if analysis_rcy is not None else "Not available"
            if not forecast_vial_activity and starting_activity_batch > 0 and product_activity_meas is None:
                if rcp_for_batch is None and not already_specific:
                    st.info("The selected chromatogram is not currently classified as a purified final-product/QC sample, so no final-product RCP is available to apply to total vial activity. Confirm the sample stage in Radio-HPLC analysis or select product-specific activity only when independently established.")
                else:
                    st.info("Check that final-vial activity is positive and that the activity basis and reference timestamps are valid.")
            elif not forecast_vial_activity and starting_activity_batch <= 0:
                st.info("Starting activity is not available in this AllinOne report. Enter the measured activity added to the reaction to calculate RCY. The raw HPLC detector signal is not the total starting activity.")

        mass_col, mw_col = st.columns(2)
        with mass_col:
            tracer_mass_ug = st.number_input("Parent-tracer mass in final vial (µg; example placeholder)", min_value=0.0,
                value=10.0, step=0.1, format="%.4f", key="batch_tracer_mass",
                help="Enter an independently measured or otherwise justified mass of the same parent tracer (radioactive plus non-radioactive molecules), not the mass of the entire formulation or excipients.")
        with mw_col:
            molecular_weight = st.number_input("Tracer molecular mass (g/mol; example placeholder)", min_value=0.0,
                value=500.0, step=1.0, format="%.3f", key="batch_molecular_weight")
        st.caption("The 10 µg parent-tracer mass and 500 g/mol molecular mass are generic demonstration values, not inferred from the report. Replace both with tracer-specific information before using molar or specific activity.")
        if product_activity_now is not None and tracer_mass_ug > 0 and molecular_weight > 0:
            try:
                spec = molar_and_specific_activity(product_activity_now, tracer_mass_ug, molecular_weight)
                sp1, sp2, sp3 = st.columns(3)
                sp1.metric("Tracer amount", f"{spec['amount_umol']:.5g} µmol")
                sp2.metric("Molar activity", f"{spec['molar_activity_GBq_per_umol']:.5g} GBq/µmol")
                sp3.metric("Specific activity", f"{spec['specific_activity_GBq_per_mg']:.5g} GBq/mg")
                st.caption("Molar/specific activity requires a measured or otherwise justified amount of the parent tracer. Molecular mass alone cannot determine it. These are apparent values if the entered mass includes carrier or chemically identical non-radioactive tracer.")
            except ValueError as exc:
                st.warning(str(exc))
        else:
            st.info("Enter both tracer molecular mass and measured parent-tracer mass to calculate molar and mass-specific activity. Do not infer total tracer mass from radioactivity and molecular mass alone.")

    st.markdown("#### 3. Prepare an order from the available batch")
    order_mode = st.selectbox("Order requirement", [
        "Required product activity (MBq)",
        "Required activity concentration and final volume",
        "Required parent-tracer mass (µg)",
        "Target specific activity for a specified product activity"], key="batch_order_mode")
    o1, o2 = st.columns(2)
    with o1:
        if order_mode == "Required product activity (MBq)":
            requested_activity = st.number_input("Requested product activity (MBq; example order)", min_value=0.0, value=5.0, step=1.0, key="order_activity")
            requested_final_volume = None
            requested_concentration = None
            requested_mass = None
            requested_specific_activity = None
        elif order_mode == "Required activity concentration and final volume":
            requested_concentration = st.number_input("Target product activity concentration (MBq/mL; example order)", min_value=0.0, value=10.0, step=1.0, key="order_conc")
            requested_final_volume = st.number_input("Requested final order volume (mL)", min_value=0.001, value=1.0, step=0.1, key="order_final_volume")
            requested_activity = requested_concentration * requested_final_volume
            requested_mass = None
            requested_specific_activity = None
        elif order_mode == "Required parent-tracer mass (µg)":
            requested_mass = st.number_input("Requested parent-tracer mass (µg; example order)", min_value=0.0, value=1.0, step=0.1, key="order_mass")
            requested_activity = None
            requested_final_volume = None
            requested_concentration = None
            requested_specific_activity = None
        else:
            requested_activity = st.number_input("Required delivered product activity (MBq; example order)", min_value=0.0, value=5.0, step=1.0, key="order_sa_activity")
            requested_specific_activity = st.number_input("Target specific activity (GBq/mg)", min_value=0.000001, value=0.1, step=0.01, format="%.6f", key="order_target_sa")
            requested_mass = None
            requested_final_volume = None
            requested_concentration = None
    with o2:
        post_dilution_volume = st.number_input("Planned final preparation volume (mL)", min_value=0.001, value=1.0, step=0.1, key="order_prep_volume")
        order_decay_minutes = st.number_input("Additional time to order-use reference (min)", min_value=0.0, value=0.0, step=1.0, key="order_use_delay")

    order_plan = {"order_requirement": order_mode, "requested_activity_mbq": None,
                  "requested_mass_ug": requested_mass, "target_specific_activity_GBq_mg": requested_specific_activity,
                  "draw_volume_ml": None, "feasible": False, "usable_product_activity_mbq": None,
                  "order_use_delay_min": order_decay_minutes}
    if product_activity_now is not None and product_conc_now is not None and product_conc_now > 0:
        stock_product_conc_at_order = product_conc_now * 2.0 ** (-order_decay_minutes / half_life_min)
        available_product_volume = max(vial_volume_ml - dead_volume_ml, 0.0)
        transfer_fraction = transfer_recovery_pct / 100.0
        available_product_activity_at_order = stock_product_conc_at_order * available_product_volume * transfer_fraction
        available_mass_ug = (tracer_mass_ug if tracer_mass_ug > 0 else None)
        required_activity_order = None
        required_draw_ml = None
        if order_mode == "Target specific activity for a specified product activity":
            required_activity_order = float(requested_activity or 0.0)
            required_draw_ml = required_activity_order / (stock_product_conc_at_order * transfer_fraction) if stock_product_conc_at_order > 0 else None
            if available_mass_ug is not None and product_activity_now > 0:
                current_sa_at_order = (stock_product_conc_at_order / 1000.0) / (tracer_mass_ug / 1000.0 / vial_volume_ml)
                desired_total_mass_mg = (required_activity_order / 1000.0) / float(requested_specific_activity)
                delivered_parent_mass_mg = (tracer_mass_ug / 1000.0) * (required_draw_ml / vial_volume_ml) * transfer_fraction if required_draw_ml is not None else 0.0
                additional_carrier_mass_ug = (desired_total_mass_mg - delivered_parent_mass_mg) * 1000.0
                sa_data_available = True
            else:
                current_sa_at_order = None
                additional_carrier_mass_ug = None
                sa_data_available = False
        elif order_mode == "Required parent-tracer mass (µg)":
            if available_mass_ug is None:
                st.warning("A measured parent-tracer mass is required for a mass-based order. Enter it above; molecular mass alone is insufficient.")
                required_draw_ml = None
            else:
                mass_conc = available_mass_ug / vial_volume_ml
                required_draw_ml = requested_mass / (mass_conc * transfer_fraction) if mass_conc > 0 else None
                required_activity_order = (requested_mass / available_mass_ug) * (stock_product_conc_at_order * vial_volume_ml) if available_mass_ug > 0 else 0.0
        else:
            required_activity_order = float(requested_activity or 0.0)
            if order_mode == "Required activity concentration and final volume":
                required_activity_order = float(requested_concentration or 0.0) * float(requested_final_volume or 0.0)
            required_draw_ml = required_activity_order / (stock_product_conc_at_order * transfer_fraction) if stock_product_conc_at_order > 0 else None
        order_plan.update({"requested_activity_mbq": float(required_activity_order) if required_activity_order is not None else None,
                           "draw_volume_ml": float(required_draw_ml) if required_draw_ml is not None else None,
                           "usable_product_activity_mbq": float(available_product_activity_at_order),
                           "withdrawable_stock_volume_ml": float(available_product_volume),
                           "stock_product_concentration_at_use_MBq_mL": float(stock_product_conc_at_order),
                           "transfer_recovery_pct": float(transfer_recovery_pct)})
        if required_draw_ml is not None and required_draw_ml > 0:
            draw_ok = required_draw_ml <= available_product_volume + 1e-9
            if order_mode == "Target specific activity for a specified product activity":
                draw_ok = draw_ok and sa_data_available and additional_carrier_mass_ug is not None and additional_carrier_mass_ug >= -1e-8
            if order_mode == "Required activity concentration and final volume":
                draw_ok = draw_ok and required_draw_ml <= float(requested_final_volume) + 1e-9
            order_plan["feasible"] = bool(draw_ok)
            max_activity = available_product_activity_at_order
            max_volume = available_product_volume
            if draw_ok:
                st.success("The requested order is feasible using the entered batch assumptions.")
                r1, r2, r3 = st.columns(3)
                r1.metric("Product stock to draw", f"{required_draw_ml:.3f} mL")
                r2.metric("Usable product activity at use", f"{available_product_activity_at_order:.3g} MBq")
                r3.metric("Remaining withdrawable volume", f"{max(available_product_volume-required_draw_ml,0):.3f} mL")
                if order_mode == "Required activity concentration and final volume":
                    diluent = max(float(requested_final_volume) - required_draw_ml, 0.0)
                    st.write(f"Calculated diluent / make-up volume: **{diluent:.3f} mL** to reach the requested final volume.")
                if order_mode == "Target specific activity for a specified product activity":
                    st.write(f"Current estimated specific activity at use: **{current_sa_at_order:.5g} GBq/mg**.")
                    st.write(f"Additional non-radioactive parent tracer required to reach the lower target specific activity: **{max(additional_carrier_mass_ug, 0.0):.4g} µg**.")
                if order_mode in {"Required product activity (MBq)", "Target specific activity for a specified product activity"} and required_activity_order > 0:
                    st.write(f"Resulting product activity concentration at the planned final volume ({post_dilution_volume:.3f} mL): **{required_activity_order / post_dilution_volume:.4g} MBq/mL**.")
                st.caption("This is a mathematical preparation estimate, not an authorised dispensing instruction. Confirm vial homogeneity, adsorption, dead volume, residual activity, sterility, radionuclidic identity and local procedures.")
            else:
                if order_mode == "Required parent-tracer mass (µg)" and available_mass_ug:
                    max_order_mass = available_mass_ug * (available_product_volume / vial_volume_ml) * transfer_fraction
                    max_order_activity = available_product_activity_at_order
                else:
                    max_order_activity = available_product_activity_at_order
                    max_order_mass = None
                st.error("The requested order exceeds the calculated usable product supply or would require a draw volume larger than the order's final volume.")
                if order_mode == "Required activity concentration and final volume":
                    max_conc_at_final_volume = max_activity / float(requested_final_volume)
                    st.info(f"Alternative: at {requested_final_volume:.3f} mL final volume, the maximum achievable product activity concentration is approximately **{max_conc_at_final_volume:.3g} MBq/mL** before operational losses.")
                elif order_mode == "Target specific activity for a specified product activity":
                    if not sa_data_available:
                        st.info("Alternative: provide measured parent-tracer mass and molecular mass to assess specific activity. Molecular mass alone is not enough.")
                    elif additional_carrier_mass_ug is not None and additional_carrier_mass_ug < 0:
                        st.info(f"The requested specific activity ({requested_specific_activity:.5g} GBq/mg) is higher than the current stock estimate ({current_sa_at_order:.5g} GBq/mg). Adding carrier cannot increase specific activity; use a higher-activity-per-mass batch or a validated purification/concentration step.")
                elif order_mode == "Required parent-tracer mass (µg)" and max_order_mass is not None:
                    st.info(f"Alternative: the maximum mass supported by the current vial is approximately **{max_order_mass:.4g} µg** (at the current mass/activity basis). Consider splitting the request or preparing another batch.")
                else:
                    st.info(f"Alternative: the maximum product activity available at the selected use time is approximately **{max_activity:.3g} MBq**. Consider reducing the requested activity, splitting the order, or preparing an additional batch.")
                st.caption(f"Calculated draw required: {required_draw_ml:.3f} mL; withdrawable stock volume after dead-volume reserve: {available_product_volume:.3f} mL; assumed transfer recovery: {transfer_recovery_pct:.1f}%.")
        else:
            st.info("Enter a positive order requirement to calculate a preparation plan.")
    else:
        st.warning("A valid product-specific activity concentration cannot yet be calculated. Confirm vial activity and supply a valid final-product RCP, or explicitly identify the entered vial activity as already product-specific.")

    # Shared state for the kinetic exploration tab and export.
    rcy_for_process = batch_decay_corrected_rcy if batch_decay_corrected_rcy is not None else analysis_rcy
    rcy_source_for_process = rcy_source_for_batch if batch_decay_corrected_rcy is not None else ("Transferred from Radio-HPLC analysis" if analysis_rcy is not None else "Missing activity measurements")
    st.session_state["radiohplc_batch_context"] = {
        "batch_id": batch_id, "tracer_name": tracer_name, "isotope": isotope,
        "selected_product_peak_id": product_id,
        "selected_product_peak_label": product_label,
        "sample_stage": sample_stage,
        "half_life_min": half_life_min, "starting_activity_mbq": starting_activity_batch,
        "vial_activity_mbq": vial_total_activity, "vial_volume_ml": vial_volume_ml,
        "dead_volume_ml": dead_volume_ml, "transfer_recovery_pct": transfer_recovery_pct,
        "rcp_pct": rcp_for_batch, "rcy_pct": rcy_for_process,
        "rcy_source": ("Illustrative placeholder activity inputs" if analysis_rcy_is_placeholder else rcy_source_for_process),
        "rcy_is_placeholder": bool(analysis_rcy_is_placeholder),
        "activity_input_basis": str(st.session_state.get("hplc_activity_input_basis", "")),
        "analysis_rcy_pct": analysis_rcy,
        "synthesis_window_duration_min": float(source_df.attrs.get("reported_synthesis_window_min") or source_df.attrs.get("reported_synthesis_duration_min") or 0.0),
        "synthesis_start_datetime": source_df.attrs.get("synthesis_start_datetime").isoformat() if isinstance(source_df.attrs.get("synthesis_start_datetime"), datetime) else None,
        "synthesis_end_datetime": source_df.attrs.get("synthesis_end_datetime").isoformat() if isinstance(source_df.attrs.get("synthesis_end_datetime"), datetime) else None,
        "product_activity_at_measurement_mbq": product_activity_meas,
        "product_activity_now_mbq": product_activity_now,
        "product_activity_concentration_mbq_ml": product_conc_now,
        "molecular_weight_g_mol": molecular_weight, "tracer_mass_ug": tracer_mass_ug,
        "withdrawable_volume_ml": max(vial_volume_ml-dead_volume_ml, 0.0),
        "vial_activity_source": vial_activity_source,
        "starting_activity_reference": activity_reference,
        **order_plan,
        "starting_activity_reference_datetime": datetime.combine(activity_ref_date, activity_ref_time).isoformat(),
        "vial_activity_reference_datetime": vial_reference_dt.isoformat(),
        "elapsed_start_to_vial_min": time_start_to_vial,
    }

    batch_export = pd.DataFrame([st.session_state["radiohplc_batch_context"]])
    st.download_button("Download batch preparation summary (CSV)", data=batch_export.to_csv(index=False).encode("utf-8"),
        file_name=f"{batch_id or 'batch'}_batch_preparation.csv", mime="text/csv")
    batch_xlsx_io = BytesIO()
    with pd.ExcelWriter(batch_xlsx_io, engine="openpyxl") as batch_writer:
        batch_export.to_excel(batch_writer, sheet_name="Batch and order", index=False)
        for _ws in batch_writer.book.worksheets:
            _ws.freeze_panes = "A2"
            for _col in _ws.columns:
                _ws.column_dimensions[_col[0].column_letter].width = min(max(max(len(str(_c.value or "")) for _c in _col)+2, 14), 42)
    st.download_button("Download batch preparation summary (Excel)", data=batch_xlsx_io.getvalue(),
        file_name=f"{batch_id or 'batch'}_batch_preparation.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")



with process_tab:
    st.subheader("🔬 Chromatographic exploration")
    st.caption("This workspace explores the measured radio-HPLC chromatogram and co-recorded AllinOne channels. It does not infer reaction kinetics from a downstream QC chromatogram. Peak identity must be established independently; pressure/temperature channel assignments and sensor locations remain provisional until verified.")

    batch_ctx = st.session_state.get("radiohplc_batch_context", {})
    if batch_ctx:
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Radionuclide", str(batch_ctx.get("isotope", isotope)))
        p2.metric("Product peak", str(batch_ctx.get("selected_product_peak_id") or "Not assigned"))
        p3.metric("RCP / product fraction", f"{batch_ctx['rcp_pct']:.2f}%" if batch_ctx.get("rcp_pct") is not None else "Not available")
        p4.metric("Activity-based RCY", f"{batch_ctx['rcy_pct']:.2f}%" if batch_ctx.get("rcy_pct") is not None and not batch_ctx.get("rcy_is_placeholder", False) else "Not measured")
        if batch_ctx.get("rcy_is_placeholder", False):
            st.caption("The batch context contains an illustrative RCY placeholder. It is not used as an experimental chromatographic measurement.")
    else:
        st.info("Batch preparation has not yet supplied batch context. Peak and chromatographic exploration can still be performed.")

    explorer_tabs = st.tabs(["📊 Peak characterisation", "🌡️ Instrument-log relationships", "🧬 Peak-shape simulation", "⚙️ Column theory & multi-run comparison"])

    # ------------------------------------------------------------------
    # 1. Peak characterisation
    # ------------------------------------------------------------------
    with explorer_tabs[0]:
        st.markdown("#### 📊 Experimental peak-characterisation summary")
        st.caption("Metrics are calculated from the current detected/integrated peaks. The 10%-height asymmetry is a descriptive b/a estimate; Gaussian-equivalent plate number and baseline width require approximately Gaussian peak shapes. These are not a substitute for validated system-suitability calculations.")
        if result.empty:
            st.info("No peaks are currently available. Adjust detection settings in Radio-HPLC analysis.")
        else:
            peak_metrics_rows = []
            ordered_peaks = result.sort_values("RT (min)").reset_index(drop=True)
            per_peak_metrics = []
            for _, peak_row in ordered_peaks.iterrows():
                met = chromatographic_peak_shape_metrics(
                    t, corrected, float(peak_row["RT (min)"],), float(peak_row["FWHM (min)"],),
                    float(peak_row["Start (min)"],) if pd.notna(peak_row["Start (min)"]) else None,
                    float(peak_row["End (min)"]) if pd.notna(peak_row["End (min)"]) else None,
                )
                per_peak_metrics.append(met)
            for i, (_, peak_row) in enumerate(ordered_peaks.iterrows()):
                met = per_peak_metrics[i]
                rs_next = np.nan
                if i < len(ordered_peaks)-1:
                    next_row = ordered_peaks.iloc[i+1]
                    fwhm_1 = float(peak_row["FWHM (min)"])
                    fwhm_2 = float(next_row["FWHM (min)"])
                    if fwhm_1 > 0 and fwhm_2 > 0:
                        baseline_w_1 = 1.699*fwhm_1
                        baseline_w_2 = 1.699*fwhm_2
                        rs_next = 2.0*(float(next_row["RT (min)"])-float(peak_row["RT (min)"]))/(baseline_w_1+baseline_w_2)
                peak_metrics_rows.append({
                    "Peak ID": str(peak_row["Peak ID"]), "Peak label": str(peak_row["Peak label"]),
                    "RT (min)": float(peak_row["RT (min)"],), "Height": float(peak_row["Height"]),
                    "Area": float(peak_row["Area"]), "Area (%)": float(peak_row["Area (%)"]),
                    "FWHM (min)": float(peak_row["FWHM (min)"],),
                    "Asymmetry b/a (10%)": met["Asymmetry (b/a, 10%)"],
                    "Tailing factor (10%)": met["Tailing factor (10%)"],
                    "Plate number N (Gaussian approx.)": met["Plate number N (Gaussian/FWHM)"],
                    "Estimated baseline width (min)": met["Estimated baseline width (min)"],
                    "Approx. Rs to next peak": rs_next,
                    "Included in area total": bool(peak_row["Include in total"]),
                })
            metrics_df = pd.DataFrame(peak_metrics_rows)
            st.dataframe(metrics_df.style.format({
                "RT (min)": "{:.4f}", "Height": "{:.4g}", "Area": "{:.4g}", "Area (%)": "{:.2f}",
                "FWHM (min)": "{:.4f}", "Asymmetry b/a (10%)": "{:.3f}",
                "Tailing factor (10%)": "{:.3f}", "Plate number N (Gaussian approx.)": "{:.0f}",
                "Estimated baseline width (min)": "{:.4f}", "Approx. Rs to next peak": "{:.2f}"
            }, na_rep="—"), use_container_width=True, hide_index=True)
            st.download_button("Export peak-characterisation metrics (CSV)", data=metrics_df.to_csv(index=False).encode("utf-8"),
                               file_name=f"{Path(uploaded.name).stem}_chromatographic_metrics.csv", mime="text/csv")
            st.markdown("##### Interpretation guide")
            st.markdown("""
            - **Retention time (RT):** elapsed time to the peak apex on the current chromatogram time axis.
            - **FWHM:** width at half maximum/prominence as estimated by the peak finder.
            - **Asymmetry b/a:** trailing half-width divided by leading half-width at 10% of the local peak height. Values near 1 indicate approximate symmetry; values above 1 indicate tailing.
            - **Tailing factor:** (a+b)/(2a) using the same 10% crossings. This is a descriptive metric and is not automatically equivalent to a compendial USP tailing-factor result.
            - **Plate number N:** calculated as 5.54(RT/FWHM)², a Gaussian approximation. It is not reliable for strongly asymmetric, unresolved or fronting peaks.
            - **Approximate resolution:** uses a Gaussian conversion from FWHM to baseline width (w_b ≈ 1.699×FWHM). Treat as a screening estimate, especially for overlapping peaks.
            """)

    # ------------------------------------------------------------------
    # 2. Instrument-log relationships
    # ------------------------------------------------------------------
    with explorer_tabs[1]:
        st.markdown("#### Co-recorded AllinOne channels")
        if not source_desc.startswith("AllinOne RTF") or "Date" not in source_df.columns:
            st.info("Upload an AllinOne RTF report to inspect its timestamped auxiliary channels. For ordinary CSV/Excel chromatograms, only the chromatogram is available unless auxiliary columns are supplied separately.")
        else:
            st.caption("All channels below come from the same timestamped report rows. The x-axis is elapsed time from the first logged row, not a confirmed HPLC injection marker. The app cannot verify whether an auxiliary sensor is located at the column, reactor, fluid path or another subsystem.")
            process_time = pd.to_numeric(source_df["Elapsed time (min)"], errors="coerce").to_numpy(dtype=float)
            channel_ids = [str(c) for c in source_df.columns if c not in {"Date", "Elapsed time (min)", "Elapsed time (s)"} and pd.api.types.is_numeric_dtype(source_df[c])]
            channel_values = {ch: pd.to_numeric(source_df[ch], errors="coerce").to_numpy(dtype=float) for ch in channel_ids}
            channel_labels = {}
            for ch in channel_ids:
                if ch == str(signal_col):
                    channel_labels[ch] = f"Radioactivity detector · {ch} (MBq/mL; selected analysis signal)"
                elif ch in monitor_channel_info:
                    cfg = monitor_channel_info[ch]
                    channel_labels[ch] = f"{cfg['label']} · {ch} ({cfg['unit']})"
                else:
                    channel_labels[ch] = f"Auxiliary channel · {ch} (unit unverified)"
            offset_col1, offset_col2 = st.columns(2)
            with offset_col1:
                log_zero_offset = st.number_input("Offset between first logger row and HPLC injection reference (min)", min_value=-240.0, max_value=240.0, value=0.0, step=0.1,
                    key="chrom_log_injection_offset", help="Use only if the HPLC injection/recording time is independently known. The default aligns all co-recorded channels at the first logger row; it does not assert that this is the injection event.")
            with offset_col2:
                operation_note = st.text_input("Operator annotation for this logged interval", value="Not identified from report", key="chrom_log_operation_note")
            plot_time = process_time + float(log_zero_offset)
            show_channels = st.multiselect("Channels to display", channel_ids,
                default=[ch for ch in channel_ids if ch == str(signal_col) or monitor_channel_info.get(ch, {}).get("show", False)],
                format_func=lambda ch: channel_labels.get(ch, ch), key="chrom_log_show_channels")
            if not show_channels:
                show_channels = [str(signal_col)] if str(signal_col) in channel_ids else channel_ids[:1]
            sync_fig = make_subplots(rows=len(show_channels), cols=1, shared_xaxes=True,
                vertical_spacing=min(0.10, 0.20/max(1, len(show_channels))),
                subplot_titles=[channel_labels[ch] for ch in show_channels])
            for row_idx, ch in enumerate(show_channels, start=1):
                vals = channel_values[ch]
                ok = np.isfinite(plot_time) & np.isfinite(vals)
                sync_fig.add_trace(go.Scatter(x=plot_time[ok], y=vals[ok], mode="lines", name=channel_labels[ch],
                    line=dict(width=1.4), hovertemplate="Aligned time: %{x:.3f} min<br>Value: %{y:.5g}<extra></extra>"), row=row_idx, col=1)
                sync_fig.update_yaxes(title_text=ch, row=row_idx, col=1)
            sync_fig.update_xaxes(title_text="Logger elapsed time + entered offset (min)", row=len(show_channels), col=1)
            sync_fig.update_layout(height=max(420, 185*len(show_channels)), hovermode="x unified", showlegend=False,
                                   title=f"Co-recorded instrument traces · {operation_note}")
            st.plotly_chart(sync_fig, use_container_width=True)

            auxiliary_ids = [ch for ch in channel_ids if ch != str(signal_col)]
            if auxiliary_ids:
                st.markdown("##### 2D channel relationship")
                ca, cb, cc = st.columns(3)
                with ca:
                    x_ch = st.selectbox("X channel", auxiliary_ids, index=0, format_func=lambda ch: channel_labels[ch], key="chrom_rel_x")
                with cb:
                    y_options = [ch for ch in auxiliary_ids if ch != x_ch] or auxiliary_ids
                    y_ch = st.selectbox("Y channel", y_options, index=0, format_func=lambda ch: channel_labels[ch], key="chrom_rel_y")
                with cc:
                    colour_by = st.selectbox("Colour by", [str(signal_col), "Time"] + auxiliary_ids,
                        format_func=lambda ch: "Radioactivity signal" if ch == str(signal_col) else ("Elapsed time" if ch == "Time" else channel_labels[ch]),
                        key="chrom_rel_colour")
                xv, yv = channel_values[x_ch], channel_values[y_ch]
                cv = plot_time if colour_by == "Time" else channel_values[colour_by]
                ok = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(cv)
                scatter = go.Figure(go.Scatter(x=xv[ok], y=yv[ok], mode="markers",
                    marker=dict(size=6, color=cv[ok], colorscale="Viridis", showscale=True,
                                colorbar=dict(title="Time" if colour_by == "Time" else channel_labels[colour_by])),
                    text=plot_time[ok], hovertemplate="X: %{x:.5g}<br>Y: %{y:.5g}<br>Aligned time: %{text:.3f} min<extra></extra>"))
                scatter.update_layout(height=480, xaxis_title=channel_labels[x_ch], yaxis_title=channel_labels[y_ch],
                                      title="Co-recorded channel relationship (colour indicates radioactivity/time/selected channel)")
                st.plotly_chart(scatter, use_container_width=True)
                st.caption("Curves, clusters or loops can reflect a changing process state, sensor lag or a shared time trend. Correlation does not establish that the channels are physically pressure and temperature or that they affect the column.")

                st.markdown("##### 3D co-recorded channel view")
                z_options = [str(signal_col)] + [ch for ch in auxiliary_ids if ch not in {x_ch, y_ch}]
                z_ch = st.selectbox("Z channel", z_options,
                    format_func=lambda ch: "Radioactivity detector · " + ch if ch == str(signal_col) else channel_labels[ch],
                    key="chrom_rel_z")
                zv = channel_values[z_ch]
                valid3 = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(zv) & np.isfinite(plot_time)
                scatter3d = go.Figure(go.Scatter3d(x=xv[valid3], y=yv[valid3], z=zv[valid3], mode="markers+lines",
                    marker=dict(size=3, color=plot_time[valid3], colorscale="Turbo", showscale=True,
                                colorbar=dict(title="Aligned time (min)")),
                    text=plot_time[valid3], hovertemplate="X: %{x:.5g}<br>Y: %{y:.5g}<br>Z: %{z:.5g}<br>Time: %{text:.3f} min<extra></extra>"))
                scatter3d.update_layout(height=600, scene=dict(xaxis_title=channel_labels[x_ch],
                    yaxis_title=channel_labels[y_ch], zaxis_title=channel_labels[z_ch]),
                    title="3D instrument-log trajectory coloured by time")
                st.plotly_chart(scatter3d, use_container_width=True)

                st.markdown("##### Radioactivity association and peak-window context")
                radio = channel_values[str(signal_col)] if str(signal_col) in channel_values else y
                assoc_rows = []
                for ch in auxiliary_ids:
                    vals = channel_values[ch]
                    valid = np.isfinite(vals) & np.isfinite(radio)
                    if valid.sum() >= 4 and np.nanstd(vals[valid]) > 0 and np.nanstd(radio[valid]) > 0:
                        dvals = np.diff(vals)
                        dradio = np.diff(radio)
                        dvalid = np.isfinite(dvals) & np.isfinite(dradio)
                        assoc_rows.append({
                            "Channel": channel_labels[ch], "n": int(valid.sum()),
                            "Pearson r (raw)": float(np.corrcoef(vals[valid], radio[valid])[0,1]),
                            "Spearman rho (raw)": float(pd.Series(vals[valid]).corr(pd.Series(radio[valid]), method="spearman")),
                            "Pearson r (first differences)": float(np.corrcoef(dvals[dvalid], dradio[dvalid])[0,1]) if dvalid.sum() >= 3 and np.std(dvals[dvalid])>0 and np.std(dradio[dvalid])>0 else np.nan,
                        })
                if assoc_rows:
                    st.dataframe(pd.DataFrame(assoc_rows).style.format({c:"{:.3f}" for c in ["Pearson r (raw)","Spearman rho (raw)","Pearson r (first differences)"]}, na_rep="—"), use_container_width=True, hide_index=True)
                else:
                    st.info("Not enough variation to calculate channel associations.")

                if not result.empty:
                    st.markdown("##### Co-recorded channel values during each peak window")
                    st.caption("The summary uses each peak's current integration boundaries against the same report timestamps. It is a time-coincidence summary only; it does not prove that the auxiliary sensor is on the HPLC column or that the window is an injection-to-detector retention-time window.")
                    window_rows = []
                    for _, peak_row in result.iterrows():
                        lo = float(peak_row["Start (min)"]) - float(log_zero_offset)
                        hi = float(peak_row["End (min)"]) - float(log_zero_offset)
                        m = (process_time >= lo) & (process_time <= hi)
                        item = {"Peak": str(peak_row["Peak ID"]), "RT (min)": float(peak_row["RT (min)"],),
                                "Window start": lo + float(log_zero_offset), "Window end": hi + float(log_zero_offset), "n": int(m.sum())}
                        for ch in auxiliary_ids:
                            vv = channel_values[ch][m]
                            vv = vv[np.isfinite(vv)]
                            item[f"{ch} median"] = float(np.median(vv)) if len(vv) else np.nan
                            item[f"{ch} range"] = f"{np.min(vv):.4g}–{np.max(vv):.4g}" if len(vv) else "—"
                        window_rows.append(item)
                    st.dataframe(pd.DataFrame(window_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No auxiliary channels are available in this report.")
            st.warning("Channel IDs and signal shapes are not sufficient to confirm sensor identity, location or units. Do not call 314299 column backpressure or 314323 column temperature until verified against the instrument configuration. The current report also does not identify an HPLC injection marker.")

    # ------------------------------------------------------------------
    # 3. Peak-shape simulator
    # ------------------------------------------------------------------
    with explorer_tabs[2]:
        st.markdown("#### 🧬 Interactive chromatographic peak-shape sandbox")
        st.caption("This is a mathematical chromatographic-shape demonstration. It uses measured peak RT/FWHM/height as initial values, then lets you explore changes in peak width, asymmetry and neighbouring-peak overlap. It does not simulate chemical reaction formation or establish the identity of impurities.")
        if result.empty:
            st.info("Detect at least one peak in the Radio-HPLC analysis tab to use the peak-shape sandbox.")
        else:
            peak_options = [f"{r['Peak ID']} — {r['Peak label']} ({float(r['RT (min)']):.3f} min)" for _, r in result.iterrows()]
            default_peak_idx = 0
            if product_id:
                found = result.index[result["Peak ID"].astype(str) == str(product_id)].tolist()
                if found:
                    default_peak_idx = result.index.get_loc(found[0])
            chosen_sim_peak = st.selectbox("Measured peak used as simulation starting point", peak_options,
                                           index=min(default_peak_idx, len(peak_options)-1), key="shape_sim_peak")
            sim_peak_id = chosen_sim_peak.split(" — ")[0]
            sim_peak = result[result["Peak ID"].astype(str) == sim_peak_id].iloc[0]
            sim_rt_default = float(sim_peak["RT (min)"])
            sim_fwhm_default = max(float(sim_peak["FWHM (min)"],), 0.01)
            sim_height_default = max(float(sim_peak["Height"]), 0.01)
            ss1, ss2, ss3 = st.columns(3)
            with ss1:
                sim_fwhm = st.number_input("Primary peak FWHM (min)", min_value=0.005, max_value=20.0, value=float(min(sim_fwhm_default,20.0)), step=0.01, key="shape_primary_fwhm")
            with ss2:
                sim_tail = st.slider("Trailing/leading width ratio", min_value=0.3, max_value=4.0, value=1.0, step=0.05, key="shape_tail_ratio", help="1.0 is symmetric; values greater than 1 broaden the trailing side; values below 1 broaden the leading side.")
            with ss3:
                sim_height = st.number_input("Primary peak height (signal units)", min_value=0.01, value=float(sim_height_default), step=max(sim_height_default*0.05,0.01), key="shape_primary_height")
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                add_impurity = st.checkbox("Add a neighbouring radioactive peak", value=True, key="shape_add_secondary")
            with sc2:
                secondary_sep = st.slider("Peak separation (multiples of primary FWHM)", min_value=0.25, max_value=6.0, value=2.0, step=0.05, disabled=not add_impurity, key="shape_sep")
            with sc3:
                secondary_height_ratio = st.slider("Secondary / primary height", min_value=0.05, max_value=1.5, value=0.35, step=0.05, disabled=not add_impurity, key="shape_secondary_height")
            secondary_width_ratio = st.slider("Secondary / primary FWHM", min_value=0.4, max_value=2.5, value=1.0, step=0.05, disabled=not add_impurity, key="shape_secondary_width")
            sim_xmin = max(float(t[0]), sim_rt_default - max(5.0*sim_fwhm, 0.5))
            sim_xmax = min(float(t[-1]), sim_rt_default + max(5.0*sim_fwhm, 0.5) + (secondary_sep*sim_fwhm if add_impurity else 0))
            if sim_xmax <= sim_xmin:
                sim_xmin, sim_xmax = max(float(t[0]),sim_rt_default-1), min(float(t[-1]),sim_rt_default+1)
            sim_x = np.linspace(sim_xmin, sim_xmax, 1200)
            sim_primary = split_gaussian_peak(sim_x, sim_rt_default, sim_fwhm, sim_height, sim_tail)
            sim_secondary = np.zeros_like(sim_x)
            sec_rt = sim_rt_default + secondary_sep*sim_fwhm
            if add_impurity:
                sim_secondary = split_gaussian_peak(sim_x, sec_rt, sim_fwhm*secondary_width_ratio,
                                                    sim_height*secondary_height_ratio, 1.0)
            sim_total = sim_primary + sim_secondary
            # Experimental corrected signal is displayed alongside the mathematical profile.
            exp_mask = (t >= sim_xmin) & (t <= sim_xmax)
            sim_fig = go.Figure()
            sim_fig.add_trace(go.Scatter(x=t[exp_mask], y=corrected[exp_mask], mode="lines", name="Measured corrected chromatogram", line=dict(width=1.5)))
            sim_fig.add_trace(go.Scatter(x=sim_x, y=sim_primary, mode="lines", name="Simulated primary peak", line=dict(dash="dash")))
            if add_impurity:
                sim_fig.add_trace(go.Scatter(x=sim_x, y=sim_secondary, mode="lines", name="Simulated secondary peak", line=dict(dash="dot")))
            sim_fig.add_trace(go.Scatter(x=sim_x, y=sim_total, mode="lines", name="Simulated combined profile", line=dict(width=3)))
            sim_fig.update_layout(height=500, xaxis_title="Time / retention-time axis (min)", yaxis_title="Corrected detector signal",
                                  title="Measured signal versus user-controlled peak-shape scenario", hovermode="x unified")
            st.plotly_chart(sim_fig, use_container_width=True)
            sim_area_primary = float(trapezoid(sim_primary, sim_x))
            sim_area_secondary = float(trapezoid(sim_secondary, sim_x)) if add_impurity else 0.0
            sim_metrics = st.columns(3)
            sim_metrics[0].metric("Primary simulated area", f"{sim_area_primary:.4g}")
            sim_metrics[1].metric("Secondary simulated area", f"{sim_area_secondary:.4g}" if add_impurity else "—")
            sim_metrics[2].metric("Pairwise primary area fraction", f"{100*sim_area_primary/(sim_area_primary+sim_area_secondary):.2f}%" if sim_area_primary+sim_area_secondary>0 else "—")
            if add_impurity:
                st.caption(f"Illustrative centres: primary {sim_rt_default:.3f} min; secondary {sec_rt:.3f} min. The area fraction is a mathematical two-peak scenario, not measured RCP.")
            st.info("The simulation changes peak geometry only. It does not predict the chemical production of radioactive impurities, the effect of pressure/temperature on your actual column, or a validated RCP outcome. Fit the shape model to replicate chromatograms before quantitative use.")

    # ------------------------------------------------------------------
    # 4. Column theory and multi-run comparison
    # ------------------------------------------------------------------
    with explorer_tabs[3]:
        st.markdown("#### ⚙️ Column-efficiency theory: Van Deemter exploration")
        st.caption("The Van Deemter model relates plate height to mobile-phase linear velocity. Coefficients A, B and C are column/mobile-phase dependent. The default numbers are illustrative and must be fitted or replaced with method-specific values.")
        va, vb, vc, vl = st.columns(4)
        with va:
            A_mm = st.number_input("A (mm)", min_value=0.0, value=0.010, step=0.001, format="%.4f", key="vd_A")
        with vb:
            B_mm2_s = st.number_input("B (mm²/s)", min_value=0.0001, value=0.0200, step=0.001, format="%.4f", key="vd_B")
        with vc:
            C_s = st.number_input("C (s)", min_value=0.0001, value=0.0200, step=0.001, format="%.4f", key="vd_C")
        with vl:
            column_length_mm = st.number_input("Column length (mm)", min_value=10.0, max_value=1000.0, value=150.0, step=10.0, key="vd_length")
        u_opt = math.sqrt(B_mm2_s/C_s) if B_mm2_s > 0 and C_s > 0 else np.nan
        u_range = np.linspace(0.05, 5.0, 300)
        H_range = van_deemter_height(u_range, A_mm, B_mm2_s, C_s)
        u_choice = st.slider("Explore linear velocity u (mm/s)", min_value=0.05, max_value=5.0,
                             value=float(np.clip(u_opt if np.isfinite(u_opt) else 1.0,0.05,5.0)), step=0.05, key="vd_u")
        H_choice = float(van_deemter_height(np.array([u_choice]), A_mm, B_mm2_s, C_s)[0])
        N_choice = column_length_mm/H_choice if H_choice > 0 else np.nan
        vd_fig = go.Figure()
        vd_fig.add_trace(go.Scatter(x=u_range, y=H_range, mode="lines", name="Van Deemter H(u)"))
        vd_fig.add_trace(go.Scatter(x=[u_choice], y=[H_choice], mode="markers", marker=dict(size=12, symbol="diamond"), name="Selected velocity"))
        vd_fig.update_layout(height=390, xaxis_title="Linear velocity u (mm/s)", yaxis_title="Plate height H (mm)", title="Illustrative Van Deemter curve")
        st.plotly_chart(vd_fig, use_container_width=True)
        vv1, vv2, vv3 = st.columns(3)
        vv1.metric("Selected plate height", f"{H_choice:.4g} mm")
        vv2.metric("Estimated plate number", f"{N_choice:.0f}" if np.isfinite(N_choice) else "—")
        vv3.metric("Theoretical optimum velocity", f"{u_opt:.3g} mm/s" if np.isfinite(u_opt) else "—")
        st.caption("This model does not calculate actual backpressure. Pressure depends on viscosity, flow, column geometry/permeability and system resistance. Do not convert the provisional 314299 signal into flow or pressure without confirming its sensor identity and units.")

        st.divider()
        st.markdown("#### 🌡️ Temperature-dependent retention: Van't Hoff sandbox")
        st.caption("This optional model explores how an analyte's retention factor could change with column temperature. It uses the selected measured peak as the reference point, a user-entered column dead time and an assumed signed retention enthalpy. Use method-specific fitted parameters for quantitative conclusions.")
        if len(result) >= 1:
            rt_options = [f"{r['Peak ID']} — {r['Peak label']} ({float(r['RT (min)']):.3f} min)" for _, r in result.iterrows()]
            vh_col1, vh_col2, vh_col3 = st.columns(3)
            with vh_col1:
                vh_peak1 = st.selectbox("Peak 1", rt_options, index=0, key="vh_peak1")
            with vh_col2:
                vh_dead = st.number_input("Column dead time t₀ (min)", min_value=0.01, max_value=30.0, value=1.0, step=0.1, key="vh_dead")
            with vh_col3:
                vh_ref_temp = st.number_input("Reference column temperature (°C)", min_value=0.0, max_value=150.0, value=25.0, step=1.0, key="vh_ref_temp")
            vh_row1 = result[result["Peak ID"].astype(str) == vh_peak1.split(" — ")[0]].iloc[0]
            rt1_ref = float(vh_row1["RT (min)"])
            vh_dh1 = st.number_input("Peak 1 apparent retention enthalpy ΔH (kJ/mol; assumed)", min_value=-100.0, max_value=100.0, value=-20.0, step=1.0, key="vh_dh1")
            vh_temp = st.slider("Scenario column temperature (°C)", min_value=5.0, max_value=100.0, value=40.0, step=1.0, key="vh_temp")
            try:
                rt1_scenario = vanthoff_retention_time(rt1_ref, vh_dead, vh_ref_temp, vh_temp, vh_dh1)
                st.metric("Peak 1 scenario retention time", f"{rt1_scenario:.3f} min", delta=f"{rt1_scenario-rt1_ref:+.3f} min versus reference")
            except ValueError as exc:
                st.warning(str(exc) + " Increase the entered dead-time/adjust reference values; no shift is calculated.")
            st.caption("A different analyte-specific ΔH can change relative selectivity. A single-analyte shift alone does not predict resolution or product purity.")
            if len(result) >= 2:
                vh_peak2 = st.selectbox("Optional comparison peak", ["None"]+ [r for r in rt_options if r != vh_peak1], index=0, key="vh_peak2")
                if vh_peak2 != "None":
                    vh_row2 = result[result["Peak ID"].astype(str) == vh_peak2.split(" — ")[0]].iloc[0]
                    rt2_ref = float(vh_row2["RT (min)"])
                    vh_dh2 = st.number_input("Peak 2 apparent retention enthalpy ΔH (kJ/mol; assumed)", min_value=-100.0, max_value=100.0, value=-18.0, step=1.0, key="vh_dh2")
                    try:
                        rt2_scenario = vanthoff_retention_time(rt2_ref, vh_dead, vh_ref_temp, vh_temp, vh_dh2)
                        fwhm1 = max(float(vh_row1["FWHM (min)"]), 0.001)
                        fwhm2 = max(float(vh_row2["FWHM (min)"]), 0.001)
                        rs_scenario = 2.0*(rt2_scenario-rt1_scenario)/(1.699*(fwhm1+fwhm2))
                        st.metric("Approximate scenario resolution Rs", f"{rs_scenario:.2f}", help="Assumes peak FWHM values remain unchanged and converts them to Gaussian-equivalent baseline widths. This is a theoretical sensitivity indicator.")
                    except ValueError as exc:
                        st.warning(str(exc))
        else:
            st.info("At least one detected peak is required for the retention-temperature sandbox.")

        st.divider()
        st.markdown("#### 🧪 Multi-run chromatogram comparison")
        st.caption("Upload repeat chromatograms to compare peak patterns and summary metrics across runs. Identity is not automatically carried between peaks by their order; use reference standards and method metadata to match the same compound across runs.")
        multi_files = st.file_uploader("Add additional run files (RTF, CSV or Excel)", type=["rtf","csv","txt","xlsx","xlsm","xls"], accept_multiple_files=True, key="multi_run_upload_v13")
        if multi_files:
            multi_rows = []
            overlay_runs = []
            for run_file in multi_files:
                try:
                    suffix = Path(run_file.name).suffix.lower()
                    if suffix == ".rtf":
                        run_source, _ = read_allinone_rtf(run_file)
                        preferred = str(signal_col) if str(signal_col) in run_source.columns else ("314296" if "314296" in run_source.columns else None)
                        num_ch = [str(c) for c in run_source.columns if c not in {"Date","Elapsed time (min)","Elapsed time (s)"} and pd.api.types.is_numeric_dtype(run_source[c])]
                        if preferred is None:
                            if not num_ch:
                                raise ValueError("No numeric detector channels found.")
                            preferred = num_ch[0]
                        run_analysis = prepare_allinone_analysis_input(run_source, preferred)
                    else:
                        run_source, _ = read_chromatogram(run_file)
                        run_time_col = "Time (min)" if "Time (min)" in run_source.columns else str(run_source.columns[0])
                        signal_candidates = [c for c in run_source.columns if c != run_time_col]
                        run_signal_col = "Radioactivity (MBq/mL)" if "Radioactivity (MBq/mL)" in signal_candidates else signal_candidates[0]
                        run_analysis = prepare_tabular_analysis_input(run_source, run_time_col, run_signal_col, "min")
                    run_t = run_analysis["Time (min)"].to_numpy(dtype=float)
                    run_y = run_analysis["Radioactivity (MBq/mL)"].to_numpy(dtype=float)
                    run_peaks = chromatographic_run_peaks(run_t, run_y)
                    overlay_runs.append((run_file.name, run_t, run_y))
                    if run_peaks.empty:
                        multi_rows.append({"Run":run_file.name,"Peak ID":"No peaks detected","RT (min)":np.nan,"FWHM (min)":np.nan,"Area":np.nan,"Asymmetry b/a (10%)":np.nan})
                    else:
                        for _, rp in run_peaks.iterrows():
                            multi_rows.append({"Run":run_file.name,"Peak ID":rp["Peak ID"],"RT (min)":rp["RT (min)"],
                                "FWHM (min)":rp["FWHM (min)"],"Height":rp["Height"],"Area":rp["Area"],
                                "Asymmetry b/a (10%)":rp.get("Asymmetry (b/a, 10%)",np.nan),
                                "Plate number N (Gaussian approx.)":rp.get("Plate number N (Gaussian/FWHM)",np.nan)})
                except Exception as exc:
                    st.error(f"Could not analyse {run_file.name}: {exc}")
            if multi_rows:
                multi_df = pd.DataFrame(multi_rows)
                st.dataframe(multi_df.style.format({"RT (min)":"{:.4f}","FWHM (min)":"{:.4f}","Height":"{:.4g}","Area":"{:.4g}","Asymmetry b/a (10%)":"{:.3f}","Plate number N (Gaussian approx.)":"{:.0f}"},na_rep="—"), use_container_width=True, hide_index=True)
                st.download_button("Export multi-run peak comparison (CSV)", data=multi_df.to_csv(index=False).encode("utf-8"),
                    file_name="radioHPLC_multi_run_comparison.csv", mime="text/csv")
                if overlay_runs:
                    compare_fig = go.Figure()
                    for run_name, run_t, run_y in overlay_runs:
                        # Normalise to each run's positive maximum for shape overlay only; absolute signal is retained in the table.
                        positive_max = float(np.nanmax(run_y)) if np.isfinite(run_y).any() else 0.0
                        norm_y = run_y/positive_max if positive_max > 0 else run_y
                        compare_fig.add_trace(go.Scatter(x=run_t, y=norm_y, mode="lines", name=run_name))
                    compare_fig.update_layout(height=470, xaxis_title="Elapsed time from first point (min)",
                        yaxis_title="Normalised detector signal (shape comparison only)", title="Multi-run normalised chromatogram overlay")
                    st.plotly_chart(compare_fig, use_container_width=True)
                    st.caption("Normalisation is used only for visual shape comparison. The peak table retains the absolute raw detector units. Confirm injection/time-zero alignment before comparing retention times between runs.")

        with st.expander("Scientific assumptions, limitations and references", expanded=False):
            st.markdown("""
            **What this module simulates.** The peak-shape sandbox simulates mathematical peak geometry (Gaussian-like peaks with an adjustable trailing/leading width ratio and a neighbouring peak). The Van Deemter chart explores the established relation H=A+B/u+C·u. The Van't Hoff sandbox explores an analyte-specific retention-factor shift with temperature. None of these models predicts radiolabelling reaction yield or proves a product identity.

            **What the imported data provide.** The current AllinOne report provides timestamped channel values. Channel 314296 matches the radioactivity trace in the user's manually prepared chromatogram. Channels 314299 and 314323 are labelled pressure-like and temperature-like only provisionally; channel 314320 remains unidentified. Sensor location, units and whether these channels belong to the HPLC column/fluid path are not documented in the RTF export. The time-zero offset to injection is also not supplied.

            **Peak metrics.** Resolution is estimated by converting FWHM to Gaussian-equivalent baseline width (w_b≈1.699×FWHM). Plate number uses N=5.54(t_R/FWHM)^2. These approximations should not be presented as compendial system-suitability results for asymmetric/overlapping peaks. Asymmetry and tailing values are descriptive 10%-height estimates.

            **Van Deemter model.** H=A+B/u+C·u relates plate height to linear velocity. A, B and C depend on column, particle size, mobile phase, temperature and analyte. The starting coefficients in this application are illustrative; replace them with measured/fitted values before quantitative method optimisation. The model does not infer pressure from the AllinOne channel.

            **Van't Hoff retention sandbox.** The model uses ln(k') versus 1/T with a user-entered apparent retention enthalpy. It requires a measured dead time and analyte-specific fitted enthalpy. Default enthalpies are illustrative and do not constitute validated predictions for this tracer/column/mobile-phase system.

            **Instrument-log associations.** The plots use synchronised rows from the same RTF export. Correlation, first-difference association and peak-window summaries are exploratory. They are not causal evidence; common time trends and uncertain sensor positions can confound them.

            **Multi-run comparisons.** Peak order is not used to infer chemical identity. Establish identity via reference standards and detector-delay correction. Confirm equivalent column, mobile phase, flow, injection, sample preparation and time-zero alignment before comparing chromatographic metrics.

            **References**
            - Gillings N, et al. EANM guideline on the validation of analytical methods for radiopharmaceuticals. EJNMMI Radiopharmacy and Chemistry. 2020;5:7. https://pmc.ncbi.nlm.nih.gov/articles/PMC7016057/
            - Coenen HH, et al. Consensus nomenclature rules for radiopharmaceutical chemistry. https://pmc.ncbi.nlm.nih.gov/articles/PMC6465410/
            - Lundanes E, Greibrokk T. Temperature effects in liquid chromatography. Adv Chromatogr. 2006.
            - Martin M, Guiochon G. Effects of high pressure in liquid chromatography. J Chromatogr A. 2005.
            - Van Deemter JJ, Zuiderweg FJ, Klinkenberg A. Longitudinal diffusion and resistance to mass transfer as causes of nonideality in chromatography. Chem Eng Sci. 1956.

            Research-use tool only. Verify sensor identity and units, method-specific peak assignments, column suitability, HPLC recovery and local QC validation before relying on results for batch release or method claims.
            """)

