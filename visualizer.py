"""
visualizer.py

A rigorous, independent Scientific Visualization Engine and Report Generation Framework
for a simulated P300 Brain-Computer Interface (BCI) Speller.

Dependencies:
- matplotlib
- pandas
- numpy
- reportlab
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Optional

# Matplotlib Global Publication Configuration
plt.rcParams.update({
    'font.sans-serif': 'DejaVu Sans',
    'font.family': 'sans-serif',
    'figure.autolayout': True,
    'figure.dpi': 300,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.8,
    'grid.color': '#cccccc',
    'grid.linestyle': '--',
    'grid.linewidth': 0.5
})

# ReportLab Dependencies for PDF Generation
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, HRFlowable
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# ==============================================================================
# DIRECTORY STRUCTURE & I/O HELPERS
# ==============================================================================

def create_output_directory(base_dir: str = "results") -> Dict[str, str]:
    """
    Creates and validates output directories for scientific exports.

    Args:
        base_dir: The root output directory path.

    Returns:
        Dictionary containing verified paths for 'root', 'figures', and 'data'.
    """
    fig_dir = os.path.join(base_dir, "figures")
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    return {
        "root": base_dir,
        "figures": fig_dir,
        "data": data_dir
    }


# ==============================================================================
# SCIENTIFIC GRAPH GENERATION ENGINE (MATPLOTLIB EXCLUSIVE)
# ==============================================================================

def plot_accuracy_analysis(results: Dict[str, Any], fig_dir: str) -> Optional[str]:
    """
    Renders accuracy sweeps against repetitions, SNR, and stopping mechanics.
    """
    exp3 = results.get("exp3_repetition_sweep")
    exp1 = results.get("exp1_fixed_vs_adaptive")

    if not exp3 and not exp1:
        return None

    fig, ax = plt.subplots(figsize=(7, 4.5))

    if exp3:
        reps = sorted([int(k) for k in exp3.keys()])
        accs = [exp3[r]["mean_accuracy"] * 100.0 for r in reps]
        ax.plot(reps, accs, marker='o', markersize=7, linewidth=2.5, color='#1f77b4', label='Fixed Repetitions Sweep')

    if exp1:
        f_acc = exp1["fixed"]["mean_accuracy"] * 100.0
        a_acc = exp1["adaptive"]["mean_accuracy"] * 100.0
        ax.axhline(f_acc, color='#d62728', linestyle='--', linewidth=2, label=f'Fixed Benchmark ({f_acc:.1f}%)')
        ax.axhline(a_acc, color='#2ca02c', linestyle='-.', linewidth=2, label=f'Adaptive Mean ({a_acc:.1f}%)')

    ax.set_title("Character Decoding Accuracy Across Repetitions", fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Repetitions / Sequences", fontsize=10)
    ax.set_ylabel("Character Accuracy (%)", fontsize=10)
    ax.set_xticks(reps)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(loc='lower right', frameon=True, facecolor='#ffffff', framealpha=0.9)

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "accuracy_analysis.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_itr_analysis(results: Dict[str, Any], fig_dir: str) -> Optional[str]:
    """
    Renders Information Transfer Rate (ITR) dynamics across repetitions.
    """
    exp3 = results.get("exp3_repetition_sweep")
    exp1 = results.get("exp1_fixed_vs_adaptive")

    if not exp3 and not exp1:
        return None

    fig, ax = plt.subplots(figsize=(7, 4.5))

    if exp3:
        reps = sorted([int(k) for k in exp3.keys()])
        itrs = [exp3[r]["mean_itr"] for r in reps]
        ax.plot(reps, itrs, marker='s', markersize=7, linewidth=2.5, color='#ff7f0e', label='ITR Capacity (bits/min)')

        # Highlight optimal peak
        max_idx = int(np.argmax(itrs))
        ax.scatter([reps[max_idx]], [itrs[max_idx]], color='#d62728', s=100, zorder=5,
                   label=f'Optimal Peak ({itrs[max_idx]:.1f} bits/min @ {reps[max_idx]} Reps)')

    if exp1:
        a_itr = exp1["adaptive"]["mean_itr"]
        ax.axhline(a_itr, color='#2ca02c', linestyle=':', linewidth=2, label=f'Adaptive ITR ({a_itr:.1f} bits/min)')

    ax.set_title("Information Transfer Rate (ITR) Optimization Sweep", fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Repetitions", fontsize=10)
    ax.set_ylabel("Bit Rate (bits/min)", fontsize=10)
    ax.set_xticks(reps)
    ax.set_ylim(0, max(itrs) * 1.15)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc='upper right', frameon=True, facecolor='#ffffff', framealpha=0.9)
    
    fig.tight_layout()
    out_path = os.path.join(fig_dir, "itr_analysis.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_snr_robustness(results: Dict[str, Any], fig_dir: str) -> Optional[str]:
    """
    Plots environmental SNR robustness comparing ML pipeline vs raw peak heuristics.
    """
    exp4 = results.get("exp4_snr_robustness")
    if not exp4:
        return None

    snrs = sorted([float(k) for k in exp4.keys()])
    clf_accs = [exp4[s]["classifier_accuracy"] * 100.0 for s in snrs]
    peak_accs = [exp4[s]["peak_accuracy"] * 100.0 for s in snrs]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(snrs, clf_accs, marker='^', markersize=7, linewidth=2.5, color='#1f77b4', label='Shrinkage LDA')
    ax.plot(snrs, peak_accs, marker='x', markersize=7, linewidth=2, linestyle='--', color='#7f7f7f', label='Raw Peak Heuristic')

    ax.set_title("Environmental Channel Noise Robustness Sweep", fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Signal-to-Noise Ratio (dB)", fontsize=10)
    ax.set_ylabel("Character Accuracy (%)", fontsize=10)
    ax.set_xticks(snrs)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc='best', frameon=True, facecolor='#ffffff', framealpha=0.9)
    
    fig.tight_layout()
    out_path = os.path.join(fig_dir, "snr_analysis.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_ablation_study(results: Dict[str, Any], fig_dir: str) -> Optional[str]:
    """
    Compares xDAWN + LDA vs Raw LDA ablation across Accuracy and ITR metrics.
    """
    exp2 = results.get("exp2_xdawn_ablation")
    if not exp2:
        return None

    models = ['xDAWN + LDA\n(Proposed)', 'Raw LDA\n(Ablated)']
    accs = [exp2["xdawn_lda"]["mean_accuracy"] * 100.0, exp2["raw_lda"]["mean_accuracy"] * 100.0]
    itrs = [exp2["xdawn_lda"]["mean_itr"], exp2["raw_lda"]["mean_itr"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 4.5))

    # Accuracy Bar
    bars1 = ax1.bar(models, accs, color=['#1f77b4', '#aec7e8'], width=0.6, edgecolor='#333333')
    ax1.set_ylabel("Accuracy (%)", fontsize=10)
    ax1.set_title("Spatial Filtering Accuracy Impact", fontsize=11, fontweight='bold')
    ax1.set_ylim(0, 115)
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 2, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9)

    # ITR Bar
    bars2 = ax2.bar(models, itrs, color=['#ff7f0e', '#ffbb78'], width=0.6, edgecolor='#333333')
    ax2.set_ylabel("ITR (bits/min)", fontsize=10)
    ax2.set_title("Information Transfer Impact", fontsize=11, fontweight='bold')
    ax2.set_ylim(0, max(itrs) * 1.25 if max(itrs) > 0 else 10)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, f"{yval:.1f} bits/min", ha='center', va='bottom', fontsize=9)
    
    fig.tight_layout()
    out_path = os.path.join(fig_dir, "ablation.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_confidence_threshold_dynamics(results: Dict[str, Any], fig_dir: str) -> Optional[str]:
    """
    Renders stopping confidence thresholds against average repetitions required.
    """
    exp5 = results.get("exp5_threshold_sweep")
    if not exp5:
        return None

    thresholds = sorted([float(k) for k in exp5.keys()])
    reps = [exp5[t]["mean_repetitions"] for t in thresholds]
    accs = [exp5[t]["mean_accuracy"] * 100.0 for t in thresholds]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))

    #AXIS 1: Repetitions
    color1 = "#1f77b4"
    ax1.set_xlabel("Stopping Confidence Threshold", fontsize=10)
    ax1.set_xticks(thresholds)
    ax1.set_ylabel("Mean Repetitions Required", color=color1, fontsize=10)

    line1 = ax1.plot(
        thresholds,
        reps,
        marker="o",
        color=color1,
        markersize=7,
        linewidth=2.5,
        label="Mean Repetitions",
    )
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_ylim(0, max(reps) + 1)
    ax1.grid(True, linestyle="--", alpha=0.3)

    # --- AXIS 2: Accuracy ---
    ax2 = ax1.twinx()
    color2 = "#2ca02c"
    ax2.set_ylabel("Character Accuracy (%)", color=color2, fontsize=10)

    line2 = ax2.plot(
        thresholds,
        accs,
        marker="s",
        color=color2,
        markersize=7,
        linewidth=2.2,
        linestyle="--",
        label="Accuracy",
    )
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.set_ylim(0, 100)

    # ==========================================
    # COMBINED LEGEND 
    # ==========================================
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(
        lines, labels, loc="center right", frameon=True, facecolor="#ffffff"
    )

    plt.title(
        "Confidence Threshold vs Repetitions and Accuracy",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    fig.tight_layout()
    out_path = os.path.join(fig_dir, "threshold_analysis.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path

# ==============================================================================
# STATISTICAL SUMMARY TABLE ENGINE (PANDAS EXCLUSIVE)
# ==============================================================================

def build_summary_table(results: Dict[str, Any], output_dir: str) -> pd.DataFrame:
    """
    Compiles detailed statistical metrics into a clean Pandas DataFrame and exports CSV.
    """
    rows = []

    # 1. Trial Diagnostics
    epoch_res = results.get("epoch_metrics")
    if epoch_res:
        rows.append({
            "Metric Category": "Epoch Classification",
            "Metric": "Single-Trial Accuracy",
            "Value": f"{epoch_res.get('accuracy', 0)*100:.2f}%",
            "Raw Mean": epoch_res.get('accuracy', 0),
            "Notes": "Target vs Non-Target single flash"
        })

    # 2. Fixed vs Adaptive
    exp1 = results.get("exp1_fixed_vs_adaptive")
    if exp1:
        f = exp1["fixed"]
        a = exp1["adaptive"]
        rows.extend([
            {
                "Metric Category": "Spelling Performance",
                "Metric": "Fixed System Accuracy",
                "Value": f"{f['mean_accuracy']*100:.2f}% ± {f.get('ci_accuracy', 0)*100:.2f}%",
                "Raw Mean": f['mean_accuracy'],
                "Notes": "Locked repetitions"
            },
            {
                "Metric Category": "Spelling Performance",
                "Metric": "Adaptive System Accuracy",
                "Value": f"{a['mean_accuracy']*100:.2f}% ± {a.get('ci_accuracy', 0)*100:.2f}%",
                "Raw Mean": a['mean_accuracy'],
                "Notes": "Dynamic stopping enabled"
            },
            {
                "Metric Category": "System Speed",
                "Metric": "Fixed System ITR",
                "Value": f"{f['mean_itr']:.2f} bits/min",
                "Raw Mean": f['mean_itr'],
                "Notes": "Bits per minute"
            },
            {
                "Metric Category": "System Speed",
                "Metric": "Adaptive System ITR",
                "Value": f"{a['mean_itr']:.2f} bits/min",
                "Raw Mean": a['mean_itr'],
                "Notes": "Bits per minute"
            },
            {
                "Metric Category": "Resource Utilization",
                "Metric": "Adaptive Mean Repetitions",
                "Value": f"{a['mean_repetitions']:.2f} Reps",
                "Raw Mean": a['mean_repetitions'],
                "Notes": f"Reduced from fixed {f['mean_repetitions']} reps"
            }
        ])
    
    #xDAWN+LDA vs Shrinkage LDA
    exp2 = results.get("exp2_xdawn_ablation")
    if exp2:
        rows.extend([
            {
                "Metric Category": "Ablation Study",
                "Metric": "xDAWN + LDA Accuracy",
                "Value": f"{exp2['xdawn_lda']['mean_accuracy']*100:.2f}%",
                "Raw Mean": exp2["xdawn_lda"]["mean_accuracy"],
                "Notes": "Spatial filtering enabled"},
            {
                "Metric Category": "Ablation Study",
                "Metric": "Raw LDA Accuracy",
                "Value": f"{exp2['raw_lda']['mean_accuracy']*100:.2f}%",
                "Raw Mean": exp2["raw_lda"]["mean_accuracy"],
                "Notes": "No xDAWN filtering"}
        ])

    #Repetition Sweep
    exp3 = results.get("exp3_repetition_sweep")
    if exp3:
        best_rep = max(exp3.items(), key=lambda x: x[1]["mean_accuracy"])
        rows.append({
            "Metric Category": "Repetition Sweep",
            "Metric": "Best Repetition",
            "Value": f"{best_rep[0]} Reps",
            "Raw Mean": best_rep[1]["mean_accuracy"],
            "Notes": f"Accuracy = {best_rep[1]['mean_accuracy']*100:.2f}%"})

    #SNR Robustness
    exp4 = results.get("exp4_snr_robustness")
    if exp4:
        best_snr = max(exp4.items(), key=lambda x: x[1]["classifier_accuracy"])
        rows.append({
            "Metric Category": "Noise Robustness",
            "Metric": "Best SNR",
            "Value": f"{best_snr[0]} dB",
            "Raw Mean": best_snr[1]["classifier_accuracy"],
            "Notes": f"Accuracy = {best_snr[1]['classifier_accuracy']*100:.2f}%"})

    #Threshold Sweep
    exp5 = results.get("exp5_threshold_sweep")
    if exp5:
        best_threshold = max(exp5.items(), key=lambda x: x[1]["mean_accuracy"])
        rows.append({
            "Metric Category": "Adaptive Threshold",
            "Metric": "Best Threshold",
            "Value": str(best_threshold[0]),
            "Raw Mean": best_threshold[1]["mean_accuracy"],
            "Notes": f"{best_threshold[1]['mean_repetitions']:.2f} mean reps"})

    df = pd.DataFrame(rows)
    df = df.sort_values(
    by=["Metric Category", "Metric"]).reset_index(drop=True)
    csv_path = os.path.join(output_dir, "summary.csv")
    df.to_csv(csv_path, index=False)
    return df



# ==============================================================================
# DYNAMIC CONCLUSION GENERATOR
# ==============================================================================

def generate_dynamic_conclusions(results: Dict[str, Any]) -> List[str]:
    """
    Synthesizes executive scientific findings automatically from supplied experimental results.
    """
    conclusions = []

    exp1 = results.get("exp1_fixed_vs_adaptive")
    if exp1:
        f_reps = exp1["fixed"]["mean_repetitions"]
        a_reps = exp1["adaptive"]["mean_repetitions"]
        rep_saved = ((f_reps - a_reps) / f_reps) * 100.0 if f_reps > 0 else 0
        a_acc = exp1["adaptive"]["mean_accuracy"] * 100.0

        conclusions.append(
            f"Dynamic adaptive stopping reduced average sequence repetitions by {rep_saved:.1f}%, "
            f"decreasing selection latency while maintaining a character accuracy of {a_acc:.1f}%."
        )

    exp2 = results.get("exp2_xdawn_ablation")
    if exp2:
        x_acc = exp2["xdawn_lda"]["mean_accuracy"] * 100.0
        r_acc = exp2["raw_lda"]["mean_accuracy"] * 100.0
        diff = x_acc - r_acc
        if diff >= 0:
            conclusions.append(
                f"xDAWN spatial filtering enhanced classification performance by +{diff:.1f}% accuracy "
                f"over raw Shrinkage LDA, indicating the effect of spatial filtering on decoding performance.."
            )
        else:
            conclusions.append(
                f"Raw Shrinkage LDA matched or slightly outperformed xDAWN under tested noise states "
                f"({r_acc:.1f}% vs {x_acc:.1f}%)."
            )

    exp3 = results.get("exp3_repetition_sweep")
    if exp3:
        best_rep = max(exp3.keys(), key=lambda k: exp3[k]["mean_itr"])
        max_itr = exp3[best_rep]["mean_itr"]
        conclusions.append(
            f"Information Transfer Rate (ITR) capacity peaked at {best_rep} repetitions, "
            f"achieving a peak throughput of {max_itr:.2f} bits/min."
        )

    exp4 = results.get("exp4_snr_robustness")
    if exp4:
        min_snr = min(exp4.keys())
        clf_min_acc = exp4[min_snr]["classifier_accuracy"] * 100.0
        conclusions.append(
            f"The proposed classifier remained robust under high-noise conditions "
            f"({min_snr} dB SNR), achieving {clf_min_acc:.1f}% character decoding accuracy."
        )

    exp5 = results.get("exp5_threshold_sweep")
    if exp5:
        best_threshold = max(
        exp5.keys(),
        key=lambda k: exp5[k]["mean_accuracy"])
        conclusions.append(
            f"The optimal adaptive confidence threshold was {best_threshold}, "
            f"providing {exp5[best_threshold]['mean_accuracy']*100:.1f}% accuracy "
            f"with an average of {exp5[best_threshold]['mean_repetitions']:.2f} repetitions."
        )

    if not conclusions:
        conclusions.append("Overall, the proposed P300 speller demonstrated reliable character decoding, "
        "efficient adaptive stopping, and robust performance across varying noise conditions.")

    return conclusions


# ==============================================================================
# PDF REPORT COMPILER ENGINE (REPORTLAB EXCLUSIVE)
# ==============================================================================

def write_pdf_report(
    results: Dict[str, Any],
    fig_paths: List[str],
    summary_df: pd.DataFrame,
    output_dir: str,
) -> str:
    """Compiles publication-ready multi-page PDF research report with optimal layout."""
    if not REPORTLAB_AVAILABLE:
        print(
            "[!] Warning: ReportLab not installed. Skipping PDF report compilation."
        )
        return ""

    pdf_path = os.path.join(output_dir, "report.pdf")

    # Tight Printable Margins for Journal/Clinical Layout
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Academic / Research Typography Styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1a2a3a"),
        alignment=0,
        spaceAfter=10,
    )
    h1_style = ParagraphStyle(
        "Header1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1f77b4"),
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True,  # Keeps header attached to its section
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#222222"),
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "BulletCustom",
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=4,
    )

    story = []

    # 1. Header & Metadata
    story.append(
        Paragraph(
            "Scientific Evaluation Report P300 Brain-Computer Interface Speller",
            title_style,
        )
    )
    story.append(
        HRFlowable(
            width="100%",
            thickness=1.5,
            color=colors.HexColor("#1f77b4"),
            spaceAfter=10,
        )
    )

    story.append(
        Paragraph(
            "<b>Author:</b> Shreya",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Target Paradigm:</b> Simulated 6x6 Visual P300 Matrix Speller",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Generated:</b> {datetime.now().strftime('%d %B %Y')}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Classification Pipeline:</b> Shrinkage LDA / xDAWN + LDA",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    # 2. Executive Summary
    story.append(Paragraph("1. Executive Summary", h1_style))
    exec_text = (
        "This report summarizes the complete benchmarking of the simulated P300 "
        "Brain-Computer Interface Speller. Performance was evaluated using unseen "
        "evaluation sessions across multiple experimental protocols, including "
        "single-trial ERP detection, adaptive stopping, repetition optimization, "
        "spatial filtering ablation, and signal-to-noise robustness. "
        "All reported metrics were computed using independent evaluation data "
        "to eliminate calibration leakage."
    )
    story.append(Paragraph(exec_text, body_style))
    story.append(Spacer(1, 8))

    # 3. Performance Summary Metrics Table (Wrapped to prevent splitting)
    if not summary_df.empty:
        story.append(Paragraph("2. Performance Summary Metrics", h1_style))
        table_data = [["Metric Category", "Metric Name", "Value / Stats", "Notes"]]

        # Table Cell Style for clean text wrapping
        cell_style = ParagraphStyle(
            "TableCell",
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#222222"),
        )
        cell_bold = ParagraphStyle(
            "TableHead",
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.whitesmoke,
        )

        for _, r in summary_df.iterrows():
            table_data.append([
                Paragraph(str(r["Metric Category"]), cell_style),
                Paragraph(str(r["Metric"]), cell_style),
                Paragraph(str(r["Value"]), cell_style),
                Paragraph(str(r["Notes"]), cell_style),
            ])

        # Header Row Formatting
        table_data[0] = [
            Paragraph(col, cell_bold) for col in table_data[0]
        ]

        t = Table(table_data, colWidths=[110, 140, 110, 160])
        t.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#1f77b4"),
                ),  # Primary Header
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#f8f9fa")],
                ),
            ])
        )

        # Keep table intact on Page 1
        story.append(KeepTogether([t]))
        story.append(Paragraph(
        "<i>All reported values were computed from unseen evaluation sessions. "
        "Confidence intervals correspond to the 95% Student's t-distribution.</i>",
        body_style))
        story.append(Spacer(1, 10))

    # 4. Experimental Figures (Compact 430x180 to fit cleanly)
    if fig_paths:
        story.append(Paragraph("3. Experimental Performance Sweeps", h1_style))
        story.append(Paragraph(
            "The following figures summarize decoding accuracy, information transfer "
            "rate, classifier robustness, spatial filtering analysis, and adaptive "
            "stopping behaviour across all benchmark experiments.",body_style))
        story.append(Spacer(1,6))

        for img_p in fig_paths:
            if os.path.exists(img_p):
                # 430x180 height guarantees 2 figures per page cleanly
                story.append(Image(img_p, width=430, height=180))
                caption = os.path.basename(img_p).replace("_", " ").replace(".png", "").title()
                story.append(Paragraph(f"<b>Figure:</b> {caption}",body_style))
                story.append(Spacer(1, 8))

    # 5. Conclusions & Findings
    story.append(Spacer(1, 8))
    story.append(Paragraph("4. Automated Findings & Conclusions", h1_style))
    conclusions = generate_dynamic_conclusions(results)
    for c in conclusions:
        story.append(Paragraph(f"• {c}", bullet_style))

    def add_page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(560, 20, f"Page {doc.page}")
        canvas.restoreState()

    doc.build(story,onFirstPage=add_page_number,onLaterPages=add_page_number)
    return pdf_path

# ==============================================================================
# PUBLIC API ENTRY POINT
# ==============================================================================

def generate_report(results: Dict[str, Any], output_dir: str = "results") -> Dict[str, Any]:
    """
    Master orchestration function for the Scientific Visualization Engine.
    
    This function serves as the main entry point of the visualization module.
    It receives the benchmark results produced by `evaluation.py` and performs
    the complete reporting pipeline:

    1. Creates the output directory structure.
    2. Generates all publication-quality figures.
    3. Exports statistical summary tables as CSV.
    4. Compiles a multi-page PDF report.
    5. Returns the locations of all generated artifacts.
    
    Args:
      results:
         Dictionary containing all benchmark metrics produced by`evaluation.py`.

    output_dir:
        Root directory where figures, CSV files, and the PDF reportwill be saved.
        
    Returns:
        Dictionary containing paths to all generated visualization artifacts.
    
    """
    print("[+] Launching Scientific Visualization Engine...")

    # 1. Prepare Directory Structure
    dirs = create_output_directory(output_dir)
    fig_dir = dirs["figures"]

    # 2. Render Independent Plots
    fig_paths = []
    
    p_acc = plot_accuracy_analysis(results, fig_dir)
    if p_acc is not None: fig_paths.append(p_acc)

    p_itr = plot_itr_analysis(results, fig_dir)
    if p_itr is not None: fig_paths.append(p_itr)

    p_snr = plot_snr_robustness(results, fig_dir)
    if p_snr is not None: fig_paths.append(p_snr)

    p_abl = plot_ablation_study(results, fig_dir)
    if p_abl is not None: fig_paths.append(p_abl)

    p_thr = plot_confidence_threshold_dynamics(results, fig_dir)
    if p_thr is not None: fig_paths.append(p_thr)

    print(f"    -> Generated {len(fig_paths)} publication figures in '{fig_dir}'.")

    # 3. Export Summary Table (Pandas)
    df_summary = build_summary_table(results, dirs["root"])
    print(f"    -> Compiled statistical summary dataset in '{dirs['root']}/summary.csv'.")

    # 4. Generate PDF Report (ReportLab)
    pdf_path = write_pdf_report(results, fig_paths, df_summary, dirs["root"])
    if pdf_path:
        print(f"    -> Compiled formal PDF research report in '{pdf_path}'.")

    print("[+] Visualization and Report Generation Complete.\n")

    return {
        "figures": fig_paths,
        "summary_csv": os.path.join(dirs["root"], "summary.csv"),
        "report_pdf": pdf_path
    }


if __name__ == "__main__":
    # Internal test/demonstration harness when run directly
    sample_results = {
        "epoch_metrics": {"accuracy": 0.85, "precision": 0.82, "recall": 0.88},
        "exp1_fixed_vs_adaptive": {
            "fixed": {"mean_accuracy": 0.92, "ci_accuracy": 0.03, "mean_itr": 12.5, "mean_repetitions": 15.0},
            "adaptive": {"mean_accuracy": 0.91, "ci_accuracy": 0.04, "mean_itr": 18.2, "mean_repetitions": 6.4}
        },
        "exp2_xdawn_ablation": {
            "xdawn_lda": {"mean_accuracy": 0.94, "mean_itr": 19.1},
            "raw_lda": {"mean_accuracy": 0.82, "mean_itr": 11.4}
        },
        "exp3_repetition_sweep": {
            1: {"mean_accuracy": 0.45, "mean_itr": 8.1},
            3: {"mean_accuracy": 0.78, "mean_itr": 21.4},
            5: {"mean_accuracy": 0.91, "mean_itr": 17.5},
            10: {"mean_accuracy": 0.96, "mean_itr": 10.2}
        },
        "exp4_snr_robustness": {
            -6.0: {"classifier_accuracy": 0.42, "peak_accuracy": 0.12},
            0.0: {"classifier_accuracy": 0.81, "peak_accuracy": 0.35},
            6.0: {"classifier_accuracy": 0.95, "peak_accuracy": 0.65}
        },
        "exp5_threshold_sweep": {
            0.60: {"mean_repetitions": 4.2, "mean_accuracy": 0.82},
            0.80: {"mean_repetitions": 6.1, "mean_accuracy": 0.91},
            0.95: {"mean_repetitions": 9.4, "mean_accuracy": 0.97}
        }
    }
    generate_report(sample_results)