import time
import typing as t
import numpy as np
import math
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Ensure Streamlit page config is set as the first command
st.set_page_config(
    page_title="P300 Online EEG Speller - Laboratory Acquisition System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Refined Laboratory CSS
st.markdown("""
<style>
    /* Global Reset & Research Laboratory Theme */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:ital,wght@0,400;0,600;0,800;1,400&family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0c0e12 !important;
        color: #cbd5e1 !important;
        font-family: 'Inter', -apple-system, sans-serif !important;
        overflow-x: hidden;
    }
    
    .block-container {
        padding-top: 0.35rem !important;
        padding-bottom: 2rem !important;
        padding-left: 0.5rem !important;
        padding-right: 0.5rem !important;
        max-width: 100% !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #11141c !important;
        border-right: 1px solid #1e2433 !important;
    }
    [data-testid="stSidebar"] * {
        color: #94a3b8 !important;
    }

    /* 1. Laboratory Custom Header */
    .lab-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: #121620;
        border: 1px solid #222938;
        padding: 4px 10px;
        border-radius: 3px;
        margin-bottom: 4px;
    }
    .lab-header .title {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 800;
        font-size: 14px;
        letter-spacing: 0.8px;
        color: #38bdf8;
    }
    .lab-header .subtitle {
        font-size: 10px;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
    .lab-status-badge {
        font-size: 9px;
        font-family: 'JetBrains Mono', monospace;
        padding: 2px 6px;
        border-radius: 2px;
        background: #0284c71a;
        color: #38bdf8;
        border: 1px solid #0284c74d;
    }

    /* 9. Metric Strip (Instrument Readouts) */
    .metric-strip {
        display: flex;
        gap: 6px;
        margin-bottom: 4px;
        flex-wrap: wrap;
    }
    .metric-readout {
        flex: 1;
        min-width: 100px;
        background-color: #0b0d12;
        border: 1px solid #1e2433;
        border-left: 2px solid #38bdf8;
        padding: 4px 8px;
        border-radius: 2px;
    }
    .metric-readout-label {
        font-size: 8px;
        font-family: 'JetBrains Mono', monospace;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-readout-val {
        font-size: 13px;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        color: #f1f5f9;
    }

    /* 2. Terminal Display */
    .terminal-container {
        background-color: #05070a;
        border: 1px solid #1e2433;
        border-left: 3px solid #38bdf8;
        padding: 6px 10px;
        border-radius: 3px;
        font-family: 'JetBrains Mono', monospace;
        margin-bottom: 4px;
    }
    .terminal-label {
        font-size: 8.5px;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 2px;
    }
    .terminal-text {
        font-size: 18px;
        font-weight: 600;
        color: #f8fafc;
        letter-spacing: 0.5px;
    }
    .terminal-cursor {
        display: inline-block;
        width: 7px;
        height: 16px;
        background-color: #38bdf8;
        margin-left: 3px;
        vertical-align: middle;
        animation: blink 1s infinite;
    }
    @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }

    /* 3. & 4. Speller Grid */
    .speller-grid {
        display: grid;
        grid-template-columns: repeat(6, 1fr);
        gap: 3px;
        background: #080a0e;
        padding: 4px;
        border: 1px solid #1e2433;
        border-radius: 3px;
    }
    .grid-cell {
        aspect-ratio: 1;
        display: flex;
        align-items: center;
        justify-content: center;
        background-color: #11141e;
        color: #64748b;
        font-family: 'JetBrains Mono', monospace;
        font-size: 16px;
        font-weight: 700;
        border-radius: 2px;
        border: 1px solid #1a202c;
        transition: background-color 0.08s linear,
        box-shadow 0.08s linear;
    }
    .grid-cell.flashed {
        background-color: #fef08a !important;
        color: #0f172a !important;
        border-color: #fde047 !important;
        box-shadow: 0 0 6px rgba(254, 240, 138, 0.6);
    }
    .grid-cell.target {
        border: 1.5px solid #ef4444 !important;
        color: #f8fafc;
    }
    .grid-cell.target.flashed {
        background-color: #fef08a !important;
        border-color: #ef4444 !important;
    }

    /* 6. EEG Visualization CSS */
    .eeg-container {
        background-color: #000000;
        border: 1px solid #1e2433;
        border-radius: 3px;
        padding: 4px;
        overflow:hidden;
    }
    .eeg-panel{
    background:#000;
    position:relative;
    min-height:420px; 
    }
    .eeg-title {
        font-size: 9px;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        color: #22c55e;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        padding-bottom: 2px;
        border-bottom: 1px solid #14532d;
    }
    .eeg-channel-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        color: #22c55e;
        font-weight: 600;
    }
    .eeg-event-marker {
        color: #06b6d4;
        font-family: 'JetBrains Mono', monospace;
        font-size: 9px;
        font-weight: bold;
    }

    /* 8. Diagnostic Badges */
    .badge-container {
        display: flex;
        gap: 4px;
        flex-wrap: wrap;
        margin-bottom: 4px;
    }
    .diag-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 9.5px;
        padding: 2px 6px;
        background-color: #111520;
        border: 1px solid #1e2638;
        border-radius: 2px;
        color: #94a3b8;
    }
    .diag-badge .badge-label {
        color: #64748b;
        margin-right: 4px;
    }
    .diag-badge .badge-value {
        color: #38bdf8;
        font-weight: 600;
    }

    /* Diagnostics & Panels */
    .lab-panel {
        background-color: #0b0e14;
        border: 1px solid #1e2433;
        border-radius: 3px;
        padding: 6px 8px;
        margin-bottom: 4px;
    }
    .panel-title {
        font-size: 9px;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 4px;
        border-bottom: 1px solid #1a202c;
        padding-bottom: 2px;
    }

    /* Horizontal Score Bars */
    .bar-container {
        display: flex;
        align-items: center;
        margin-bottom: 2px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 9.5px;
    }
    .bar-label {
        width: 28px;
        color: #94a3b8;
    }
    .bar-bg {
        flex-grow: 1;
        background: #141824;
        height: 8px;
        border-radius: 1px;
        overflow: hidden;
        margin: 0 5px;
    }
    .bar-fill {
        height: 100%;
        background-color: #0284c7;
        transition: width 0.1s linear;
    }
    .bar-value {
        width: 32px;
        text-align: right;
        color: #cbd5e1;
    }

    /* 7. Selection History CSS */
    .history-table {
        width: 100%;
        border-collapse: collapse;
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
    }
    .history-header {
        color: #64748b;
        text-transform: uppercase;
        border-bottom: 1px solid #1e2433;
        padding: 2px 4px;
        text-align: left;
        font-size: 8.5px;
    }
    .history-row {
        border-bottom: 1px solid #111520;
    }
    .history-row td {
        padding: 2px 4px;
    }
    .history-row.correct {
        background-color: rgba(34, 197, 94, 0.08);
        color: #4ade80;
    }
    .history-row.incorrect {
        background-color: rgba(239, 68, 68, 0.08);
        color: #f87171;
    }

    /* 5. Status Bar */
    .status-bar {
        position: sticky;
        bottom: 0;
        left: 0;
        right: 0;
        height: 20px;
        background-color: #080a0e;
        border-top: 1px solid #1e2433;
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 9px;
        color: #64748b;
        z-index: 100;
        margin-top: 4px;
    }
    .status-item {
        display: flex;
        align-items: center;
        gap: 4px;
    }
    .status-val {
        color: #38bdf8;
    }
</style>
""", unsafe_allow_html=True)


# Lazy imports for backend modules to ensure compatibility
try:
    from live_stream import OnlineBCIEngine
    from speller_matrix import SpellerMatrix
    from classifier import P300Classifier,build_calibration_data
    from speller_matrix import _softmax
except ImportError as e:
    st.error(f"Failed to import backend module: {e}")
    st.stop()

def initialize_engine(
    target_phrase,
    model_type,
    adaptive,
    max_reps,
    snr_db,
    artifact_level
):
    print("initialize_engine called")
    # 1. Train classifier
    epochs, labels = build_calibration_data(
        snr_db=snr_db,
        n_repetitions=15
    )

    clf = P300Classifier(
        use_xdawn=(model_type.lower() == "xdawn")
    )

    clf.fit(epochs, labels)

    # 2. Create speller matrix
    matrix = SpellerMatrix()

    # 3. Create online engine
    st.session_state.engine = OnlineBCIEngine(
        matrix=matrix,
        classifier_model=clf,
        target_phrase=target_phrase,
        snr_db=snr_db,
        max_repetitions=max_reps,
        adaptive_stopping=adaptive,
    )

    # 4. Reset UI state
    st.session_state.eeg_buffer = np.zeros((8, 500))
    st.session_state.event_markers = []
    st.session_state.is_running = False


# Session State Initialization
if "engine" not in st.session_state:
    st.session_state.engine = None
if "is_running" not in st.session_state:
    st.session_state.is_running = False
if "eeg_buffer" not in st.session_state:
    st.session_state.eeg_buffer = np.zeros((8, 500))
if "event_markers" not in st.session_state:
    st.session_state.event_markers = []
if "decoded_history" not in st.session_state:
    st.session_state.decoded_history = []

if "current_confidence" not in st.session_state:
    st.session_state.current_confidence = 0.0

if "current_flash" not in st.session_state:
    st.session_state.current_flash = 0

if "current_prediction" not in st.session_state:
    st.session_state.current_prediction = ""




def render_eeg_plot(eeg_data: np.ndarray, markers: t.List[t.Tuple[int, str]]):
    """Renders 8-channel EEG Plot matching professional software specs (Green labels, Cyan markers)."""
    channels = ['Oz', 'Pz', 'P3', 'P4', 'Cz', 'Fz', 'C3', 'C4']
    n_channels, n_samples = eeg_data.shape

    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=100)
    fig.patch.set_facecolor('#000000')
    ax.set_facecolor('#000000')

    offsets = np.arange(n_channels - 1, -1, -1) * 70.0
    times = np.arange(n_samples)/256.0

    for i in range(n_channels):
        trace = eeg_data[i, :] + offsets[i]
        ax.plot(times, trace, color='#d1d5db', linewidth=0.8, alpha=0.85)

    for marker_idx, label in markers:
        if 0 <= marker_idx < n_samples:
            ax.axvline(x=times[marker_idx], color='#06b6d4', linestyle='--', linewidth=0.7, alpha=0.75)
            ax.text(
                times[marker_idx] + 0.01, offsets[0] + 30, label,
                color='#06b6d4', fontsize=6, fontfamily='monospace', fontweight='bold'
            )

    ax.set_yticks(offsets)
    ax.set_yticklabels(channels, fontsize=7.5, fontfamily='monospace', color='#22c55e', fontweight='bold')
    ax.set_xlim(times[0], times[-1])
    ax.set_ylim(-20, offsets[0] + 70)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.tick_params(axis='x', colors='#64748b', labelsize=7)
    ax.grid(True, color='#1e293b', linestyle='--', linewidth=0.4, alpha=0.5)

    for spine in ax.spines.values():
        spine.set_color('#1e2433')
    x0 = times[-1] - 0.65
    y0 = -10
    # 50 µV vertical scale
    ax.plot([x0, x0], [y0, y0 + 50], color="white", linewidth=1.2)
    ax.text(
    x0 + 0.01,
    y0 + 25,
    "50 µV",
    color="white",
    fontsize=6)
    # 500 ms horizontal scale
    ax.plot([x0, x0 + 0.5], [y0, y0], color="white", linewidth=1.2)
    ax.text(
    x0 + 0.18,
    y0 - 8,
    "500 ms",
    color="white",
    fontsize=6)

    plt.tight_layout(pad=0.2)
    return fig


def render_bar_chart(labels: t.List[str], scores: np.ndarray):
    """Generates HTML string for horizontal bar scores."""
    if len(scores) == 0:
        max_score = 1.0
        scores = np.zeros(len(labels))
    else:
        max_score = max(np.max(np.abs(scores)), 1.0)

    html = ""
    for label, score in zip(labels, scores):
        pct = max(0.0, min(100.0, (score / max_score) * 100))
        html += f"""
        <div class="bar-container">
            <span class="bar-label">{label}</span>
            <div class="bar-bg">
                <div class="bar-fill" style="width: {pct:.1f}%;"></div>
            </div>
            <span class="bar-value">{score:.1f}</span>
        </div>
        """
    return html


# ============================================================================
# SIDEBAR CONTROLS
# ============================================================================
with st.sidebar:
    st.markdown("<div style='font-family: monospace; font-weight: 800; font-size: 13px; color: #f8fafc; margin-bottom: 8px;'>ACQUISITION CONFIG</div>", unsafe_allow_html=True)

    target_phrase = st.text_input("Target Phrase", value="BCI").upper()
    model_type = st.selectbox("Classifier Pipeline", ["xdawn", "raw_lda"], index=0)
    adaptive_stopping = st.checkbox("Adaptive Stopping (SPRT)", value=True)
    max_repetitions = st.slider("Max Repetitions", min_value=1, max_value=15, value=15)

    st.markdown("---")
    st.markdown("<div style='font-family: monospace; font-weight: 800; font-size: 11px; color: #94a3b8; margin-bottom: 6px;'>SIGNAL & NOISE ENGINE</div>", unsafe_allow_html=True)
    snr_db = st.slider("Signal-to-Noise Ratio (dB)", -6.0, 12.0, 6.0, 0.5)
    artifact_level = st.slider("Ocular/Muscle Artifacts", 0.0, 2.0, 0.3, 0.1)

    st.markdown("---")
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("RUN EXP", use_container_width=True, type="primary"):
             print("RUN BUTTON CLICKED")
             initialize_engine(
                target_phrase, model_type, adaptive_stopping,
                max_repetitions, snr_db, artifact_level)
             st.session_state.is_running = True
             st.toast("BCI Engine Initialized")
    with col_btn2:
        if st.button("STOP", use_container_width=True):
            st.session_state.is_running = False

# ============================================================================
# MAIN APPLICATION INTERFACE
# ============================================================================

# Header
st.markdown("""
<div class="lab-header">
    <div>
        <span class="title">P300 EEG ONLINE SPELLER</span>
        <span style="color: #222938; margin: 0 6px;">|</span>
        <span class="subtitle">Research Acquisition & Processing Platform</span>
    </div>
    <div class="lab-status-badge">DSP ENGINE: ACTIVE (8-CH 256Hz)</div>
</div>
""", unsafe_allow_html=True)

# 9. Instrument Metric Strip
metric_strip_placeholder = st.empty()
metric_strip_placeholder.markdown(f"""
<div class="metric-strip">
    <div class="metric-readout">
        <div class="metric-readout-label">Target Phrase</div>
        <div class="metric-readout-val">{target_phrase}</div>
    </div>
    <div class="metric-readout">
        <div class="metric-readout-label">Decoded Phrase</div>
        <div class="metric-readout-val">-</div>
    </div>
    <div class="metric-readout">
        <div class="metric-readout-label">Accuracy</div>
        <div class="metric-readout-val">N/A</div>
    </div>
    <div class="metric-readout">
        <div class="metric-readout-label">Repetition</div>
        <div class="metric-readout-val">0/{max_repetitions}</div>
    </div>
    <div class="metric-readout">
        <div class="metric-readout-label">ITR</div>
        <div class="metric-readout-val">0.0 bits/min</div>
    </div>
    <div class="metric-readout">
        <div class="metric-readout-label">Confidence</div>
        <div class="metric-readout-val">0.0%</div>
    </div>
</div>
""", unsafe_allow_html=True)

# 2. Terminal Display
terminal_placeholder = st.empty()
terminal_placeholder.markdown(f"""
<div class="terminal-container">
    <div class="terminal-label">DECODED COMMUNICATION STREAM</div>
    <div class="terminal-text">WAITING FOR P300 INPUT<span class="terminal-cursor"></span></div>
</div>
""", unsafe_allow_html=True)

# 8. Diagnostic Badges Strip
badges_placeholder = st.empty()
badges_placeholder.markdown(f"""
<div class="badge-container">
    <div class="diag-badge"><span class="badge-label">PIPELINE:</span><span class="badge-value">{model_type.upper()}</span></div>
    <div class="diag-badge"><span class="badge-label">FLASH:</span><span class="badge-value">IDLE</span></div>
    <div class="diag-badge"><span class="badge-label">ROW:</span><span class="badge-value">-</span></div>
    <div class="diag-badge"><span class="badge-label">COL:</span><span class="badge-value">-</span></div>
    <div class="diag-badge"><span class="badge-label">ADAPTIVE:</span><span class="badge-value">{"ON" if adaptive_stopping else "OFF"}</span></div>
    <div class="diag-badge"><span class="badge-label">CONF:</span><span class="badge-value">0.0%</span></div>
    <div class="diag-badge"><span class="badge-label">SNR:</span><span class="badge-value">{snr_db:.1f} dB</span></div>
</div>
""", unsafe_allow_html=True)

# Main Grid/EEG Split Layout
col_left, col_right = st.columns([0.42, 0.58])

with col_left:
    st.markdown("<div class='panel-title'>P300 VISUAL STIMULUS MATRIX</div>", unsafe_allow_html=True)
    matrix_placeholder = st.empty()

with col_right:
    st.markdown("<div class='eeg-container'>", unsafe_allow_html=True)
    st.markdown("<div class='eeg-title'>REAL-TIME 8-CHANNEL EEG MONITOR (uV)</div>", unsafe_allow_html=True)
    eeg_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

# Lower Diagnostics Row
col_diag1, col_diag2, col_diag3 = st.columns([0.30, 0.30, 0.40])

with col_diag1:
    st.markdown("<div class='lab-panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>ROW LIKELIHOOD SCORES</div>", unsafe_allow_html=True)
    row_scores_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

with col_diag2:
    st.markdown("<div class='lab-panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>COLUMN LIKELIHOOD SCORES</div>", unsafe_allow_html=True)
    col_scores_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

with col_diag3:
    st.markdown("<div class='lab-panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>SELECTION HISTORY LOG</div>", unsafe_allow_html=True)
    history_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

# 5. Status Bar Placeholder
status_bar_placeholder = st.empty()


def render_matrix_html(speller: SpellerMatrix, active_flash: t.Optional[t.Dict] = None, target_char: str = ""):
    """Renders P300 Speller matrix with updated flash styling."""
    grid_chars = speller.grid
    html = "<div class='speller-grid'>"

    flashed_type = active_flash.get("type") if active_flash else None
    flashed_index = active_flash.get("index") if active_flash else None

    rows = speller.n_rows
    cols = speller.n_cols


    for r in range(rows):
        for c in range(cols):
            char = grid_chars[r][c]
            is_flashed = False

            if flashed_type == "row" and flashed_index == r:
                is_flashed = True
            elif flashed_type == "col" and flashed_index == c:
                is_flashed = True

            is_target = (char == target_char)

            classes = ["grid-cell"]
            if is_flashed:
                classes.append("flashed")
            if is_target:
                classes.append("target")

            html += f"<div class='{' '.join(classes)}'>{char}</div>"

    html += "</div>"
    return html


# ============================================================================
# REAL-TIME EXECUTION LOOP
# ============================================================================

if st.session_state.is_running and st.session_state.engine:
    engine: OnlineBCIEngine = st.session_state.engine
    generator = engine.run_session()

    decoded_sequence = ""
    history_records = []

    # ⏱️ Record start time for phrase decoding
    phrase_start_time = time.time()

    try:
        for packet in generator:
            if not st.session_state.is_running:
                break
            # 1. Update 8-Channel Live Signal Buffer
            live_signal = packet.get("live_signal")
            
            if live_signal is not None:
                n_new = live_signal.shape[1]
                st.session_state.eeg_buffer = np.roll(st.session_state.eeg_buffer, -n_new, axis=1)
                st.session_state.eeg_buffer[:, -n_new:] = live_signal

                st.session_state.event_markers = [
                    (idx - n_new, lbl) for idx, lbl in st.session_state.event_markers
                    if (idx - n_new) > 0
                ]
            
            # 2. Add event marker if flash event occurred
            active_flash = packet.get("active_flash")
            if active_flash:
                lbl = f"{'R' if active_flash['type'] == 'row' else 'C'}{active_flash['index']}"
                st.session_state.event_markers.append((480, lbl))

            # 3. Handle Classification / Character Decoded Events
            if packet.get("event") == "character_decoded":
                decoded_char = packet.get("decoded_character", "")
                decoded_sequence += decoded_char

                target_char = packet.get("target_character", "-")
                reps = packet.get("repetitions_used", 0)
                is_correct = (decoded_char == target_char)

                history_records.append({
                    "target": target_char,
                    "pred": decoded_char,
                    "correct": is_correct,
                    "reps": reps
                })

            # 4. Render Metric Strip & Terminal
            current_rep = packet.get("current_repetition", 0)
            correct_count = sum(1 for r in history_records if r["correct"])
            total_count = len(history_records)
            acc = (correct_count / total_count * 100.0) if total_count > 0 else 100.0
            current_conf = packet.get("confidence", 0.0)

            metric_strip_placeholder.markdown(f"""
            <div class="metric-strip">
                <div class="metric-readout">
                    <div class="metric-readout-label">Target Phrase</div>
                    <div class="metric-readout-val">{target_phrase}</div>
                </div>
                <div class="metric-readout">
                    <div class="metric-readout-label">Decoded Phrase</div>
                    <div class="metric-readout-val">{decoded_sequence if decoded_sequence else "-"}</div>
                </div>
                <div class="metric-readout">
                    <div class="metric-readout-label">Accuracy</div>
                    <div class="metric-readout-val">{acc:.1f}%</div>
                </div>
                <div class="metric-readout">
                    <div class="metric-readout-label">Repetition</div>
                    <div class="metric-readout-val">{current_rep}/{max_repetitions}</div>
                </div>
                <div class="metric-readout">
                    <div class="metric-readout-label">ITR</div>
                    <div class="metric-readout-val" style="color: #64748b;">CALCULATING...</div>
                </div>
                <div class="metric-readout">
                    <div class="metric-readout-label">Confidence</div>
                    <div class="metric-readout-val">{current_conf * 100:.1f}%</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            terminal_placeholder.markdown(f"""
            <div class="terminal-container">
                <div class="terminal-label">DECODED COMMUNICATION STREAM</div>
                <div class="terminal-text">{decoded_sequence}<span class="terminal-cursor"></span></div>
            </div>
            """, unsafe_allow_html=True)

            # 5. Render Diagnostic Badges
            flash_type_str = active_flash['type'].upper() if active_flash else "IDLE"
            flash_idx_str = str(active_flash['index']) if active_flash else "-"
            row_str = flash_idx_str if active_flash and active_flash['type'] == 'row' else "-"
            col_str = flash_idx_str if active_flash and active_flash['type'] == 'col' else "-"
            current_conf = packet.get("confidence", 0.0)

            badges_placeholder.markdown(f"""
            <div class="badge-container">
                <div class="diag-badge"><span class="badge-label">MODEL:</span><span class="badge-value">{model_type.upper()}</span></div>
                <div class="diag-badge"><span class="badge-label">FLASH:</span><span class="badge-value">{flash_type_str}</span></div>
                <div class="diag-badge"><span class="badge-label">ROW:</span><span class="badge-value">{row_str}</span></div>
                <div class="diag-badge"><span class="badge-label">COL:</span><span class="badge-value">{col_str}</span></div>
                <div class="diag-badge"><span class="badge-label">ADAPTIVE:</span><span class="badge-value">{"ON" if adaptive_stopping else "OFF"}</span></div>
                <div class="diag-badge"><span class="badge-label">CONF:</span><span class="badge-value">{current_conf:.2f}</span></div>
                <div class="diag-badge"><span class="badge-label">SNR:</span><span class="badge-value">{snr_db:.1f} dB</span></div>
            </div>
            """, unsafe_allow_html=True)

            # 6. Render Speller Matrix & EEG Plot
            target_char = packet.get("target_character", "")
            matrix_html = render_matrix_html(engine.matrix, active_flash, target_char)
            matrix_placeholder.markdown(matrix_html, unsafe_allow_html=True)

            fig_eeg = render_eeg_plot(st.session_state.eeg_buffer, st.session_state.event_markers)
            eeg_placeholder.pyplot(fig_eeg, clear_figure=True)
            plt.close(fig_eeg)

            # 7. Render Score Diagnostics & 7. Selection History
            row_scores = packet.get("row_scores", np.zeros(6))
            col_scores = packet.get("col_scores", np.zeros(6))

            row_scores_placeholder.markdown(render_bar_chart([f"R{i}" for i in range(6)], row_scores), unsafe_allow_html=True)
            col_scores_placeholder.markdown(render_bar_chart([f"C{i}" for i in range(6)], col_scores), unsafe_allow_html=True)

            if history_records:
                # Pandas DataFrame
                df_history = pd.DataFrame(history_records[-5:])

                df_history["RESULT"] = df_history["correct"].apply(lambda x: "✓" if x else "✗")
                df_history = df_history.rename(columns={
                    "target": "TARGET",
                    "pred": "PRED",
                    "reps": "REPS"
                })
                
                df_display = df_history[["TARGET", "PRED", "RESULT", "REPS"]]

                history_placeholder.dataframe(
                    df_display, 
                    use_container_width=True, 
                    hide_index=True
                )
            else:
                history_placeholder.markdown(
                    "<div style='font-size: 10px; color: #475569; font-family: monospace;'>Awaiting selection history...</div>", 
                    unsafe_allow_html=True
                )

            #8 Status Bar
            status_bar_placeholder.markdown(f"""
            <div class="status-bar">
                <div class="status-item">STATUS: <span class="status-val">ACQUIRING</span></div>
                <div class="status-item">REPETITION: <span class="status-val">{current_rep}/{max_repetitions}</span></div>
                F<div class="status-item">PIPELINE: <span class="status-val">{model_type.upper()}</span></div>
                <div class="status-item">SNR: <span class="status-val">{snr_db:.1f} dB</span></div>
                <div class="status-item">ADAPTIVE: <span class="status-val">{"ON" if adaptive_stopping else "OFF"}</span></div>
            </div>
            """, unsafe_allow_html=True)
        # =========================================================
        # 🏁 FINAL ITR CALCULATION
        # =========================================================
        total_time_sec = time.time() - phrase_start_time
        total_chars = len(history_records)
        
        if total_chars > 0 and total_time_sec > 0:
            correct_count = sum(1 for r in history_records if r["correct"])
            p = correct_count / total_chars  # Accuracy (0.0 to 1.0)
            N = 36  # 6x6 Matrix Size
            
            # Wolpaw's ITR Formula
            if p == 1.0:
                bits_per_selection = math.log2(N)
            elif p <= (1.0 / N):
                bits_per_selection = 0.0
            else:
                bits_per_selection = math.log2(N) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / (N - 1))

            # Total Bits / Total Time in Minutes
            final_itr = (bits_per_selection * total_chars) / (total_time_sec / 60.0)
            final_itr_str = f"{final_itr:.1f} BPM"
        else:
            final_itr_str = "0.0 BPM"
            
        # Final Screen Refresh with Completed ITR
        metric_strip_placeholder.markdown(f"""
        <div class="metric-strip">
        <div class="metric-readout">
            <div class="metric-readout-label">Target Phrase</div>
            <div class="metric-readout-val">{target_phrase}</div>
        </div>
        <div class="metric-readout">
            <div class="metric-readout-label">Decoded Phrase</div>
            <div class="metric-readout-val">{decoded_sequence if decoded_sequence else "-"}</div>
        </div>
        <div class="metric-readout">
            <div class="metric-readout-label">Accuracy</div>
            <div class="metric-readout-val">{acc:.1f}%</div>
        </div>
        <div class="metric-readout">
            <div class="metric-readout-label">Repetition</div>
            <div class="metric-readout-val">{current_rep}/{max_repetitions}</div>
        </div>
        <div class="metric-readout">
            <div class="metric-readout-label">ITR</div>
            <!-- 🎯 Yahan Final Calculated Value Dikhayegi -->
            <div class="metric-readout-val" style="color: #22c55e;">{final_itr_str}</div>
        </div>
        <div class="metric-readout">
            <div class="metric-readout-label">Confidence</div>
            <div class="metric-readout-val">{current_conf * 100:.1f}%</div>
        </div>
        </div>
        """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Acquisition stream error: {e}")
    finally:
        st.session_state.is_running = False

else:
    # Idle Display
    terminal_placeholder.markdown(f"""
    <div class="terminal-container">
        <div class="terminal-label">DECODED COMMUNICATION STREAM</div>
        <div class="terminal-text">WAITING FOR P300 INPUT<span class="terminal-cursor"></span></div>
    </div>
    """, unsafe_allow_html=True)

    # Idle Matrix
    matrix_placeholder.markdown(
        render_matrix_html(SpellerMatrix(), None, ""),
        unsafe_allow_html=True
    )
    
    #Idle EEG
    fig_idle = render_eeg_plot(np.zeros((8, 500)), [])
    eeg_placeholder.pyplot(fig_idle, clear_figure=True)
    plt.close(fig_idle)
    
    row_scores_placeholder.markdown(render_bar_chart([f"R{i}" for i in range(6)], np.zeros(6)), unsafe_allow_html=True)
    col_scores_placeholder.markdown(render_bar_chart([f"C{i}" for i in range(6)], np.zeros(6)), unsafe_allow_html=True)
    history_placeholder.markdown("<div style='font-size: 10px; color: #475569;'>System standby. Click RUN EXP to initiate.</div>", unsafe_allow_html=True)

    status_bar_placeholder.markdown("""
    <div class="status-bar">
        <div class="status-item">STATUS: <span class="status-val">STANDBY</span></div>
        <div class="status-item">SYSTEM: READY</div>
    </div>
    """, unsafe_allow_html=True)