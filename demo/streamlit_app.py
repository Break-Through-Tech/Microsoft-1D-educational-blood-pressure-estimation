"""CufflessAI educational demo with inference, data context, and evaluation views."""
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import butter, detrend, find_peaks, sosfiltfilt

ASSETS = Path(__file__).resolve().parent / "assets"
REPORTS = ROOT / "reports" / "final"
PLOTS = REPORTS / "plots"
MODEL_INFO = {
    "training_mean": {
        "name": "Training mean baseline",
        "approach": "Naive baseline",
        "description": "Always predicts the average training-set pressure.",
    },
    "training_median": {
        "name": "Training median baseline",
        "approach": "Naive baseline",
        "description": "Always predicts the median training-set pressure.",
    },
    "resnet_l1": {
        "name": "ResNet waveform model",
        "approach": "Deep waveform model",
        "description": "Learns pulse-shape patterns directly from prepared PPG channels.",
    },
    "cnn_c": {
        "name": "Short CNN",
        "approach": "Compact waveform model",
        "description": "Learns local PPG patterns with a smaller convolutional network.",
    },
    "lightgbm_16": {
        "name": "LightGBM feature model",
        "approach": "Feature-based model",
        "description": "Uses 16 engineered pulse-shape and timing features.",
    },
    "recommended": {
        "name": "Recommended ensemble",
        "approach": "Weighted ensemble",
        "description": "Combines the existing waveform and feature-model predictions.",
    },
}

st.set_page_config(page_title="CufflessAI | Pulse to pressure", page_icon="〰️", layout="wide")
LIVE_MODELS = {"resnet_l1": "ResNet (L1)", "cnn_c": "Short CNN"}
COMPARED_MODELS = {
    "training_median": "Training-median baseline",
    "lightgbm_16": "LightGBM (16 PPG features)",
    "cnn_c": "Short CNN",
    "resnet_l1": "ResNet (L1, standalone)",
    "recommended": "Recommended ensemble",
}
ENSEMBLE_PARTS = {"multitask_resnet": "multi-task ResNet", "cnn_c": "Short CNN", "lightgbm_16": "LightGBM"}


def inject_styles():
    st.markdown(
        """
        <style>
        :root { --ink:#102a43; --muted:#627d98; }
        .stApp { background: #f7fbff; }
        .block-container { width: min(100% - 3rem, 1180px); max-width: 1180px; margin-left: auto; margin-right: auto; padding-top: 2.2rem; padding-bottom: 4rem; }
        [data-testid="stSidebar"] { background: #102a43; }
        [data-testid="stSidebar"] * { color: #f0f4f8 !important; }
        [data-testid="stSidebar"] .stRadio label { white-space: normal; overflow-wrap: anywhere; }
        .eyebrow,.section-kicker { color:#1f6feb; font-size:.76rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }
        .hero-title { color:var(--ink); font-size:clamp(2.35rem, 5vw, 3.2rem); line-height:1.08; letter-spacing:-.05em; font-weight:800; margin:.3rem 0 .9rem; overflow-wrap:anywhere; }
        .hero-copy,.section-copy { color:var(--muted); line-height:1.65; }
        .hero-copy { font-size:1.08rem; max-width:760px; }
        .hero-panel { background:#102a43; border-radius:24px; padding:2rem 2.2rem; color:white; box-shadow:0 20px 45px rgba(16,42,67,.16); }
        .hero-panel h3 { color:white; margin:0 0 .4rem; font-size:1.35rem; }
        .hero-panel p { color:#d9eaf7; line-height:1.6; margin:0; }
        .metric-card { background:white; border:1px solid #d9e2ec; border-radius:16px; padding:1rem 1.1rem; min-height:104px; box-shadow:0 5px 18px rgba(16,42,67,.05); }
        .metric-label { color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; font-weight:700; }
        .metric-value { color:var(--ink); font-size:1.75rem; font-weight:800; margin-top:.35rem; }
        .metric-note { color:var(--muted); font-size:.8rem; margin-top:.2rem; }
        .section-title { color:var(--ink); font-size:clamp(1.55rem, 3vw, 1.9rem); font-weight:800; letter-spacing:-.03em; margin:.15rem 0 .35rem; overflow-wrap:anywhere; }
        .model-card { border:1px solid #d9e2ec; border-radius:16px; padding:1rem 1.1rem; background:#fff; height:100%; }
        .model-card h4 { color:var(--ink); margin:0 0 .4rem; }
        .model-card p { color:var(--muted); line-height:1.5; font-size:.93rem; }
        .disclaimer { border-left:4px solid #f0b429; background:#fff8e1; padding:.8rem 1rem; border-radius:8px; color:#6b4f00; line-height:1.5; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def predictor_resource(model):
    from models.selected_models import load_selected_model
    return load_selected_model(model, seed=2026, artifact_dir=ASSETS)


@st.cache_resource
def prediction_lock():
    return Lock()


def log_failure(model, error):
    import logging
    logging.getLogger(__name__).exception("Live prediction failed for %s: %s", model, error)


@st.cache_data
def examples():
    with np.load(ASSETS / "samples/ppg.npz", allow_pickle=False) as data:
        signals, ids = data["ppg"], data["window_ids"].astype(str)
    references = pd.read_csv(ASSETS / "samples/references.csv").set_index("window_id")
    return signals, ids, references


@st.cache_data
def evaluation_metrics():
    selected_path = REPORTS / "selected_metrics.csv"
    cnn_path = REPORTS / "cnn_metrics.csv"
    if not selected_path.exists():
        return pd.DataFrame()
    metrics = pd.read_csv(selected_path)
    if cnn_path.exists():
        metrics = pd.concat([metrics, pd.read_csv(cnn_path)], ignore_index=True)
    return metrics[metrics["split"].eq("validation")].copy()


def display_name(name):
    return MODEL_INFO.get(name, {}).get("name", name.replace("_", " ").title())


@st.cache_data
def ensemble_weights():
    import json
    config = json.loads((ROOT / "configs/selected_models.json").read_text())
    return config["models"]["recommended"]


def render_hero():
    st.space()
    st.markdown('<div class="eyebrow">Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">CufflessAI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Explore how a five-second photoplethysmogram (PPG) waveform becomes an estimated '
        'systolic and diastolic blood pressure reading—and see what the models learned along the way.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        '<div class="hero-panel"><h3>A guided look at the project</h3>'
        '<p>Start with a waveform, then move through the dataset, model choices, and validation results. '
        'The goal is understanding the workflow—not replacing a cuff-based measurement.</p></div>',
        unsafe_allow_html=True,
    )


def render_overview():
    render_hero()
    st.write("")
    cols = st.columns(5)
    with cols[0]: metric_card("Records", "12,000", "UCI physiological recordings")
    with cols[1]: metric_card("Model input", "625 samples", "5 seconds at 125 Hz")
    with cols[2]: metric_card("Signals", "PPG → SBP/DBP", "Pulse waveform to pressure")
    with cols[3]: metric_card("Evaluation", "75,601 windows", "Held-out validation windows")

    st.markdown('<div class="section-kicker">The question</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Can pulse morphology carry pressure information?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">PPG tracks changes in blood volume near the skin. The project tests whether the '
        'shape and timing of those pulses contain enough information for models to estimate SBP and DBP. '
        'ABP supplies the reference labels during development; it is not an input at prediction time.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    cards = st.columns(3)
    for col, title, body in (
        (cards[0], "01 · Explore", "See the signal, its five-second window, and how the input is prepared."),
        (cards[1], "02 · Compare", "Place waveform and feature-based models beside simple baselines."),
        (cards[2], "03 · Interpret", "Read the metrics with their limits, especially at pressure extremes."),
    ):
        with col:
            st.markdown(f'<div class="model-card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def render_data_section():
    st.space()
    st.markdown('<div class="section-kicker">Dataset</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">One synchronized recording, three physiological signals</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">The UCI Cuff-Less Blood Pressure Estimation dataset contains synchronized '
        'PPG, arterial blood pressure (ABP), and ECG recordings. The model uses PPG; ABP is used to derive the '
        'reference pressure targets.</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    with cols[0]: metric_card("Source", "UCI", "Cuff-Less BP Estimation")
    with cols[1]: metric_card("Complete windows", "528,828", "Non-overlapping windows")
    with cols[2]: metric_card("Window duration", "5 seconds", "625 samples each")
    with cols[3]: metric_card("Sampling rate", "125 Hz", "All channels")

    st.write("")
    signals, ids, references = examples()
    chosen = st.selectbox("Choose a bundled example to inspect", range(len(ids)), format_func=lambda i: f"Example {i + 1}")
    sample = pd.DataFrame({"Time (seconds)": np.arange(625) / 125, "PPG amplitude": signals[chosen]})
    st.line_chart(sample, x="Time (seconds)", y="PPG amplitude", height=300)
    ref = references.loc[ids[chosen]]
    st.caption(
        f"This example comes from the {ref['split']} split. Its ABP-derived reference is "
        f"{ref['sbp']:.1f} / {ref['dbp']:.1f} mmHg. The waveform itself is the model input."
    )

    st.markdown('<div class="section-kicker">How the data becomes a model input</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-panel"><h3>Record → window → features</h3>'
        '<p>Long recordings are divided into complete, non-overlapping five-second windows. The selected models '
        'use either waveform representations, engineered PPG features, or a combination of both.</p></div>',
        unsafe_allow_html=True,
    )


def render_evaluation_section():
    st.space()
    st.markdown('<div class="section-kicker">Model evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">The recommended ensemble leads on validation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">These are validation results from the existing saved evaluation. Lower MAE and '
        'RMSE are better. The values summarize many windows; they are not a guarantee for a new person or device.</div>',
        unsafe_allow_html=True,
    )
    metrics = evaluation_metrics()
    if metrics.empty:
        st.warning("Saved evaluation metrics are not available in this checkout.")
        return

    summary = (metrics.groupby("model", as_index=False)[["sbp_mae", "dbp_mae", "sbp_rmse", "dbp_rmse"]]
               .mean())
    summary["model_name"] = summary["model"].map(display_name)
    summary["approach"] = summary["model"].map(lambda name: MODEL_INFO.get(name, {}).get("approach", "Saved model"))
    summary["description"] = summary["model"].map(lambda name: MODEL_INFO.get(name, {}).get("description", "Existing evaluated model."))
    summary = summary.sort_values("sbp_mae")
    best_sbp, best_dbp = summary.sort_values("sbp_mae").iloc[0], summary.sort_values("dbp_mae").iloc[0]
    cols = st.columns(3)
    with cols[0]: metric_card("Best SBP MAE", f"{best_sbp['sbp_mae']:.2f} mmHg", best_sbp["model_name"])
    with cols[1]: metric_card("Best DBP MAE", f"{best_dbp['dbp_mae']:.2f} mmHg", best_dbp["model_name"])
    with cols[2]: metric_card("Validation windows", "75,601", "Across 1,769 recordings")

    st.write("")
    left, right = st.columns(2)
    with left:
        st.markdown("**Systolic error**")
        st.bar_chart(summary.set_index("model_name")[["sbp_mae"]].rename(columns={"sbp_mae": "SBP MAE (mmHg)"}), horizontal=True, color="#1f6feb")
    with right:
        st.markdown("**Diastolic error**")
        st.bar_chart(summary.set_index("model_name")[["dbp_mae"]].rename(columns={"dbp_mae": "DBP MAE (mmHg)"}), horizontal=True, color="#08a88a")

    st.dataframe(
        summary[["model_name", "approach", "sbp_mae", "dbp_mae", "sbp_rmse", "dbp_rmse"]]
        .rename(columns={"model_name": "Model", "approach": "Approach", "sbp_mae": "SBP MAE", "dbp_mae": "DBP MAE", "sbp_rmse": "SBP RMSE", "dbp_rmse": "DBP RMSE"})
        .style.format({column: "{:.2f}" for column in ["SBP MAE", "DBP MAE", "SBP RMSE", "DBP RMSE"]}),
        width='stretch',
        hide_index=True,
    )

    st.markdown('<div class="section-kicker">What each model is</div>', unsafe_allow_html=True)
    model_cards = st.columns(3)
    for col, model_key in zip(model_cards, ["training_median", "resnet_l1", "cnn_c"]):
        info = MODEL_INFO[model_key]
        with col:
            st.markdown(
                f'<div class="model-card"><h4>{info["name"]}</h4>'
                f'<p><strong>{info["approach"]}</strong><br>{info["description"]}</p></div>',
                unsafe_allow_html=True,
            )
    model_cards = st.columns(2)
    for col, model_key in zip(model_cards, ["lightgbm_16", "recommended"]):
        info = MODEL_INFO[model_key]
        with col:
            st.markdown(
                f'<div class="model-card"><h4>{info["name"]}</h4>'
                f'<p><strong>{info["approach"]}</strong><br>{info["description"]}</p></div>',
                unsafe_allow_html=True,
            )

    st.space()
    st.markdown('<div class="section-kicker">Existing report visualizations</div>', unsafe_allow_html=True)
    image_cols = st.columns(2)
    for col, filename, caption in (
        (image_cols[0], "selected_comparison.png", "Comparison of the selected models on validation."),
        (image_cols[1], "selected_pressure_ranges.png", "Error patterns across pressure ranges."),
    ):
        path = PLOTS / filename
        with col:
            if path.exists():
                st.image(str(path), caption=caption, width='stretch')
            else:
                st.info(f"Report figure not found: {filename}")

    with st.expander("What do the models represent?"):
        st.markdown(
            """
            - **Training mean / median baselines** predict a typical pressure and show whether learned models add value.
            - **ResNet waveform model** learns patterns directly from prepared PPG waveform channels.
            - **Short CNN** is a smaller convolutional waveform model.
            - **LightGBM feature model** uses engineered pulse-shape and timing features.
            - **Recommended ensemble** combines existing waveform and feature-model outputs with fixed weights.
            """
        )
        st.caption("The held-out test set remains reserved. Results are educational, not clinically validated.")


def render_live_model_explanation():
    """Explain the two live models while preserving the team's comparison context."""
    metrics = evaluation_metrics()
    if metrics.empty:
        return
    comparison = metrics.groupby("model")[["sbp_mae", "dbp_mae", "sbp_rmse", "dbp_rmse"]].mean()
    if not {"resnet_l1", "cnn_c"}.issubset(comparison.index):
        return
    st.divider()
    st.subheader("How the live models compare")
    st.caption("Both live models receive the same 625-sample waveform. These saved validation results provide context; they are not final test results.")
    table = comparison.rename(index=COMPARED_MODELS, columns={"sbp_mae": "SBP MAE", "dbp_mae": "DBP MAE", "sbp_rmse": "SBP RMSE", "dbp_rmse": "DBP RMSE"})
    st.dataframe(table.round(2), hide_index=False)
    st.caption("MAE and RMSE are in mmHg; lower is better. The test set remains reserved.")
    resnet, cnn = comparison.loc["resnet_l1"], comparison.loc["cnn_c"]
    baseline = comparison.loc["training_median"] if "training_median" in comparison.index else None
    with st.expander("How to interpret the live predictions"):
        st.write("**ResNet (L1):** a deep waveform model that learns pulse-shape patterns directly from prepared PPG channels.")
        st.write("**Short CNN:** a smaller convolutional waveform model that receives the same input independently.")
        st.write(f"Validation MAE: ResNet **{resnet['sbp_mae']:.2f} / {resnet['dbp_mae']:.2f} mmHg** SBP/DBP; Short CNN **{cnn['sbp_mae']:.2f} / {cnn['dbp_mae']:.2f} mmHg** SBP/DBP.")
        if baseline is not None:
            st.write(f"Compared with always predicting the training median, the Short CNN reduces average SBP and DBP error by approximately **{1 - cnn['sbp_mae'] / baseline['sbp_mae']:.0%}** and **{1 - cnn['dbp_mae'] / baseline['dbp_mae']:.0%}** in this validation summary.")
        st.write("The recommended ensemble is evaluated in the saved comparison but is not run as a live model in this demo. The bundled examples come from training recordings, so they do not demonstrate performance on new patients.")
        weights = ensemble_weights()
        parts = " + ".join(f"{weight:.0%} {ENSEMBLE_PARTS.get(name, name)}" for name, weight in weights.items())
        st.write(f"Saved ensemble components: {parts}.")


def render_try_model():
    st.space()
    st.markdown('<div class="section-kicker">Try the model</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Turn one pulse waveform into an estimate</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Choose one of the bundled five-second PPG signals. The standalone ResNet runs '
        'locally on CPU using the same saved preprocessing and checkpoint used by the MVP.</div>',
        unsafe_allow_html=True,
    )
    st.space("small")
    st.markdown('<div class="disclaimer">Educational prototype only. Do not use this estimate for diagnosis, treatment, or medication decisions.</div>', unsafe_allow_html=True)
    st.write("")

    signals, ids, references = examples()
    selected = st.selectbox("PPG example", range(len(ids)), format_func=lambda i: f"Example {i + 1}")
    window_id = ids[selected]
    signal_frame = pd.DataFrame({"Time (seconds)": np.arange(625) / 125, "PPG (source units)": signals[selected]})
    st.line_chart(signal_frame, x="Time (seconds)", y="PPG (source units)", height=330)

    ref = references.loc[window_id]
    a, b, c = st.columns(3)
    with a: metric_card("Reference SBP", f"{ref['sbp']:.1f} mmHg", "ABP-derived label")
    with b: metric_card("Reference DBP", f"{ref['dbp']:.1f} mmHg", "ABP-derived label")
    with c: metric_card("Input", "625 samples", "5 seconds · 125 Hz")

    st.space()
    if st.button("Predict blood pressure", type="primary", width='stretch'):
        window = signals[selected:selected + 1]
        results = {}
        with st.spinner("Running the saved ResNet and Short CNN on CPU…"):
            started = perf_counter()
            for model in LIVE_MODELS:
                try:
                    predictor = predictor_resource(model)
                    with prediction_lock():
                        results[model] = predictor.predict_ppg(window, [window_id]).iloc[0]
                except (OSError, ValueError, RuntimeError) as error:
                    log_failure(model, error)
            elapsed = perf_counter() - started
        if not results:
            st.error("Prediction failed for both live models. Please retry or check the server logs.")
        else:
            columns = st.columns(len(LIVE_MODELS))
            for column, (model, label) in zip(columns, LIVE_MODELS.items()):
                with column:
                    st.markdown(f"#### {label}")
                    result = results.get(model)
                    if result is None:
                        st.warning("This model was unavailable; the other result is unaffected.")
                    elif result["rejection_reason"]:
                        st.warning(f"Rejected: {result['rejection_reason']}")
                    else:
                        st.metric("Estimated systolic", f"{result['predicted_sbp']:.1f} mmHg")
                        st.metric("Estimated diastolic", f"{result['predicted_dbp']:.1f} mmHg")
            reference = references.loc[window_id]
            st.write(f"Reference for this example: **{reference['sbp']:.1f} / {reference['dbp']:.1f} mmHg**.")
            st.success(f"Prediction completed in {elapsed:.2f} seconds, excluding first-load time.")
            st.caption("Both models received the same waveform. Reference values are for learning only and are not model inputs.")
    render_live_model_explanation()


def assess_camera_quality(times, values, window):
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    pulse = sosfiltfilt(butter(3, [0.5, 4.0], btype="bandpass", fs=125, output="sos"), detrend(window))
    peaks, _ = find_peaks(pulse, distance=20, prominence=max(np.std(pulse) * 0.25, 1e-6))
    intervals = np.diff(peaks) / 125
    frame_rate = (len(times) - 1) / max((times[-1] - times[0]) / 1000, 1e-6)
    pulse_bpm = 60 / np.median(intervals) if len(intervals) else np.nan
    regularity = np.std(intervals) / np.mean(intervals) if len(intervals) > 1 and np.mean(intervals) else np.inf
    reasons, warnings = [], []
    if len(values) < 80:
        reasons.append("too few camera samples")
    if np.percentile(values, 98) - np.percentile(values, 2) < max(np.std(values) * 2, 1e-5):
        reasons.append("finger color changed too little")
    if len(peaks) < 3:
        reasons.append("fewer than three pulse peaks were detected")
    if not np.isfinite(pulse_bpm) or pulse_bpm < 40 or pulse_bpm > 180:
        reasons.append("no plausible pulse rate was detected")
    if frame_rate < 12 or frame_rate > 90:
        warnings.append(f"measured frame rate is {frame_rate:.1f} Hz")
    if regularity > 0.35:
        warnings.append("pulse intervals are irregular")
    return {"status": "good" if not reasons else "poor", "reasons": reasons, "warnings": warnings,
            "frames": len(values), "frame_rate": frame_rate, "detected_beats": len(peaks), "pulse_bpm": pulse_bpm}


def prepare_camera_ppg(payload):
    times = np.asarray(payload.get("times", []), dtype=float)
    values = np.asarray(payload.get("values", []), dtype=float)
    if len(times) < 80 or len(values) != len(times):
        raise ValueError("The camera did not capture enough usable samples. Try again and keep your finger still.")
    order = np.argsort(times)
    times, values = times[order], values[order]
    seconds = (times - times[0]) / 1000
    window = np.interp(np.linspace(seconds[0], seconds[-1], 625), seconds, values).astype(np.float32)
    return window, assess_camera_quality(times, values, window)


def render_camera_section():
    st.space()
    st.markdown('<div class="section-kicker">Experimental input</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Use a webcam or phone camera as a fingertip PPG sensor</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-copy">On a laptop, use the built-in or external webcam. On a phone, use the rear camera and flash. Cover the lens and flash with one fingertip, keep still for 10 seconds, and allow browser camera access.</div>', unsafe_allow_html=True)
    st.markdown('<div class="disclaimer"><strong>Experimental only.</strong> Camera-derived results are not validated for medical use and should not guide diagnosis or treatment.</div>', unsafe_allow_html=True)
    st.write("")
    laptop, phone = st.columns(2)
    with laptop:
        st.markdown(
            '<div class="model-card"><h4>Laptop webcam</h4><p>Allow access to the built-in or external webcam. '
            'Place one fingertip close over the webcam, use bright steady room light, and keep still for the full '
            '10-second capture. Laptop webcams usually do not have a flash.</p></div>',
            unsafe_allow_html=True,
        )
    with phone:
        st.markdown(
            '<div class="model-card"><h4>Phone camera</h4><p>Use the rear camera and flash. Cover both the lens '
            'and flash completely with one fingertip, use gentle pressure, and keep your finger still. Choose Allow '
            'when the browser asks for camera access.</p></div>',
            unsafe_allow_html=True,
        )
    st.caption("The camera recording finishing does not guarantee that the signal is usable; the app checks it before processing.")
    from demo.camera_component import camera_ppg
    payload = camera_ppg(duration_seconds=10, height=500, key="phone_camera_ppg")
    if payload and payload.get("status") == "complete":
        st.session_state["camera_payload"] = payload
    payload = st.session_state.get("camera_payload")
    if not payload:
        st.info("Start capture, cover the camera and flash with one fingertip, and keep still for 10 seconds.")
        return
    st.info("Capture received. Checking signal quality before allowing model processing…")
    try:
        window, quality = prepare_camera_ppg(payload)
    except ValueError as error:
        st.error(f"Capture received, but it was not usable: {error}")
        return
    st.markdown('<div class="section-kicker">Captured signal</div>', unsafe_allow_html=True)
    st.line_chart(pd.DataFrame({"Sample": np.arange(625), "Camera PPG": window}), x="Sample", y="Camera PPG", height=280)
    if quality["status"] == "good":
        st.success("Signal accepted. It passed the basic quality checks and is ready for the model.")
    else:
        st.error("Signal rejected. The recording finished, but it did not pass the basic PPG quality checks.")
        for reason in quality["reasons"]:
            st.write(f"• {reason.capitalize()}")
        return
    if quality["warnings"]:
        st.warning(" · ".join(quality["warnings"]))
    cols = st.columns(4)
    with cols[0]: metric_card("Frames captured", f"{quality['frames']:,}", "Browser camera samples")
    with cols[1]: metric_card("Measured frame rate", f"{quality['frame_rate']:.1f} Hz", "Before resampling")
    with cols[2]: metric_card("Detected beats", str(quality["detected_beats"]), "Pulse-band peaks")
    pulse = "—" if not np.isfinite(quality["pulse_bpm"]) else f"{quality['pulse_bpm']:.0f} BPM"
    with cols[3]: metric_card("Estimated pulse", pulse, "Quality-screening estimate")
    if st.button("Run experimental camera prediction", type="primary", width="stretch"):
        try:
            with st.spinner("Running the saved ResNet on the camera-derived waveform…"):
                predictor = predictor_resource("resnet_l1")
                started = perf_counter()
                with prediction_lock():
                    result = predictor.predict_ppg(window[None, :], ["camera_capture"]).iloc[0]
                elapsed = perf_counter() - started
            if result["rejection_reason"]:
                st.warning(f"The model rejected this signal: {result['rejection_reason']}")
            else:
                st.metric("Estimated systolic", f"{result['predicted_sbp']:.1f} mmHg")
                st.metric("Estimated diastolic", f"{result['predicted_dbp']:.1f} mmHg")
                st.success(f"Prediction completed in {elapsed:.2f} seconds, excluding first-load time.")
                st.caption("This result has no cuff reference and has not been validated for phone-camera input.")
        except (OSError, ValueError, RuntimeError) as error:
            st.error("Camera prediction failed. Capture another signal and try again.")
            log_failure("camera_resnet", error)


def assess_camera_quality(times, values, window):
    """Return simple quality indicators before allowing camera inference."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    centered = detrend(window)
    sos = butter(3, [0.5, 4.0], btype="bandpass", fs=125, output="sos")
    pulse = sosfiltfilt(sos, centered)
    peaks, _ = find_peaks(pulse, distance=20, prominence=max(np.std(pulse) * 0.25, 1e-6))
    intervals = np.diff(peaks) / 125
    frame_rate = (len(times) - 1) / max((times[-1] - times[0]) / 1000, 1e-6)
    pulse_bpm = 60 / np.median(intervals) if len(intervals) else np.nan
    regularity = np.std(intervals) / np.mean(intervals) if len(intervals) > 1 and np.mean(intervals) else np.inf
    dynamic_range = float(np.percentile(values, 98) - np.percentile(values, 2))
    reasons = []
    warnings = []
    if len(values) < 80:
        reasons.append("too few camera samples")
    if frame_rate < 12 or frame_rate > 90:
        warnings.append(f"measured frame rate is {frame_rate:.1f} Hz")
    if dynamic_range < max(np.std(values) * 2, 1e-5):
        reasons.append("finger color changed too little")
    if len(peaks) < 3:
        reasons.append("fewer than three pulse peaks were detected")
    if not np.isfinite(pulse_bpm) or pulse_bpm < 40 or pulse_bpm > 180:
        reasons.append("no plausible pulse rate was detected")
    if regularity > 0.35:
        warnings.append("pulse intervals are irregular")
    return {
        "status": "good" if not reasons else "poor",
        "reasons": reasons,
        "warnings": warnings,
        "frames": len(values),
        "frame_rate": frame_rate,
        "detected_beats": len(peaks),
        "pulse_bpm": pulse_bpm,
    }


def prepare_camera_ppg(payload):
    times = np.asarray(payload.get("times", []), dtype=float)
    values = np.asarray(payload.get("values", []), dtype=float)
    if len(times) < 80 or len(values) != len(times):
        raise ValueError("The camera did not capture enough usable samples. Try again and keep your finger still.")
    order = np.argsort(times)
    times, values = times[order], values[order]
    relative_seconds = (times - times[0]) / 1000
    target = np.linspace(relative_seconds[0], relative_seconds[-1], 625)
    window = np.interp(target, relative_seconds, values)
    quality = assess_camera_quality(times, values, window)
    return window.astype(np.float32), quality


def render_camera_section():
    st.space()
    st.markdown('<div class="section-kicker">Experimental input</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Use a webcam or phone camera as a fingertip PPG sensor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">On a laptop, this uses the built-in or external webcam. On a phone, use the rear camera '
        'and flash. The browser samples fingertip color changes, then the app screens the signal before model inference.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="disclaimer"><strong>Experimental only.</strong> Camera-derived PPG was not the acquisition setup '
        'used to train this model. Do not use this output for diagnosis, treatment, or medication decisions.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    laptop, phone = st.columns(2)
    with laptop:
        st.markdown(
            '<div class="model-card"><h4>Laptop webcam</h4><p>Allow webcam access, place one fingertip close over '
            'the webcam, use bright steady room light, and keep still for 10 seconds. Laptop webcams usually do not have a flash.</p></div>',
            unsafe_allow_html=True,
        )
    with phone:
        st.markdown(
            '<div class="model-card"><h4>Phone camera</h4><p>Use the rear camera and flash. Cover both the lens and '
            'flash completely with one fingertip, keep still, and use gentle pressure.</p></div>',
            unsafe_allow_html=True,
        )
    st.caption("If the preview is blank, choose Allow in the browser permission prompt and reload the page.")

    from demo.camera_component import camera_ppg
    payload = camera_ppg(duration_seconds=10, height=500, key="phone_camera_ppg")
    if payload and payload.get("status") == "complete":
        st.session_state["camera_payload"] = payload
    payload = st.session_state.get("camera_payload")
    if not payload:
        st.info("Start capture, cover the camera and flash with one fingertip, and keep still for 10 seconds.")
        return

    st.info("Capture received. Checking signal quality before allowing model processing…")
    try:
        window, quality = prepare_camera_ppg(payload)
    except ValueError as error:
        st.error(f"Capture received, but it was not usable: {error}")
        st.info("The browser recording finished, but the app did not receive enough usable samples. Start a new capture and keep your finger still for the full 10 seconds.")
        return

    st.markdown('<div class="section-kicker">Captured signal</div>', unsafe_allow_html=True)
    st.line_chart(pd.DataFrame({"Sample": np.arange(625), "Camera PPG": window}), x="Sample", y="Camera PPG", height=280)
    if quality["status"] == "good":
        st.success("Signal accepted. It passed the basic quality checks and is ready for the model.")
    else:
        st.error("Signal rejected. The recording finished, but it did not pass the basic PPG quality checks, so it will not be processed.")
        for reason in quality["reasons"]:
            st.write(f"• {reason.capitalize()}")
        st.info("Try covering the camera and flash completely, keeping your finger still, and using gentle pressure.")
    if quality["warnings"]:
        st.warning(" · ".join(quality["warnings"]))

    cols = st.columns(4)
    with cols[0]: metric_card("Frames captured", f"{quality['frames']:,}", "Browser camera samples")
    with cols[1]: metric_card("Measured frame rate", f"{quality['frame_rate']:.1f} Hz", "Before resampling")
    with cols[2]: metric_card("Detected beats", str(quality["detected_beats"]), "Pulse-band peaks")
    pulse_label = "—" if not np.isfinite(quality["pulse_bpm"]) else f"{quality['pulse_bpm']:.0f} BPM"
    with cols[3]: metric_card("Estimated pulse", pulse_label, "Quality-screening estimate")

    if quality["status"] != "good":
        return

    st.space()
    if st.button("Run experimental camera prediction", type="primary", width="stretch"):
        try:
            with st.spinner("Running the saved ResNet on the camera-derived waveform…"):
                predictor, lock = predictor_resource()
                started = perf_counter()
                with lock:
                    result = predictor.predict_ppg(window[None, :], ["camera_capture"]).iloc[0]
                elapsed = perf_counter() - started
            if result["rejection_reason"]:
                st.warning(f"The model rejected this signal: {result['rejection_reason']}")
            else:
                left, right = st.columns(2)
                with left: metric_card("Estimated systolic", f"{result['predicted_sbp']:.1f} mmHg", "Experimental ResNet output")
                with right: metric_card("Estimated diastolic", f"{result['predicted_dbp']:.1f} mmHg", "Experimental ResNet output")
                st.success(f"Prediction completed in {elapsed:.2f} seconds, excluding first-load time.")
                st.caption("This result has no cuff reference and has not been validated for phone-camera input.")
        except (OSError, ValueError, RuntimeError) as error:
            st.error("Camera prediction failed. Capture another signal and try again.")
            import logging
            logging.getLogger(__name__).exception("Camera prediction failed: %s", error)


def main():
    inject_styles()
    with st.sidebar:
        st.markdown("## CufflessAI")
        st.caption("An educational look at PPG-based blood-pressure estimation")
        page = st.radio("Explore", ["Overview", "Try the model", "Phone camera (experimental)", "Understand the data", "See the evaluation"])
        st.divider()
        st.markdown("**Current demo scope**")
        st.caption("Bundled PPG examples · CPU inference · existing saved evaluation")
        st.caption("Camera input is experimental; no live medical monitoring")

    if page == "Overview":
        render_overview()
    elif page == "Try the model":
        render_try_model()
    elif page == "Phone camera (experimental)":
        render_camera_section()
    elif page == "Understand the data":
        render_data_section()
    else:
        render_evaluation_section()

    st.divider()
    st.caption("CufflessAI · PPG waveform → estimated SBP/DBP · educational prototype")


if __name__ == "__main__":
    main()
