"""QueueSense - Streamlit dashboard: uploaded video, live camera, and alerts."""
import cv2
import pandas as pd
import streamlit as st

from modules import analytics
from modules.alerts import AlertManager, send_telegram
from modules.person_detector import ModelLoadError, PersonDetector
from modules.pipeline import analyze_frames
from modules.queue_analyzer import QueueAnalyzer
from modules.video_processor import CameraStream, VideoError, VideoProcessor
from utils import config
from utils.helpers import ensure_dirs, format_minutes, save_uploaded_file, validate_upload

st.set_page_config(page_title="QueueSense", page_icon="🚦", layout="wide")
ensure_dirs()

st.markdown(
    """
    <style>
      .block-container {padding-top: 4.5rem;}
      .qs-title {font-size: 2.1rem; font-weight: 700; margin-bottom: 0; line-height: 1.4;}
      .qs-sub {color: #6b7280; margin-top: 0; margin-bottom: 1rem;}
      .qs-badge {padding: 0.9rem 1rem; border-radius: 10px; color: white;
                 font-weight: 700; text-align: center; font-size: 1.3rem;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown('<p class="qs-title">🚦 QueueSense</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="qs-sub">Smart queue-length detection and waiting-time estimation '
    "for hospitals, banks, canteens and service counters.</p>",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the AI model... the first time can take 1 to 3 minutes. Please wait.")
def load_detector() -> PersonDetector:
    return PersonDetector()


def status_badge(status: str) -> str:
    return f'<div class="qs-badge" style="background:{config.STATUS_COLORS[status]}">Queue: {status}</div>'


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio("Input source", ["Upload video", "Live camera / stream"], key="mode")
    service_rate = st.number_input("Service rate (people served / minute)", 0.1, 60.0,
                                   config.DEFAULT_SERVICE_RATE, 0.1, key="service_rate")
    conf = st.slider("Detection confidence", 0.10, 0.90, config.DEFAULT_CONFIDENCE, 0.05, key="conf")
    if mode == "Upload video":
        frame_skip = st.slider("Analyse every Nth frame", 1, 30, config.DEFAULT_FRAME_SKIP,
                               help="Higher = faster on CPU, lower = more detailed.", key="frame_skip")
    else:
        interval = st.slider("Analyse a frame every (seconds)", 0.0, 5.0,
                             config.LIVE_DEFAULT_INTERVAL_SEC, 0.1,
                             help="0 = every frame (heavy on CPU).", key="interval")
    st.subheader("Queue region (ROI)")
    st.caption("Percent of the frame. Only people standing inside are counted.")
    rx = st.slider("Left - Right (%)", 0, 100,
                   (int(config.DEFAULT_ROI[0] * 100), int(config.DEFAULT_ROI[2] * 100)), key="rx")
    ry = st.slider("Top - Bottom (%)", 0, 100,
                   (int(config.DEFAULT_ROI[1] * 100), int(config.DEFAULT_ROI[3] * 100)), key="ry")
    st.subheader("Status thresholds (min)")
    low_max = st.number_input("Low up to", 0.5, 120.0, config.LOW_MAX_MINUTES, 0.5, key="low_max")
    medium_max = st.number_input("Medium up to", 1.0, 240.0, config.MEDIUM_MAX_MINUTES, 0.5, key="medium_max")
    with st.expander("🔔 Alerts"):
        alerts_on = st.checkbox("Enable alerts", True, key="alerts_on")
        alert_wait = st.number_input("Alert when wait ≥ (min)", 0.5, 240.0,
                                     config.MEDIUM_MAX_MINUTES, 0.5, key="alert_wait")
        sustain = st.number_input("...for at least (seconds)", 0, 3600,
                                  int(config.ALERT_SUSTAIN_SEC), 5, key="sustain")
        cooldown = st.number_input("Minimum gap between alerts (seconds)", 0, 7200,
                                   int(config.ALERT_COOLDOWN_SEC), 10, key="cooldown")
        st.caption("Optional phone notification via a Telegram bot:")
        tg_token = st.text_input("Telegram bot token", type="password", key="tg_token")
        tg_chat = st.text_input("Telegram chat ID", key="tg_chat")

if rx[0] >= rx[1] or ry[0] >= ry[1]:
    st.error("Invalid ROI: left must be less than right, and top less than bottom.")
    st.stop()
analyzer = QueueAnalyzer((rx[0] / 100, ry[0] / 100, rx[1] / 100, ry[1] / 100))

# ------------------------------------------------------------------ source selection
live = mode == "Live camera / stream"
run = False
frame_factory = None
cleanup = lambda: None  # noqa: E731
total_frames = 0
source_name = "live"

if not live:
    st.subheader("1. Upload a queue video")
    uploaded = st.file_uploader("MP4, AVI, MOV, MKV or WebM",
                                type=[e.strip(".") for e in config.ALLOWED_EXTENSIONS])
    if uploaded is None:
        st.info("Upload a video to begin. A fixed camera viewing the queue works best.")
    else:
        ok, msg = validate_upload(uploaded.name, uploaded.size)
        if not ok:
            st.error(msg)
            st.stop()
        file_key = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.get("file_key") != file_key:
            for k in ("records", "alert_log", "video_path"):
                st.session_state.pop(k, None)
            st.session_state["file_key"] = file_key
            st.session_state["video_path"] = str(save_uploaded_file(uploaded))
        try:
            video = VideoProcessor(st.session_state["video_path"])
            first = video.first_frame()
        except VideoError as e:
            st.error(f"Invalid video: {e}")
            st.stop()

        preview = cv2.resize(first, (config.INFERENCE_WIDTH,
                                     int(first.shape[0] * config.INFERENCE_WIDTH / first.shape[1])))
        info = video.info
        c1, c2 = st.columns([2, 1])
        with c1:
            st.image(cv2.cvtColor(analyzer.draw(preview, []), cv2.COLOR_BGR2RGB),
                     caption="Queue region preview", width="stretch")
        with c2:
            st.markdown("**Video details**")
            st.write(f"Resolution: {info.width}x{info.height}")
            st.write(f"FPS: {info.fps:.1f}")
            st.write(f"Duration: {info.duration_sec:.1f} s")
            st.write(f"Frames analysed: ~{info.total_frames // frame_skip}")
            run = st.button("▶ Start analysis", type="primary", width="stretch")
        frame_factory = lambda: video.frames(frame_skip, config.INFERENCE_WIDTH)  # noqa: E731
        total_frames = info.total_frames
        source_name = uploaded.name
else:
    st.subheader("1. Connect a camera")
    source = st.text_input("Camera index or stream URL", "0", key="cam_source",
                           help="0 = default webcam. For IP cameras use an RTSP/HTTP URL such as "
                                "rtsp://user:pass@192.168.1.20:554/stream. A video file path also "
                                "works for testing.")
    st.caption("The camera must be reachable from the computer running Streamlit. "
               "The blue box on the live view is your queue zone.")
    b1, b2 = st.columns(2)
    run = b1.button("▶ Start live monitoring", type="primary", width="stretch")
    b2.button("⏹ Stop", width="stretch")  # any click reruns the script, which ends the loop

    def _open_stream():
        stream = CameraStream(source)
        nonlocal_cleanup[0] = stream.release
        return stream.frames(interval, config.INFERENCE_WIDTH)

    nonlocal_cleanup = [lambda: None]
    frame_factory = _open_stream
    source_name = f"camera_{source}"

# ------------------------------------------------------------------ processing
if run:
    try:
        detector = load_detector()
    except ModelLoadError as e:
        st.error(str(e))
        st.stop()
    try:
        frames = frame_factory()
    except VideoError as e:
        st.error(str(e))
        st.stop()
    cleanup = (nonlocal_cleanup[0] if live else frames.close)

    manager = AlertManager(alert_wait, sustain, cooldown) if alerts_on else None
    records = []
    st.session_state["records"] = records          # same list object: survives a Stop click
    st.session_state["alert_log"] = manager.history if manager else []
    st.session_state["source_name"] = source_name

    st.subheader("2. Live monitoring" if live else "2. Live analysis")
    alert_ph = st.empty()
    left, right = st.columns([2, 1])
    frame_ph = left.empty()
    m_people, m_queue, m_wait, badge_ph = right.empty(), right.empty(), right.empty(), right.empty()
    progress = None if live else st.progress(0.0)

    try:
        for record, annotated, n_people, alert in analyze_frames(
                frames, detector, analyzer, conf, service_rate, low_max, medium_max, manager):
            records.append(record)
            if live and len(records) > config.MAX_LIVE_RECORDS:
                del records[0]
            frame_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
            m_people.metric("People detected (frame)", n_people)
            m_queue.metric("People in queue", record["queue_count"])
            m_wait.metric("Estimated wait", format_minutes(record["waiting_min"]))
            badge_ph.markdown(status_badge(record["status"]), unsafe_allow_html=True)
            if progress is not None and total_frames:
                progress.progress(min(1.0, record["frame"] / total_frames))
            if alert:
                note = ""
                if tg_token and tg_chat:
                    sent, info_msg = send_telegram(tg_token, tg_chat, alert["message"])
                    note = " Telegram sent." if sent else f" Telegram failed: {info_msg}"
                alert_ph.error(f"🔔 {alert['message']} (at {alert['time_sec']} s).{note}")
                st.toast(alert["message"], icon="🔔")
    except VideoError as e:
        st.warning(str(e))
    except Exception as e:  # keep the UI alive on unexpected runtime errors
        st.error(f"Processing stopped: {e}")
    finally:
        cleanup()          # always release the camera / file handle

    if progress is not None:
        progress.progress(1.0)
    if records:
        analytics.save_report(analytics.build_dataframe(records), source_name)
    else:
        st.error("No frames could be processed.")

# ------------------------------------------------------------------ results
records = st.session_state.get("records")
if records:
    df = analytics.build_dataframe(records)
    st.subheader("3. Queue analytics")
    s = analytics.summarize(df)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Average queue", s["avg_queue"])
    k2.metric("Peak queue", s["peak_queue"])
    k3.metric("Average wait", format_minutes(s["avg_wait"]))
    k4.metric("Peak wait", format_minutes(s["peak_wait"]))

    g1, g2 = st.columns([2, 1])
    g1.pyplot(analytics.plot_queue_history(df))
    g2.pyplot(analytics.plot_status_distribution(df))

    alert_log = st.session_state.get("alert_log") or []
    if alert_log:
        st.subheader("🔔 Alert log")
        st.dataframe(pd.DataFrame(alert_log), width="stretch")

    with st.expander("View data table"):
        st.dataframe(df, width="stretch")
    st.download_button("⬇ Download CSV report", analytics.to_csv_bytes(df),
                       file_name="queuesense_report.csv", mime="text/csv")