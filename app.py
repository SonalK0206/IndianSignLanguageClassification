"""ISL greetings recognition demo (runs locally and on Streamlit Community Cloud).

    pip install -r requirements.txt
    streamlit run app.py

Put these files in the same folder as app.py:
    landmark_lstm_q.tflite, classes.json, hand.task, pose.task
"""
import base64
import json
import tempfile
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from mediapipe.tasks.python import BaseOptions, vision

HERE = Path(__file__).parent
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]      # nose, shoulders, elbows, wrists
POSE_W, HAND_W, HAND_CONF = 960, 1280, 0.3  # must match training preprocessing
MODEL_FILES = ["landmark_lstm_q.tflite", "classes.json", "hand.task", "pose.task"]

st.set_page_config(page_title="ISL Greetings Recognition", page_icon="🤟", layout="wide")


# ---------- resources ----------
@st.cache_resource
def load_resources():
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HERE / "hand.task")), num_hands=2,
        min_hand_detection_confidence=HAND_CONF, min_hand_presence_confidence=HAND_CONF))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HERE / "pose.task"))))
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_path=str(HERE / "landmark_lstm_q.tflite"))
    interp.allocate_tensors()
    classes = json.loads((HERE / "classes.json").read_text(encoding="utf-8"))
    # the models are shared by all visitors, so only one may use them at a time
    return hand, pose, interp, classes, threading.Lock()


# ---------- landmark extraction (same as training) ----------
def to_mp(frame):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def resize_w(f, w):
    return cv2.resize(f, (w, int(f.shape[0] * w / f.shape[1])))


def detect(f_pose, f_hand, hand_det, pose_det):
    h, w = f_pose.shape[:2]
    scale = np.array([w, h, w], np.float32)
    pr = pose_det.detect(to_mp(f_pose))
    if not pr.pose_landmarks:
        return None
    lm = pr.pose_landmarks[0]
    pose = np.array([[p.x, p.y, p.z] for p in lm]) * scale
    vis_ok = lm[15].visibility > 0.5 and lm[16].visibility > 0.5
    found = [np.array([[p.x, p.y, p.z] for p in hand]) * scale
             for hand in hand_det.detect(to_mp(f_hand)).hand_landmarks]
    slots = np.zeros((2, 21, 3))
    mid_x = (pose[11, 0] + pose[12, 0]) / 2
    wrists = pose[[15, 16], :2]
    dist = lambda hnd, i: np.linalg.norm(hnd[0, :2] - wrists[i])
    if len(found) >= 2:
        a, b = found[:2]
        if vis_ok:
            if dist(a, 0) + dist(b, 1) > dist(a, 1) + dist(b, 0):
                a, b = b, a
        elif a[0, 0] < b[0, 0]:
            a, b = b, a
        slots[0], slots[1] = a, b
    elif len(found) == 1:
        hnd = found[0]
        slot = int(dist(hnd, 1) < dist(hnd, 0)) if vis_ok else (0 if hnd[0, 0] > mid_x else 1)
        slots[slot] = hnd
    return pose, slots


def extract_landmarks(frames_bgr, hand_det, pose_det):
    dets = []
    for f0 in frames_bgr:
        d = detect(resize_w(f0, POSE_W), resize_w(f0, HAND_W), hand_det, pose_det)
        if d is not None:
            dets.append(d)
    if len(dets) < 8:
        return None
    poses = np.array([d[0] for d in dets])
    mid = (poses[:, 11] + poses[:, 12]) / 2
    sw = np.median(np.linalg.norm(poses[:, 11, :2] - poses[:, 12, :2], axis=1))
    active = np.where(poses[:, [15, 16], 1].min(axis=1) < mid[:, 1] + 1.2 * sw)[0]
    if len(active):
        lo, hi = max(active[0] - 2, 0), min(active[-1] + 2, len(dets) - 1)
    else:
        lo, hi = 0, len(dets) - 1
    idx = np.linspace(lo, hi, 16).round().astype(int)
    lms = []
    for i in idx:
        pose, hands = dets[i]
        pts = np.concatenate([hands.reshape(42, 3), pose[POSE_IDS]])
        present = np.concatenate([np.repeat(hands.any(axis=(1, 2)), 21), np.ones(7, bool)])
        pts = np.where(present[:, None], (pts - mid[i]) / sw, 0)
        lms.append(pts.ravel())
    return np.array(lms, np.float32)           # (16, 147)


def feats(X):
    """Identical to the training feature function."""
    N = len(X)
    P = X.reshape(N, 16, 49, 3).copy()
    flags = np.zeros((N, 16, 2), np.float32)
    t = np.arange(16)
    for n in range(N):
        for h in range(2):
            sl = slice(h * 21, (h + 1) * 21)
            pres = (P[n, :, sl] != 0).any((1, 2))
            flags[n, :, h] = pres
            if 0 < pres.sum() < 16:
                nearest = t[pres][np.abs(t[:, None] - t[pres][None]).argmin(1)]
                P[n, :, sl] = P[n, nearest, sl]
    pos = P[..., :2].reshape(N, 16, -1)
    hands = P[:, :, :42, :2].reshape(N, 16, 2, 21, 2)
    rel = hands - hands[:, :, :, :1]
    size = np.linalg.norm(hands[:, :, :, 9] - hands[:, :, :, 0], axis=-1)
    rel = rel / (size[..., None, None] + 1e-6)
    vel = np.diff(pos, axis=1, prepend=pos[:, :1])
    return np.concatenate([pos, rel.reshape(N, 16, -1), vel, flags], -1).astype(np.float32)


def predict(lm, interp):
    x = feats(lm[None])
    interp.set_tensor(interp.get_input_details()[0]["index"], x)
    interp.invoke()
    return interp.get_tensor(interp.get_output_details()[0]["index"])[0]


# ---------- input helpers ----------
def read_video(path):
    """Yield frames one at a time so long clips don't fill the server's memory."""
    cap = cv2.VideoCapture(path)
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield f
    finally:
        cap.release()


RECORDER_JS = """
export default function ({ parentElement, setTriggerValue }) {
  const video = parentElement.querySelector("video");
  const button = parentElement.querySelector("button");
  const status = parentElement.querySelector("p");
  let stream = null;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const stop = () => {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
    video.hidden = true;
  };

  button.onclick = async () => {
    button.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
      video.srcObject = stream;
      video.hidden = false;
      await video.play();
      for (let c = 3; c > 0; c--) {
        status.textContent = "Get ready... " + c;
        await sleep(1000);
      }
      const type = ["video/webm;codecs=vp8", "video/webm", "video/mp4"]
        .find((t) => MediaRecorder.isTypeSupported(t));
      const recorder = new MediaRecorder(stream, { mimeType: type });
      const chunks = [];
      recorder.ondataavailable = (e) => chunks.push(e.data);
      const done = new Promise((r) => (recorder.onstop = r));
      recorder.start();
      status.textContent = "Recording: sign now";
      await sleep(3000);
      recorder.stop();
      await done;
      stop();
      const reader = new FileReader();
      reader.onload = () => {
        status.textContent = "Recorded. Classifying...";
        setTriggerValue("clip", {
          data: reader.result.split(",")[1],
          ext: type.includes("mp4") ? ".mp4" : ".webm" });
        button.disabled = false;
      };
      reader.readAsDataURL(new Blob(chunks, { type }));
    } catch (err) {
      stop();
      status.textContent = "Could not use the camera: " + err.message +
        ". Allow camera access in your browser, or upload a video instead.";
      button.disabled = false;
    }
  };
  return stop;
}
"""

recorder_component = st.components.v2.component(
    "isl_recorder",
    html='<button type="button">Start recording (3 seconds)</button>'
         '<p aria-live="polite"></p><video muted playsinline hidden></video>',
    css="""
    button { padding: .6rem 1.2rem; cursor: pointer; font-family: var(--st-font);
             color: #fff; background: #B4532F; border: 0; border-radius: var(--st-button-radius); }
    button:disabled { opacity: .5; cursor: wait; }
    p { font-family: var(--st-font); color: var(--st-text-color); }
    video { width: 100%; max-width: 480px; transform: scaleX(-1); }
    """,
    js=RECORDER_JS,
)


def classify(data, suffix):
    """Save the clip to a temporary file, run the pipeline, show the result."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
    try:
        with st.spinner("Detecting landmarks and classifying..."), lock:
            lm = extract_landmarks(read_video(tmp.name), hand_det, pose_det)
            probs = None if lm is None else predict(lm, interp).copy()
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    if probs is None:
        st.error("No person found in enough frames. Make sure your upper body is visible.")
        return
    order = np.argsort(probs)[::-1][:3]
    best = order[0]
    known = probs[best] >= threshold
    left, right = st.columns(2)
    left.metric("Predicted sign", classes[best] if known else "Unrecognised", border=True)
    right.metric("Confidence", f"{probs[best]:.0%}", border=True)
    if not known:
        st.warning(f"Below the threshold. Closest match: {classes[best]}")
    st.markdown("**Top 3 predictions**")
    for i in order:
        p = float(np.clip(probs[i], 0, 1))
        st.progress(p, text=f"{classes[i]}: {p:.0%}")


# ---------- UI ----------
st.markdown("""
<style>
.stApp, header[data-testid="stHeader"] { background: #FAF8F5; }
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp li,
[data-testid="stMetricValue"] { color: #2F2A3D; }
[data-testid="stSidebar"] { background: #E6DEF4; }
[data-testid="stSidebar"] :is(h2, p, label, li, div) { color: #2F2A3D; }
[data-testid="stMetric"], [data-testid="stFileUploaderDropzone"] {
    background: #F1ECF9; border-color: #CFC2E8; }
.stTabs [aria-selected="true"] p { color: #6B52A3; }
.stProgress [role="progressbar"] > div > div > div { background: #6B52A3; }
[data-testid="stFileUploaderDropzone"] button { background: #6B52A3; border: 0; }
[data-testid="stFileUploaderDropzone"] button * { color: #fff; }
[data-testid="stAlertContainer"] { background: #E6DEF4; }
[data-testid="stAlertContainer"] * { color: #2F2A3D; }
</style>
""", unsafe_allow_html=True)

st.title("Indian Sign Language greetings recognition")

missing = [f for f in MODEL_FILES if not (HERE / f).exists()]
if missing:
    st.error("Add these files next to app.py: " + ", ".join(missing))
    st.stop()

hand_det, pose_det, interp, classes, lock = load_resources()

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.5, 0.05,
                          help="Below this, the app shows 'Unrecognised'.")
    st.header("Supported signs")
    st.markdown("\n".join(f"- {c}" for c in classes))

input_col, result_col = st.columns(2, gap="large")
clip = None  # (bytes, file suffix)

with input_col, st.container(border=True):
    st.subheader("Input")
    upload_tab, record_tab = st.tabs(["Upload a video", "Record from webcam"])
    with upload_tab:
        up = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv", "webm"])
        if up:
            st.video(up)
            clip = (up.getvalue(), Path(up.name).suffix)
    with record_tab:
        st.write("Keep your head, shoulders and both hands in view. "
                 "Start with your hands down, sign once, then lower them.")
        result = recorder_component(key="recorder", on_clip_change=lambda: None)
        if result.clip:
            data = base64.b64decode(result.clip["data"])
            st.video(data, format="video/mp4" if result.clip["ext"] == ".mp4" else "video/webm")
            clip = (data, result.clip["ext"])  # a new recording takes priority

with result_col, st.container(border=True):
    st.subheader("Result")
    if clip:
        classify(*clip)
    else:
        st.info("Upload or record a sign to see the prediction here.")