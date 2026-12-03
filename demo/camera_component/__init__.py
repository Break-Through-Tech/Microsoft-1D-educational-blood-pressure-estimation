"""Inline Streamlit component for experimental browser-camera PPG capture."""

import streamlit as st

HTML = """
<div class="camera-shell">
  <video id="preview" autoplay muted playsinline></video>
  <canvas id="sample-canvas" width="64" height="48" hidden></canvas>
  <div class="camera-controls">
    <button id="start" type="button">Allow camera and start</button>
    <span id="status">Camera is off.</span>
  </div>
  <p id="hint">On a laptop, cover the webcam with one fingertip. On a phone, cover the rear lens and flash. A completed recording still needs a quality check.</p>
</div>
"""

CSS = """
.camera-shell { border:1px solid #d9e2ec; border-radius:16px; padding:14px; background:#fff; color:#102a43; font-family:system-ui,-apple-system,sans-serif; }
#preview { display:block; width:100%; max-height:360px; object-fit:cover; border-radius:12px; background:#102a43; transform:scaleX(-1); }
.camera-controls { display:flex; align-items:center; gap:12px; margin-top:12px; flex-wrap:wrap; }
#start { border:0; border-radius:8px; padding:10px 14px; background:#1f6feb; color:#fff; font-weight:700; cursor:pointer; }
#start:disabled { opacity:.6; cursor:wait; }
#status { color:#627d98; font-size:.9rem; }
#hint { color:#627d98; line-height:1.45; margin:10px 0 0; font-size:.9rem; }
"""

JS = """
export default function(component) {
const { data, setStateValue, parentElement } = component;
const video = parentElement.querySelector('#preview');
const canvas = parentElement.querySelector('#sample-canvas');
const context = canvas.getContext('2d', { willReadFrequently: true });
const button = parentElement.querySelector('#start');
const status = parentElement.querySelector('#status');
const hint = parentElement.querySelector('#hint');
const durationMs = (data && data.duration_seconds ? data.duration_seconds : 10) * 1000;

function setStatus(message) { status.textContent = message; }

async function capture() {
  button.disabled = true;
  setStatus('Requesting camera access…');
  let stream;
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('This browser does not support camera access.');
    }
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 640 }, height: { ideal: 480 } }
    });
    video.srcObject = stream;
    await video.play();
    const values = [];
    const times = [];
    const started = performance.now();
    setStatus('Capturing… keep your finger still.');
    hint.textContent = 'Capture runs for ' + Math.round(durationMs / 1000) + ' seconds.';
    while (performance.now() - started < durationMs) {
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frame = context.getImageData(0, 0, canvas.width, canvas.height).data;
      let red = 0;
      let green = 0;
      let blue = 0;
      const count = frame.length / 4;
      for (let index = 0; index < frame.length; index += 4) {
        red += frame[index];
        green += frame[index + 1];
        blue += frame[index + 2];
      }
      values.push((red / count) - ((green + blue) / (2 * count)));
      times.push(performance.now());
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    stream.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    setStatus('Capture complete. Sending signal for quality checks…');
    await setStateValue('capture', { status: 'complete', times, values });
  } catch (error) {
    if (stream) stream.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    setStatus('Camera unavailable.');
    hint.textContent = error.message || 'Allow camera access and try again.';
    await setStateValue('capture', { status: 'error', message: error.message || 'Camera access failed.' });
  } finally {
    button.disabled = false;
  }
}

button.addEventListener('click', capture);
return () => button.removeEventListener('click', capture);
};
"""

_camera_component = st.components.v2.component(
    "cufflessai_camera_ppg",
    html=HTML,
    css=CSS,
    js=JS,
)


def camera_ppg(*, duration_seconds=10, height=500, key=None):
    """Render the camera and return the latest completed capture payload."""
    result = _camera_component(
        key=key,
        data={"duration_seconds": duration_seconds},
        default={"capture": None},
        height=height,
        on_capture_change=lambda: None,
    )
    return getattr(result, "capture", None)
