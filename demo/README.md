# CufflessAI educational demo

The Streamlit app has four guided views:

- **Overview** introduces the project and the PPG-to-pressure question.
- **Try the model** runs the standalone ResNet and Short CNN (seed 2026) on the same bundled five-second PPG waveform.
- **Phone camera (experimental)** captures fingertip color samples with browser `getUserMedia()`, screens the signal quality, and sends acceptable captures through the ResNet.
- **Understand the data** explains the UCI dataset and shows an interactive waveform example.
- **See the evaluation** visualizes the existing validation metrics and report figures for the saved models.

Inference outputs are calculated live; the bundle has no saved predictions. It contains two checkpoints and twelve
training examples, about 347 KB total. Reference pressures are displayed only for comparison. The evaluation view
reads the existing `reports/final/` CSV and PNG artifacts and does not retrain or load the full dataset.

The checkpoint and PPG examples are copied unchanged from the `modeling-v1`
release's `selected-v1` bundle. The demo config retains `resnet_l1` and `cnn_c`,
seed 2026; reference columns are extracted from the release's example table. The
local manifest records checksums, and the shared loader verifies the config and
each checkpoint before loading.

## Run locally

From the repository root, using Python **3.13**:

```powershell
python -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install -r demo/requirements.txt
.\.venv-demo\Scripts\python.exe -m streamlit run demo/streamlit_app.py
```

This separate environment installs CPU-only PyTorch. It does not require the
dataset downloads, LightGBM, NeuroKit, notebook packages, or a GPU. Some training
dependencies remain because the app reuses the supported loader.

Verify the UI and bundled inference:

```powershell
.\.venv-demo\Scripts\python.exe -m unittest tests.test_demo_app -v
```

## Deploy to Streamlit Community Cloud

1. Push the demo and shared repository code to a GitHub branch.
2. Open https://share.streamlit.io/ and choose **Create app**.
3. Select the repository and that branch; set the main file to
   `demo/streamlit_app.py`.
4. In **Advanced settings**, choose **Python 3.13**, then deploy.
5. Select an example and click **Predict blood pressure**. Confirm that two
   pressure estimates appear; switch examples and predict again.

Community Cloud finds `demo/requirements.txt` beside the entrypoint before the
root requirements file. Do not select the training requirements. Model assets
are tracked with the demo, so startup needs no release download or credentials.
Repository administrator access may be required by Streamlit. If the fellowship
organization cannot grant it, an authorized fork is another deployment option.

## Experimental phone-camera mode

Select **Phone camera (experimental)**. On a laptop, allow the built-in or external webcam. On a phone, use the rear
camera and flash, cover both the lens and flash with one fingertip, and keep still for 10 seconds. The browser samples
fingertip color with `getUserMedia()`, then the app resamples the signal to 125 Hz and checks for pulse structure.

Captures with too few samples, too little variation, too few detected beats, or no plausible pulse rate are rejected.
This is an acquisition experiment, not a validated blood-pressure device; camera-derived results should not be used
for medical decisions. Camera access requires browser permission and HTTPS or localhost.

## Hosting constraints and incremental rollout

Checked November 11, 2026: Streamlit's current documentation lists approximately
690 MB minimum to 2.7 GB maximum RAM and up to two CPU cores. These figures are
explicitly variable, not a guaranteed allocation. Only a successful deployment
and live request can establish fit for this account. Apps sleep after 12 idle
hours; open and test the app before presenting.

Local CPU-only Windows smoke test: the complete UI test process peaked at
449 MiB physical RAM (about 1.46 GiB peak Windows committed memory). The first
click, including model imports/loading, took 9.8 seconds; a subsequent click
took 0.37 seconds. Windows memory accounting differs from Linux container
accounting, so these numbers are evidence for trying deployment, not a promise
that the lowest cloud allocation is sufficient.

Start with this single model. After a cloud smoke test, check the app logs and
memory behavior before adding the short CNN, then LightGBM/the full ensemble.
Keep one cached model per process, serialize inference, and bound requests to
one bundled waveform. Do not load full datasets or train on the host.

The bundled examples are training data and do not demonstrate generalization.
This is an educational prototype, not a clinical tool. The held-out test set
remains untouched.

Sources:
- [Streamlit resources and sleep policy](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
- [Dependency file discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Python selection](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Repository permissions](https://docs.streamlit.io/deploy/streamlit-community-cloud/status)
