# Edge AI Object Detection & Counting (ExecuTorch + Streamlit)

Hackathon PS2: AI for Safer Communities.
Pretrained YOLO11n (COCO) -> ExecuTorch `.pte` (XNNPACK) -> counts per frame,
annotated images, average inference time and throughput.

## Repo layout
```
app.py
requirements.txt
.gitignore
models/yolo11n_320.pte      <- you add this (exported in Colab)
```

## 1. Export the model (Colab, once)
```python
!pip install -q ultralytics executorch
from ultralytics import YOLO
YOLO("yolo11n.pt").export(format="executorch", imgsz=320)
!find . -name "*.pte"
```
Download the `.pte`, rename it `yolo11n_320.pte`, put it in `models/`.

## 2. Run locally (laptop or Raspberry Pi 64-bit OS)
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open the URL shown (http://localhost:8501). On a Pi, run the same commands:
the app then reports the Pi as the device and the timings are real Pi timings.

## 3. Push to GitHub
```bash
git init
git add .
git commit -m "Edge AI counter with ExecuTorch and Streamlit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/edge-ai-counter.git
git push -u origin main
```
(The `.pte` is ~10 MB, fine for normal GitHub. No LFS needed.)

## 4. Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** -> choose your repo, branch `main`, main file `app.py`.
3. Open **Advanced settings** and choose **Python 3.11** (ExecuTorch wheels support 3.10-3.12).
4. Deploy and wait for the build (several minutes).

## Important honesty note
Streamlit Cloud is an x86 cloud machine, NOT a Raspberry Pi. Timings shown there are
not Pi timings. For the "on Raspberry Pi" requirement, run `streamlit run app.py` on the Pi
and use those numbers. State clearly in your submission which device produced which numbers.
pip install -r requirements.txt
pip install executorch
