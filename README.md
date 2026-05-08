# 👁️ Live People Counter — YOLOv8 + Streamlit

Real-time people detection dashboard using your webcam, YOLOv8, and Streamlit.

## Features
- Live webcam feed with bounding-box overlays
- Current / peak / total-events counters
- 60-frame history sparkline
- Event log (new detections)
- Model size selector (nano / small / medium)
- Adjustable confidence threshold

---

## Setup

### 1. Create a virtual environment (recommended)
```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
> First run downloads the selected YOLOv8 weights automatically (~6–52 MB).

### 3. Run the dashboard
```bash
streamlit run app.py
```
Open **http://localhost:8501** in your browser.

---

## Usage
1. Select a **model size** (Nano is fastest; Medium is most accurate).
2. Adjust the **confidence threshold** slider.
3. Click **▶ START** — your webcam opens and inference begins.
4. Click **■ STOP** to pause; **↺ RESET STATS** to clear counters.

## Notes
- Webcam must be accessible (grant browser/OS permissions if prompted).
- On macOS you may need `opencv-python` instead of `opencv-python-headless`.
- GPU acceleration (CUDA/MPS) is used automatically if available.
- Only the **person** class (COCO class 0) is detected; all other objects are ignored.
