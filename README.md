# 👁️ Live People Counter

> Real-time people detection & tracking via YOLOv8 + ByteTrack, streamed live through a Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?style=flat-square&logo=streamlit)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFAA?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

- **Live webcam feed** streamed via a built-in MJPEG server — zero flicker on start/stop
- **YOLOv8 person detection** with three selectable model sizes (Nano / Small / Medium)
- **ByteTrack multi-object tracking** — each person gets a persistent ID across frames
- **Real-time stats** — current count, peak count, total unique individuals, live FPS
- **CSS sparkline** history chart — no Vega-Lite, no layout flash
- **Event log** — timestamped entries whenever new individuals enter the frame
- **CUDA acceleration** — auto-detected; falls back to CPU gracefully
- **Dark cyberpunk UI** — JetBrains Mono + Space Grotesk, teal/amber accent palette

---

## 🖥️ Demo

```
┌─────────────────────────────┬─────────────────────────────┐
│                             │  ● LIVE                     │
│   [ MJPEG webcam feed ]     │  CURRENT COUNT   3  ppl     │
│                             │  PEAK COUNT      5  ppl     │
│   PEOPLE: 3                 │  TOTAL DETECTED  9  evt     │
│   FPS 28.4   14:32:01       │  FPS            28.4        │
│                             │  ▁▃▅▄▆▅▃▅▆▇ (sparkline)    │
│                             │  [ ▶ START ] [ ■ STOP ]     │
└─────────────────────────────┴─────────────────────────────┘
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- A connected webcam
- *(Optional)* CUDA-compatible GPU for faster inference

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/live-people-counter.git
cd live-people-counter

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## 📦 Requirements

```txt
streamlit>=1.30.0
ultralytics>=8.0.0
opencv-python>=4.8.0
torch>=2.0.0
numpy>=1.24.0
```

> **Note:** For GPU support install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.

---

## 🎛️ Usage

| Control | Description |
|---|---|
| **Model** | Choose between Nano (fastest), Small (balanced), or Medium (most accurate) |
| **Confidence threshold** | Slider from 0.10 → 0.90; lower = more detections, higher = fewer false positives |
| **▶ START** | Opens webcam, loads model, begins inference |
| **■ STOP** | Gracefully stops inference and restores the no-signal frame |
| **↺ RESET STATS** | Clears count history, peak, total, and event log |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────┐
│  Streamlit UI  (main thread)                 │
│  @st.fragment — auto-reruns every 1 second   │
├──────────────────────────────────────────────┤
│  MJPEG HTTP Server  (daemon thread)          │
│  Event-driven — blocks on Condition.wait_for │
├──────────────────────────────────────────────┤
│  Inference Thread  (YOLOv8 + ByteTrack)      │
│  Draws boxes, encodes JPEG, publishes frame  │
├──────────────────────────────────────────────┤
│  Capture Thread  (OpenCV webcam reader)      │
│  Drop-oldest queue — always freshest frame   │
└──────────────────────────────────────────────┘
```

All threads share a `threading.Condition`-guarded global state that survives Streamlit reruns via `@st.cache_resource`.

---

## ⚡ Performance Design

| Challenge | Solution |
|---|---|
| Video flicker on rerun | Constant HTML `<img>` string — React never diffs it as changed |
| CPU waste | `Condition.wait_for()` instead of `time.sleep()` polling |
| Stale frames reaching YOLO | Drop-oldest `maxsize=1` queue |
| Full-page rerender on button press | `@st.fragment` scopes reruns to the panel only |
| Drifting FPS | Sliding window over last 30 frame timestamps |
| Slow first CUDA frame | Warmup inference with a dummy tensor on model load |
| Chart layout flash | Pure-CSS sparkline replaces `st.bar_chart` |

---

## 📁 Project Structure

```
live-people-counter/
├── app.py              # Main application (single-file)
├── requirements.txt    # Python dependencies
├── bytetrack.yaml      # ByteTrack tracker config (auto-downloaded by ultralytics)
└── README.md
```

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
