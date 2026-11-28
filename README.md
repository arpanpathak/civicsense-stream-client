<div align="center">

# CivicSense Stream Client

**Pure-Rust async MJPEG stream consumer and YOLOv8n object detector powered by Hugging Face Candle.**

[![License: MIT](https://img.shields.io/badge/License-MIT-3da639?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.70+-000000?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![ML Framework](https://img.shields.io/badge/Candle-YOLOv8n-d97757?style=for-the-badge&logo=huggingface&logoColor=white)](https://github.com/huggingface/candle)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-4c566a?style=for-the-badge&logo=linux&logoColor=white)](#requirements)
[![CivicSense](https://img.shields.io/badge/Ecosystem-CivicSense-14508c?style=for-the-badge&logo=github&logoColor=white)](https://github.com/arpanpathak/driving-civicsense-vision-model)

</div>

---

## Overview

**CivicSense Stream Client** is the perception consumer of the [CivicSense](https://github.com/arpanpathak/driving-civicsense-vision-model) distributed edge stack. It connects to a live HTTP `multipart/x-mixed-replace` MJPEG stream published by [`civicsense-pi-stream`](https://github.com/arpanpathak/civicsense-pi-stream), decodes incoming JPEG frames incrementally, executes **YOLOv8n** object detection natively in Rust via **Hugging Face Candle**, applies non-maximum suppression (NMS), renders class-labeled bounding boxes, and persists annotated frames locally.

The entire pipeline compiles into a single native binary with **no Python runtime, no OpenCV dependency, and no external ONNX Runtime shared libraries**.

---

## Architecture

```text
Pi Zero 2 W (civicsense-pi-stream)            Edge Node / Workstation (this client)
┌──────────────────────────────┐              ┌────────────────────────────────────┐
│  Arducam IMX335 CSI Sensor   │   HTTP       │  reqwest + tokio async stream      │
│  rpicam-vid (MJPEG stdout)   │ ───────────► │  Incremental JPEG frame demuxer    │
│  multipart/x-mixed-replace   │   MJPEG      │  YOLOv8n inference (Candle)        │
└──────────────────────────────┘              │  Non-maximum suppression (COCO 80) │
                                              │  Bounding-box overlay (imageproc)  │
                                              │  Local frame export (output/)      │
                                              └────────────────────────────────────┘
```

### Technical Stack

| Stage | Implementation |
| :--- | :--- |
| **Stream Ingestion** | `reqwest` + `tokio` + `futures-util` async byte stream |
| **Neural Inference** | `candle-transformers` YOLOv8n (`safetensors` weights, pure Rust) |
| **Post-Processing** | Confidence thresholding + IoU non-maximum suppression (80 COCO classes) |
| **Visualization** | Bounding-box and label rendering via `imageproc` |
| **Output** | Annotated JPEG frames written to `output/` |

---

## Requirements

- **OS:** Linux or macOS (`x86_64` or `aarch64`)
- **Toolchain:** Stable Rust (`1.70+`)
- **Model Weights:** YOLOv8n checkpoint in **`.safetensors`** format (not `.onnx`), placed at `models/yolov8n.safetensors`

---

## Setup & Usage

1. **Clone the repository:**

   ```bash
   git clone https://github.com/arpanpathak/civicsense-stream-client.git
   cd civicsense-stream-client
   ```

2. **Provision YOLOv8n safetensors weights:**

   Weights are not bundled in Git. Obtain a Candle-compatible YOLOv8n `.safetensors` checkpoint from the Candle model hub or export one from Ultralytics, and save it to:

   ```text
   models/yolov8n.safetensors
   ```

3. **Configure the MJPEG stream endpoint:**

   Point the stream URL in `src/main.rs` at your running `civicsense-pi-stream` host (default: `http://192.168.0.43:8000`).

4. **Compile and run:**

   ```bash
   cargo build --release
   ./target/release/pistream_client
   ```

   Annotated frames are written continuously to `output/`.

---

## Credits & License

- [Hugging Face Candle](https://github.com/huggingface/candle) for the pure-Rust tensor and inference framework.
- Ultralytics for the YOLOv8 architecture.
- [`civicsense-pi-stream`](https://github.com/arpanpathak/civicsense-pi-stream) for the companion Raspberry Pi capture daemon.

Licensed under the **MIT License** ([`LICENSE`](LICENSE)). YOLOv8 model weights are downloaded separately and remain subject to their upstream license.
