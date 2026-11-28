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

<p align="center">
  <img src="assets/architecture.svg" alt="CivicSense Stream Client pure-Rust Candle pipeline architecture" width="960"/>
</p>

### Technical Stack

<table width="100%">
  <thead>
    <tr>
      <th width="26%" align="left">Pipeline Stage</th>
      <th width="74%" align="left">Implementation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="https://img.shields.io/badge/1_·_Stream_Ingestion-1D4ED8?style=flat-square" alt="Stream Ingestion"/></td>
      <td><code>reqwest</code> + <code>tokio</code> + <code>futures-util</code> async MJPEG byte stream</td>
    </tr>
    <tr>
      <td><img src="https://img.shields.io/badge/2_·_Neural_Inference-6D28D9?style=flat-square" alt="Neural Inference"/></td>
      <td><code>candle-transformers</code> YOLOv8n (<code>safetensors</code> weights, pure Rust)</td>
    </tr>
    <tr>
      <td><img src="https://img.shields.io/badge/3_·_Post--Processing-B45309?style=flat-square" alt="Post-Processing"/></td>
      <td>Confidence thresholding + IoU non-maximum suppression (80 COCO classes)</td>
    </tr>
    <tr>
      <td><img src="https://img.shields.io/badge/4_·_Visualization-0E7490?style=flat-square" alt="Visualization"/></td>
      <td>Bounding-box and label rendering via <code>imageproc</code></td>
    </tr>
    <tr>
      <td><img src="https://img.shields.io/badge/5_·_Output-047857?style=flat-square" alt="Output"/></td>
      <td>Annotated JPEG frames written continuously to <code>output/</code></td>
    </tr>
  </tbody>
</table>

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
