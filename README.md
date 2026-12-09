# Edge Traffic Detector

A Raspberry Pi and ExecuTorch proof of concept for detecting and counting:

- Car
- Bike
- Bus
- Truck
- Traffic signal

The Streamlit application accepts 10-20 sample images or one short video,
draws named bounding boxes, reports category counts, saves sample outputs,
and measures inference latency and approximate throughput.

## Societal use

Local traffic counting can help communities study congestion, road use,
junction safety and public infrastructure without continuously sending
video to cloud servers. Only anonymous category counts need to be retained.

## Hardware

- Raspberry Pi 4 or Raspberry Pi 5
- 64-bit Raspberry Pi OS
- At least 4 GB RAM recommended
- Active cooling recommended for repeated inference

## Raspberry Pi installation

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip ffmpeg libgl1 libglib2.0-0

git clone https://github.com/YOUR_USERNAME/edge-traffic-detector.git
cd edge-traffic-detector

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install executorch
