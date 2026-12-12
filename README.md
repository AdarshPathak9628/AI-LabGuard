\# AI LabGuard



AI-based laboratory safety monitoring. It detects goggles, gloves and a lab coat from a camera feed, checks safety rules over the last 10 frames, and sends alerts to a phone (ntfy) and to a virtual ESP32 (MQTT, Wokwi).



\## Tech stack

Python, YOLO26 (Ultralytics), OpenCV, FastAPI, Google Colab, Roboflow, MQTT, ntfy, Wokwi



\## How it works

Camera -> OpenCV (CLAHE) -> YOLO26 (person and PPE) -> rule engine (last 10 frames) -> status SAFE / WARNING / HIGH RISK -> laptop screen, phone alert, Wokwi LED and buzzer



\## Results

mAP50 0.910, precision 0.889, recall 0.841 on the dataset test split (264 images). A real lab may give lower numbers.



\## Files

\- app.py: main program (camera, AI, rules, alerts, web pages)

\- webcam\_test.py: quick camera and model test

\- lab\_best.pt: trained model

\- wokwi/main.py: MicroPython code for the virtual ESP32

\- colab/train\_cells.txt: training cells for Google Colab



\## Run

pip install -r requirements.txt

set TOPIC=labguard\_yourname\_1234

set CAMERA\_SOURCE=0

uvicorn app:app --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000/view



Use the same topic in the ntfy phone app and in wokwi/main.py.



\## Dataset

Roboflow Universe "final Computer Vision Dataset" (CC BY 4.0): https://universe.roboflow.com/-3yfny/final-dueuy



\## Limits

Educational prototype, not a certified safety system.

