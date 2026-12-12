import os, time, csv, threading
from collections import deque
from datetime import datetime
import cv2
import numpy as np
import requests
import paho.mqtt.publish as publish
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, Response
from ultralytics import YOLO

MODEL_PATH = os.environ.get('MODEL_PATH', 'lab_best.pt')
TOPIC = os.environ.get('TOPIC', 'labguard-CHANGE-THIS-4821')   
ACCESS_KEY = os.environ.get('ACCESS_KEY', 'change-me-123')     
CAMERA_SOURCE = os.environ.get('CAMERA_SOURCE', '0')           
PROFILE = os.environ.get('PROFILE', 'chemistry')
IMGSZ = int(os.environ.get('IMGSZ', '480'))                    
CLAHE = os.environ.get('CLAHE', '1') == '1'                    
ZONE = tuple(map(float, os.environ['ZONE'].split(','))) if os.environ.get('ZONE') else None  
PROFILES = {
    'chemistry': ['goggles', 'gloves', 'lab_coat'],
    'healthcare': ['mask', 'gloves', 'coverall'],
}
REQUIRED = PROFILES[PROFILE]
HIGH_ITEMS = {'goggles', 'mask'}   
COOLDOWN = 30                      

ppe_model = YOLO(MODEL_PATH)
person_model = YOLO('yolo26n.pt')
print('PPE classes:', ppe_model.names)
names_lower = [n.lower() for n in ppe_model.names.values()]
for r in REQUIRED:
    if r not in names_lower:
        print('WARNING: required item not in model classes:', r)

app = FastAPI()
lock = threading.Lock()
history = deque(maxlen=10)
state = {'status': 'SAFE', 'reason': 'Starting', 'violations': 0, 'last_alert': 'None',
         'fps': 0, 'source': 'laptop' if CAMERA_SOURCE.isdigit() else 'phone'}
STATUS_NUM = {'SAFE': 0, 'WARNING': 1, 'HIGH RISK': 2}
latest_jpg = None
last_violation = 0.0
last_push = 0.0
last_status = None


def send_status(status_num, buzzer, violations, last_alert):
    def run():
        try:
            publish.multiple([
                {'topic': TOPIC + '/status', 'payload': str(status_num), 'retain': True},
                {'topic': TOPIC + '/buzzer', 'payload': str(buzzer), 'retain': True},
                {'topic': TOPIC + '/info', 'payload': str(violations) + ' | ' + str(last_alert), 'retain': True},
            ], hostname='broker.hivemq.com', port=1883)
        except Exception as e:
            print('MQTT error:', e)
    threading.Thread(target=run, daemon=True).start()


def send_alert(text):
    def run():
        try:
            requests.post('https://ntfy.sh/' + TOPIC, data=text.encode('utf-8'),
                          headers={'Title': 'AI LabGuard alert'}, timeout=5)
        except Exception as e:
            print('ntfy error:', e)
    threading.Thread(target=run, daemon=True).start()


def log_event(status, reason):
    os.makedirs('logs', exist_ok=True)
    new = not os.path.exists('logs/events.csv')
    with open('logs/events.csv', 'a', newline='') as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(['time', 'source', 'status', 'reason'])
        wr.writerow([datetime.now().isoformat(timespec='seconds'), state['source'], status, reason])


def enhance(img):
    if not CLAHE:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def process(img):
    global latest_jpg, last_violation, last_push, last_status
    h, w = img.shape[:2]
    with lock:
        t0 = time.time()
        det = enhance(img)
        pr = person_model.predict(det, classes=[0], conf=0.4, imgsz=IMGSZ, verbose=False)[0]
        persons = [list(map(int, bx.xyxy[0].tolist())) for bx in pr.boxes]
        dr = ppe_model.predict(det, conf=0.35, imgsz=IMGSZ, verbose=False)[0]
        items = [(ppe_model.names[int(bx.cls)].lower(), list(map(int, bx.xyxy[0].tolist())))
                 for bx in dr.boxes]

        missing, in_zone = set(), False
        for x1, y1, x2, y2 in persons:
            found = set()
            for name, (a, b, c, d) in items:
                if x1 <= (a + c) / 2 <= x2 and y1 <= (b + d) / 2 <= y2:
                    found.add(name)
            missing |= set(REQUIRED) - found
            if ZONE and ZONE[0] <= (x1 + x2) / 2 / w <= ZONE[2] and ZONE[1] <= y2 / h <= ZONE[3]:
                in_zone = True

        if persons:
            history.append(missing)
        else:
            history.clear()
        n = len(history)
        cnt = {r: sum(1 for m in history if r in m) for r in REQUIRED}
        confirmed = [r for r in REQUIRED if n >= 6 and cnt[r] >= 0.8 * n]
        unsure = [r for r in REQUIRED if r not in confirmed and n >= 3 and cnt[r] >= 0.3 * n]

        if in_zone:
            status, reason = 'HIGH RISK', 'Person inside restricted zone'
        elif set(confirmed) & HIGH_ITEMS:
            status, reason = 'HIGH RISK', 'Missing: ' + ', '.join(confirmed)
        elif confirmed or unsure:
            status, reason = 'WARNING', 'Not verified: ' + ', '.join(confirmed + unsure) + ' - check manually'
        elif persons:
            status, reason = 'SAFE', 'All required PPE seen'
        else:
            status, reason = 'SAFE', 'No person in view'

        now = time.time()
        if (in_zone or confirmed) and now - last_violation > COOLDOWN:
            last_violation = now
            state['violations'] += 1
            state['last_alert'] = datetime.now().strftime('%H:%M:%S') + ' ' + reason
            log_event(status, reason)
            send_alert(status + ': ' + reason)

        state.update(status=status, reason=reason,
                     fps=round(1 / max(time.time() - t0, 0.001), 1))

        if status != last_status or now - last_push > 10:
            last_status, last_push = status, now
            send_status(STATUS_NUM[status], 1 if status == 'HIGH RISK' else 0,
                        state['violations'], state['last_alert'])

        # ---- draw ----
        for x1, y1, x2, y2 in persons:
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 0), 2)
        for name, (a, b, c, d) in items:
            cv2.rectangle(img, (a, b), (c, d), (0, 200, 0), 2)
            cv2.putText(img, name, (a, max(b - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
        if ZONE:
            cv2.rectangle(img, (int(ZONE[0] * w), int(ZONE[1] * h)),
                          (int(ZONE[2] * w), int(ZONE[3] * h)), (0, 0, 255), 1)
        color = {'SAFE': (0, 160, 0), 'WARNING': (0, 165, 255), 'HIGH RISK': (0, 0, 255)}[status]
        cv2.rectangle(img, (0, 0), (w, 34), color, -1)
        cv2.putText(img, status + ': ' + reason, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        latest_jpg = cv2.imencode('.jpg', img)[1].tobytes()


CAMERA_HTML = '''<html><body style=margin:0;background:#111;color:#fff;font-family:sans-serif>
<h3 style=padding:8px>LabGuard phone camera</h3>
<video id=v autoplay playsinline muted style=width:100%></video>
<canvas id=c width=640 height=480 hidden></canvas>
<p id=s style=padding:8px>Starting...</p>
<script>
const key = new URLSearchParams(location.search).get(`key`);
let busy = false;
navigator.mediaDevices.getUserMedia({video:{facingMode:`environment`}, audio:false})
  .then(st => { v.srcObject = st; setInterval(send, 400); })
  .catch(e => s.textContent = `Camera error: ` + e);
function send() {
  if (busy || !v.videoWidth) return;
  busy = true;
  c.getContext(`2d`).drawImage(v, 0, 0, 640, 480);
  c.toBlob(b => fetch(`/frame?key=` + key, {method:`POST`, body:b})
    .then(r => r.json()).then(j => s.textContent = j.status + ` - ` + j.reason)
    .catch(e => s.textContent = `Send error`).finally(() => busy = false), `image/jpeg`, 0.7);
}
</script></body></html>'''

VIEW_HTML = '''<html><body style=background:#111;color:#fff;font-family:sans-serif;text-align:center>
<h2>AI LabGuard - Live Output</h2><img id=i style=max-width:95%><p id=t></p>
<script>
setInterval(() => { i.src = `/latest.jpg?t=` + Date.now(); }, 300);
setInterval(() => fetch(`/status`).then(r => r.json()).then(j => {
  t.textContent = j.status + ` | ` + j.reason + ` | Violations: ` + j.violations + ` | Last alert: ` + j.last_alert + ` | Speed: ` + j.fps + ` FPS`;
}), 1000);
</script></body></html>'''


@app.get('/camera', response_class=HTMLResponse)
def camera_page():
    return CAMERA_HTML


@app.get('/view', response_class=HTMLResponse)
def view_page():
    return VIEW_HTML


@app.get('/status')
def get_status():
    return state


@app.get('/latest.jpg')
def latest():
    if latest_jpg is None:
        raise HTTPException(404, 'No frame yet')
    return Response(content=latest_jpg, media_type='image/jpeg')


@app.post('/frame')
async def frame(request: Request, key: str = ''):
    if key != ACCESS_KEY:
        raise HTTPException(403, 'Wrong key')
    data = await request.body()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, 'Bad image')
    process(img)
    return state


def camera_loop(src):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        print('Cannot open camera:', src)
        return
    while True:
        ok, img = cap.read()
        if not ok:
            time.sleep(0.5)
            continue
        process(img)


@app.on_event('startup')
def start():
    if CAMERA_SOURCE != 'phone':
        threading.Thread(target=camera_loop, args=(CAMERA_SOURCE,), daemon=True).start()
