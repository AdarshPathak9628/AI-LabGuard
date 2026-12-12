import time
import cv2
from ultralytics import YOLO

model = YOLO('lab_best.pt')
print('Classes:', model.names)

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError('Camera did not open. Try VideoCapture(1)')

prev = time.time()
while True:
    ok, frame = cam.read()
    if not ok:
        break
    result = model.predict(frame, conf=0.35, imgsz=640, verbose=False)[0]
    out = result.plot()
    now = time.time()
    fps = 1 / max(now - prev, 0.001)
    prev = now
    cv2.putText(out, 'FPS: ' + str(round(fps, 1)), (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow('AI LabGuard', out)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()