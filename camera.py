import cv2
import numpy as np
import threading
import time
import requests

# Load YOLO model
path = 'final.mp4'
net = cv2.dnn.readNetFromDarknet('models/yolov4_tiny_pothole.cfg', 'models/yolov4_tiny_pothole_last.weights')
classes = ['pothole']

# URLs
RASPBERRY_PI_IP = "http://192.168.94.223:8000/beep"  # Beep server
MAP_SERVER_IP = "http://192.168.94.215:5050/add_pothole"  # Web map app

def send_alerts():
    """Send requests to Raspberry Pi and Map Server"""
    try:
        requests.get(RASPBERRY_PI_IP, timeout=0.2)
        print("[INFO] Beep sent to Pi")
    except Exception as e:
        print("[WARN] Failed to send beep:", e)

    try:
        requests.post(MAP_SERVER_IP, timeout=0.5)
        print("[INFO] Pothole sent to map server")
    except Exception as e:
        print("[WARN] Failed to log pothole on map:", e)

class VideoCamera(object):
    def __init__(self):
        self.video = cv2.VideoCapture(path)
        self.last_alert_time = 0
        self.alert_cooldown = 1  # seconds

    def __del__(self):
        self.video.release()

    def get_frame(self):
        ret, frame = self.video.read()
        if not ret:
            return b''

        try:
            start_time = time.time()
            frame = cv2.resize(frame, (800, 450), interpolation=cv2.INTER_AREA)
            ht, wt, _ = frame.shape

            blob = cv2.dnn.blobFromImage(frame, 1 / 255, (416, 416), (0, 0, 0), swapRB=True, crop=False)
            net.setInput(blob)
            outputs = net.forward(net.getUnconnectedOutLayersNames())

            boxes, confidences, cls_ids = [], [], []

            for output in outputs:
                for detection in output:
                    score = detection[5:]
                    clsid = np.argmax(score)
                    conf = score[clsid]
                    if conf > 0.25:
                        centerX, centerY = int(detection[0] * wt), int(detection[1] * ht)
                        w, h = int(detection[2] * wt), int(detection[3] * ht)
                        x, y = int(centerX - w / 2), int(centerY - h / 2)

                        boxes.append([x, y, w, h])
                        confidences.append(float(conf))
                        cls_ids.append(clsid)

            indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.25, 0.2)
            font = cv2.FONT_HERSHEY_COMPLEX_SMALL

            pothole_detected = False

            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                area = w * h // 400
                label = str(classes[cls_ids[i]])

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), 1)
                cv2.putText(frame, label, (x, y - 5), font, 0.6, (255, 255, 255), 1)
                cv2.putText(frame, f"area: {area} sq.ft", (x, y + 15), font, 0.5, (255, 255, 255), 1)

                if label == 'pothole':
                    pothole_detected = True

            if pothole_detected and area >= 5:
                now = time.time()
                if now - self.last_alert_time > self.alert_cooldown:
                    threading.Thread(target=send_alerts, daemon=True).start()
                    self.last_alert_time = now

            fps = int(1 / (time.time() - start_time))
            cv2.putText(frame, f'FPS: {fps}', (24, 30), font, 1.2, (55, 255, 255), 2)

            ret, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes()

        except Exception as e:
            print("[ERROR] Frame processing failed:", e)
            ret, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes()
