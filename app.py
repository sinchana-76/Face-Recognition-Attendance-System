from flask import Flask, render_template, Response
import cv2
import os
import csv
from datetime import datetime

app = Flask(__name__)

# ---------------- LOAD FACE RECOGNITION MODEL ----------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- RECREATE LABEL MAP ----------------
label_map = {}
label_id = 0
dataset_path = "dataset"

for user in os.listdir(dataset_path):
    label_map[label_id] = user
    label_id += 1

# ---------------- CAMERA ----------------
import time
camera = cv2.VideoCapture(0)
time.sleep(2)
if not camera.isOpened():
    print("Camera not detected")
else:
    print("Camera started successfully")

def mark_attendance(name):
    with open("attendance.csv", "a+", newline="") as f:
        f.seek(0)
        lines = f.readlines()
        today = datetime.now().strftime("%Y-%m-%d")

        # Check if already marked today
        for line in lines:
            if name in line and today in line:
                return

        writer = csv.writer(f)
        time_now = datetime.now().strftime("%H:%M:%S")
        writer.writerow([name, today, time_now])
def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])

            if confidence < 80:
                name = label_map.get(id_, "Unknown")
                mark_attendance(name)
            else:
                name = "Unknown"

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ---------------- ROUTES ----------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(host="127.0.0.1",port=5000,debug=True)