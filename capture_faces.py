import cv2
import os

# 🔹 Ask name from user (compiler input)
user_name = input("Enter your name: ").strip()

# Create dataset folder if not exists
dataset_path = "dataset"
user_path = os.path.join(dataset_path, user_name)
os.makedirs(user_path, exist_ok=True)

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Start webcam
cam = cv2.VideoCapture(0)

count = 0
print("[INFO] Look at the camera... Capturing faces")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1

        # Save face image
        img_name = f"{count}.jpg"
        cv2.imwrite(os.path.join(user_path, img_name),
                    gray[y:y+h, x:x+w])

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Image {count}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Register Face", frame)

    # Stop after 30 images or ESC key
    if cv2.waitKey(1) == 27 or count >= 30:
        break

print("[INFO] Face registration completed")

cam.release()
cv2.destroyAllWindows()