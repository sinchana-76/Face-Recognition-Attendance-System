import cv2
import numpy as np
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
faces = []
labels = []
label_map = {}
label_id = 0

dataset_path = "dataset"

for user in os.listdir(dataset_path):
    label_map[label_id] = user
    user_path = os.path.join(dataset_path, user)

    for img in os.listdir(user_path):
        img_path = os.path.join(user_path, img)
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        faces.append(gray)
        labels.append(label_id)

    label_id += 1

recognizer.train(faces, np.array(labels))
recognizer.save("trainer.yml")