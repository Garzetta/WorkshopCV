import cv2
import os
import numpy as np
import json

input_folder = "images"   # cropped faces images
model_save_path = "face_model.yml"
label_map_path = "label_map.json"
face_size = (128, 128)

# prepare training data
images = []
labels = []
label_dict = {}
current_label = 0

for person_name in os.listdir(input_folder):
    person_path = os.path.join(input_folder, person_name)

    if not os.path.isdir(person_path):
        continue

    print(f"[INFO] Processing: {person_name}")
    label_dict[current_label] = person_name

    for filename in os.listdir(person_path):
        if filename.lower().endswith(".jpg"):
            img_path = os.path.join(person_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, face_size)

            images.append(img)
            labels.append(current_label)

    current_label += 1

images = np.array(images)
labels = np.array(labels)

# train Eigenface recognizer
print("[INFO] Training model...")
model = cv2.face.LBPHFaceRecognizer_create()
model.train(images, labels)
model.save(model_save_path)

# save label mapping
with open(label_map_path, "w") as f:
    json.dump(label_dict, f)

print("✅ Training complete! Model & labels saved.")
