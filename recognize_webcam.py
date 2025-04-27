import cv2
import json
import os

HAAR_CASCADE_PATH = "haarcascade_frontalface_default.xml"
MODEL_PATH = "face_model.yml"
LABELS_PATH = "label_map.json"
FACE_SIZE = (128, 128)  # resize size for prediction
CONFIDENCE_THRESHOLD = 90  

# load Haar Cascade
if not os.path.exists(HAAR_CASCADE_PATH):
    raise FileNotFoundError(f"Haar Cascade not found at {HAAR_CASCADE_PATH}")
face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

# load Recognizer model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)
print("[DEBUG] Model loaded from:", MODEL_PATH)

# load label dictionary (id => name) 
with open(LABELS_PATH, "r") as f:
    labels = json.load(f)
labels = {int(k): v for k, v in labels.items()}

# start webcam
cap = cv2.VideoCapture(0)
print("[INFO] Starting webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)   

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]

        # resize ROI to match training size 
        roi_gray_resized = cv2.resize(roi_gray, FACE_SIZE)

        id_, confidence = recognizer.predict(roi_gray_resized)

        name = labels.get(id_, "Unknown")
        color = (0, 255, 0) if confidence < CONFIDENCE_THRESHOLD else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{name} ({round(confidence, 1)})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
