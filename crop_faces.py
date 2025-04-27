import cv2
import os

input_folder = "images/Garzetta"        # initial images (from the original dataset)
output_folder = "images/Garzetta_Aleyda" # cropped faces + colored images
face_size = (128, 128)                 # final size

# Haar Cascade 
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# make sure output folder exists 
os.makedirs(output_folder, exist_ok=True)

# process all images in the folder
for filename in os.listdir(input_folder):
    if filename.lower().endswith(".jpg"):
        path = os.path.join(input_folder, filename)
        image = cv2.imread(path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            print(f"❌ No face found in {filename}")
            continue

        # get the largest face (most prominent one)
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_crop = image[y:y+h, x:x+w]   # crop from original colored image
        face_resized = cv2.resize(face_crop, face_size)

        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, face_resized)
        print(f"✅ Cropped and saved: {output_path}")

