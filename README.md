# Face Recognition System

This project implements a face detection and recognition system using Haar Cascade Classifier and LBPH Face Recognizer.  
The code runs in a local environment, and real-time testing is done using a webcam.

---

## How to Run the Code

### 1. Install Required Packages
Make sure you have installed the following Python libraries:

```bash
pip install opencv-contrib-python numpy matplotlib
```

### 2. Prepare the Dataset
- All face images must be placed inside the `images/` folder.
- Each person should have their own subfolder with at least 10 face images.
- Images must be properly cropped and resized to 128x128 pixels, If the image hasn't cropped and resized, run:

```bash
python crop_faces.py
```

- This will automatically crop & resize for every person files.

### 3. Train the Face Recognition Model
Run the following command:

```bash
python main.py
```

- This will train the model and generate two files:
  - `face_model.yml` ➔ the trained model.
  - `label_map.json` ➔ mapping from label IDs to person names.

### 4. Start Real-Time Face Recognition
After training, run:

```bash
python recognize_webcam.py
```

- The webcam will open and detect faces in real-time.
- Recognized faces will be labeled with names and confidence scores.
- Press **q** to exit the webcam window.

---

## Example of Real-Time Recognition

Here is an example screenshot of the system detecting faces through the webcam:

![Webcam recognition example](webcam_demo_result/Screenshot_1.jpg)  
![Webcam recognition example](webcam_demo_result/Screenshot_2.jpg)




