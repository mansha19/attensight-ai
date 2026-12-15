# AttenSight AI - Monitor System
# AttenSight AI – Student Attentiveness Monitoring System

## Overview

AttenSight AI is a Computer Vision and Deep Learning application that monitors visual eye activity through a webcam to identify possible signs of drowsiness.

It uses OpenCV for face detection and image preprocessing, and a Convolutional Neural Network (CNN) to classify eye images as open or closed. A Streamlit dashboard displays live predictions, attention indicators, drowsiness alerts and session analytics.

## How It Works

1. **Capture:** Obtain video frames through a webcam or browser camera.
2. **Face Detection:** Use OpenCV Haar Cascade to locate faces.
3. **Eye Extraction:** Estimate eye positions and extract two eye regions per detected face.
4. **Preprocessing:** Convert to grayscale, resize to 64 × 64, apply Gaussian Blur and histogram equalization, and normalize pixel values.
5. **Classification:** Pass each eye image through a trained CNN to predict open or closed.
6. **Temporal Analysis:** Combine both eye predictions and track prolonged eye closure.
7. **Visualization:** Display student status, possible drowsiness alerts, attention indicators and session graphs.

## Deep Learning Architecture

The CNN is trained using the MRL Eye Dataset, containing approximately 85,000 eye images.

**Architecture:**

- Input: 64 × 64 × 1 grayscale image
- RandomFlip, RandomRotation, RandomZoom, RandomContrast and GaussianNoise
- Conv2D (16 filters, 3 × 3) + ReLU
- MaxPooling2D (2 × 2)
- Conv2D (32 filters, 3 × 3) + ReLU
- MaxPooling2D (2 × 2)
- Flatten
- Dense (64 neurons, ReLU)
- Dropout (0.3)
- Dense (1 neuron, Sigmoid)

**Output:** A probability between 0 and 1. Values above 0.5 indicate an open eye; otherwise, the eye is classified as closed.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and processing |
| TensorFlow / Keras | CNN training |
| OpenCV | Image processing and face detection |
| NumPy | Numerical operations and model inference |
| Pandas | Session analytics |
| Streamlit | Interactive dashboard |
| HTML / JavaScript | Browser webcam integration |
| CSS | Dashboard styling |
| Matplotlib | Training visualizations |

## Project Structure

- `student_attentiveness.ipynb` – Dataset processing, CNN training, evaluation and model export.
- `app.py` – Main application, CNN inference, face tracking, calibration and analytics.
- `eye_weights.npz` – Exported CNN parameters for NumPy-based inference.
- `eye_model.keras` – Saved Keras model.
- `haarcascade_frontalface_alt2.xml` – Face detection classifier.
- `webcam_component/index.html` – Browser camera component.
- `style.css` – Dashboard styling.
- `requirements.txt` – Application dependencies.
- `.streamlit/config.toml` – Streamlit theme configuration.
- `PRESENTATION.md` – Project demonstration and presentation notes.

## Run Locally

Install application dependencies:

```bash
pip install -r requirements.txt
```
student_attentiveness/
├── mrlEyes_2018_01/                 <- dataset
├── student_attentiveness.ipynb      <- training + testing
├── app.py                           <- Streamlit web app
├── haarcascade_frontalface_alt2.xml <- face finder file (keep it next to app.py)
├── style.css                        <- the design and animations (keep it next to app.py)
├── webcam_component/index.html      <- the browser camera used online (keep this folder!)
├── requirements.txt                 <- packages for the web app
├── .streamlit/config.toml           <- dark theme (copy this hidden folder too)
├── requirements.txt
├── eye_model.keras                  <- created by the notebook (step 8)
├── eye_weights.npz                  <- created by the notebook (step 8), used by the app
├── my_photos/                       <- created by the app (Calibrate tab)
└── my_head.npz                      <- created by the app (Calibrate tab)

For model training, also install the notebook dependencies:

```bash
pip install tensorflow scikit-learn matplotlib jupyter
```

Download and extract the MRL Eye Dataset into the project directory, then run the notebook to train and export the model.

Start the application:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser and allow webcam access when requested.

The deployed application can use NumPy-based inference without loading TensorFlow.

## Key Features

| Tab | What it does |
|---|---|
| **Live webcam** | Live video with a LIVE badge, animated attention ring, warning banner, one card per student, fps / light / faces / alerts |
| **Webcam photo** | Click **Take photo**: one webcam photo, with a result card for every face |
| **Upload photo** | Upload a face photo (or a single eye image like the dataset) |
| **Calibrate** | Collect your eye photos (3-2-1 countdown and progress bar) and train the last layer on them |

### Using the live webcam
1. Switch on **Start webcam**. Every face gets a box and two small eye boxes.
   Green = open, red = closed, **DROWSY** = closed longer than the sidebar time.
2. The **attention ring** shows the % of time students had open eyes in the last 60 seconds.
3. The banner turns red and pulses when a student looks drowsy.
4. The **Light** box tells you if the room is too dark or too bright.
5. Switch it off to stop. A **Session summary** appears: duration, average attention, number of drowsy
   alerts, students seen, an area graph, a table of the alerts and a CSV download.

How it stays steady:
- Results are smoothed over a few frames, so the label does not flicker.
- A face must be seen several times before it counts, so random false faces are ignored.
- Each student is followed from frame to frame, so "Student 1" stays Student 1.

For best results: good light in front of you (not behind), face the camera, keep your face about
an arm's length away, and keep eyes visible (no hair or glare on glasses).

This works when you run the app on your own computer, because it opens that computer's webcam.

### Making it match your camera (Calibrate tab)
The dataset is infrared eye photos, so a normal webcam looks different. Fix it in 2 minutes:
1. Choose **open**, click **Start collecting**, look at the camera.
2. Choose **closed**, click **Start collecting**, keep your eyes closed.
3. Click **Train on my photos**, then reload the page. "Calibration is ON" appears.
4. Use **Reset calibration** to go back to the original model.

Collect in different light (day, lamp) for better results. You can also run the notebook again:
step 4b adds everything in `my_photos` to the training data.

## What is inside the model (for your report)
1. Eye image → grayscale → 64 x 64 → light blur (removes noise) → equalize (fixes brightness and contrast).
2. Training adds random flip, rotation, zoom, contrast and noise, so the model copes with different cameras.
3. CNN: 2 x (Conv2D + MaxPooling) → Flatten → Dense → Dropout → Dense (sigmoid).
4. Test people are never used for training, so the test score is honest.

Results from my test runs (yours will differ a little):
- Held-out people, dataset images: about 90 to 95%.
- Simulated "other camera" images (darker, blurred, noisy, shifted): about 83% with this version
  against about 65% for a model without equalization and augmentation. This is a simulation,
  not a real webcam test.

## Deploy on Render (online)

The camera runs **in the visitor's browser**, so it works online. (The "Server webcam" only exists on your own PC.)

1. Push the project to GitHub (see "Dataset and GitHub" below). Make sure these are in the repository:
   `app.py`, `style.css`, `eye_weights.npz` (your own file, made by the notebook), `haarcascade_frontalface_alt2.xml`,
   the folder `webcam_component`, the folder `.streamlit`, `requirements.txt` and `render.yaml`.
2. On render.com choose **New + → Web Service**, connect the repository and use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - Environment variable: `PYTHON_VERSION` = `3.12.8`
   (Or choose **New + → Blueprint**. Render then reads `render.yaml` and fills this in for you.)
3. Open the Render link. Click **Start webcam** and press **Allow** when the browser asks for the camera.
   The link starts with `https`, which browsers need for camera access.

What works online:
- Live webcam, drowsy alerts, attention ring, session summary and CSV, Webcam photo, Upload photo.
- **Calibrate is switched off online**, because every visitor would share the same server folder
  (and photos of people must not be stored there). Calibrate on your own PC if you want.

Speed: online the app processes about 1 picture per second (more on a paid Render plan, or on your own PC).
That is enough for drowsiness (seconds), but too slow to see single blinks.
On Render's free plan the app sleeps when nobody uses it and takes about a minute to wake up.
Pictures are processed in memory and are not saved.

## Dataset and GitHub

The dataset (about 85,000 images) is too big for GitHub, so it is **not** uploaded.
The `.gitignore` file keeps it, your personal `my_photos` folder and other clutter out of the repository.

To use the project after cloning it:
1. Download the **MRL Eye Dataset** (official page: `mrl.cs.vsb.cz/eyedataset`, or a copy on Kaggle).
   Check its terms of use.
2. Unzip it so the folder `mrlEyes_2018_01` (with `s0001`, `s0002`, ...) sits next to the notebook.
3. Run the notebook, then start the app.

Small files that ARE uploaded: the notebook, `app.py`, `style.css`, the face finder xml,
and `eye_weights.npz` (about 1.6 MB), so the app can run without training.

## Troubleshooting

| Problem | Fix |
|---|---|
| `eye_weights.npz not found` or "old notebook" message | Run the new notebook (step 8) |
| Page stays on "Running ..." / loads very slowly | Close old browser tabs and old terminals running Streamlit (Ctrl + C), then start again from the project folder. Make sure `haarcascade_frontalface_alt2.xml` is next to `app.py`. The first start can take about 30 seconds while libraries load |
| Online: "The browser could not open the camera" | Click the lock icon next to the address, allow the camera, reload. Close other apps that use the camera |
| Online: upload gives a 403 error | Add `--server.enableXsrfProtection false` to the start command |
| Webcam does not start / "Could not open the webcam" | Only ONE program can use the camera at a time. Close Zoom / Teams and any browser tab with a camera icon or red dot on it. Then try again. The app tries cameras 0, 1 and 2 by itself. Windows: Settings → Privacy → Camera → allow desktop apps |
| "No face found" | More light in front of you, sit a bit closer, look at the camera |
| Open / closed is often wrong | Use the **Calibrate** tab |
| Page looks plain or light | Copy `style.css` and the hidden `.streamlit` folder next to `app.py`, then restart |
| Error about `st.toggle` | Update Streamlit: `pip install -U streamlit` (needs version 1.26 or newer) |
| Warning comes too early or too late | Change the slider (seconds) |
| MemoryError in the notebook | Lower `400` to `200` in step 2 |
| Slow with many faces | Fewer students in the frame |

## Limits (say them honestly)
- The model learned from infrared close-up photos, so normal webcams can be less accurate. Calibration helps.
- The face finder is a simple classic one (Haar). It can miss side faces, masks and very dark rooms.
- Closed eyes do not always mean inattentive (looking down at notes). That is why we need a few seconds.
- Monitoring students needs their permission (privacy). The app does not save video.
- This is a learning project, not a certified safety system.

  ## Contributors
- [Astha Pitambarwale](https://github.com/AsthaPitambarwale)
- [Mansha](https://github.com/mansha19)
- Live multi-face monitoring
- Open/closed eye classification
- Individual student tracking
- Configurable prolonged-closure alerts
- Rolling attention indicator
- Session summary and graphical analytics
- Webcam photo and image upload
- Personal webcam calibration through final-layer training
- CSV export of session measurements

## Model Adaptation

The original training images are infrared eye images, whereas ordinary webcams produce different visual characteristics.

The calibration feature collects personal open-eye and closed-eye examples and trains the final classification layer using gradient descent. This helps adapt predictions to individual camera conditions.

## Limitations and Future Improvements

- Eye closure alone cannot establish whether a student is mentally attentive.
- Haar Cascade can struggle with side-facing faces, poor lighting and occlusion.
- Infrared training images and ordinary webcam images introduce a domain gap.
- Camera quality, glasses, lighting and head position can affect predictions.
- More diverse data, deep-learning-based face detection, head-pose estimation and yawning detection could improve the system.

The application is intended as an educational monitoring aid, not a definitive measure of attention or a replacement for teacher judgment.

## Privacy

Webcam frames are processed for prediction and are not intentionally stored as session video. Personal calibration images are saved locally when that feature is used. Users should be informed and give permission before monitoring.

## Contibution

- Astha Pitambarwale(https://github.com/AsthaPitambarwale)
- Mansha Manglani(https://github.com/mansha19)
- Vivek Sanap(https://github.com/viveksanap04)
