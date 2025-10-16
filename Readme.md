# Hand Gesture Control for System

A Python project that allows you to control your computer using hand gestures in real-time. It uses **OpenCV**, **MediaPipe**, and **Machine Learning** for gesture recognition, and **PyAutoGUI** to perform system actions.

---

## Features

- Detects common hand gestures like:
  - `fist` → Exit / close
  - `open` → Show desktop
  - `peace` → Switch window
  - `thumbs_up` → Volume up
  - `thumbs_down` → Volume down
  - `pinch` → Mouse click
- Real-time gesture detection with webcam.
- Easily extendable to add new gestures.
- Lightweight and works on standard laptops with webcam.

---

## Requirements

- Python 3.9+
- Packages:
  - `opencv-python`
  - `mediapipe`
  - `numpy`
  - `pyautogui`
  - `scikit-learn`
  - `joblib`

Install dependencies using:

```bash
pip install opencv-python mediapipe numpy pyautogui scikit-learn joblib

## Clone the Repository

To get a local copy of this project, run:

```bash
git clone https://github.com/DeepTensor-3070/HandGesture.git
cd HandGestureController


