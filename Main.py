import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


# Step 1: Load or Train Gesture Model


try:
    clf = joblib.load("gesture_model.pkl")
    le = joblib.load("label_encoder.pkl")
    print("Loaded existing model.")
except:
    print("No trained model found. Please collect gesture data first.")
    exit()


# Step 2: Initialize MediaPipe

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)

# Step 3: Define system actions

def perform_action(gesture):
    if gesture == "fist":
        pyautogui.press("esc")  # Exit / close
    elif gesture == "open":
        pyautogui.hotkey("win", "d")  # Show desktop
    elif gesture == "peace":
        pyautogui.hotkey("alt", "tab")  # Switch window
    elif gesture == "thumbs_up":
        pyautogui.press("volumeup")
    elif gesture == "thumbs_down":
        pyautogui.press("volumedown")
    elif gesture == "pinch":
        pyautogui.click()  # Mouse click
    # Add more gestures if needed


# Step 4: Real-time detection

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

          
            landmark_list = []
            for lm in hand_landmarks.landmark:
                landmark_list.extend([lm.x, lm.y, lm.z])

            # Predict gesture
            try:
                pred = clf.predict([landmark_list])
                gesture = le.inverse_transform(pred)[0]
                cv2.putText(frame, f"Gesture: {gesture}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                perform_action(gesture)
            except:
                pass

    cv2.imshow("Hand Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key to exit
        break

cap.release()
cv2.destroyAllWindows()
