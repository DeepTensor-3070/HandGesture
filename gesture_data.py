import cv2
import mediapipe as mp
import csv
import os

# ------------------------------
# Initialize MediaPipe
# ------------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
cap = cv2.VideoCapture(0)

# ------------------------------
# Prepare CSV file
# ------------------------------
csv_file = "gesture_data.csv"
if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + [f"f{i}" for i in range(63)])  # 21 landmarks * 3

# ------------------------------
# Gesture list
# ------------------------------
gestures = ["fist", "open", "peace", "thumbs_up", "thumbs_down", "pinch"]

for gesture_name in gestures:
    input(f"Prepare for gesture '{gesture_name}' and press Enter to start collecting...")
    print("Collecting data for 5 seconds...")
    
    import time
    start_time = time.time()
    while time.time() - start_time < 5:  # collect for 5 seconds
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Flatten landmarks
                landmark_list = []
                for lm in hand_landmarks.landmark:
                    landmark_list.extend([lm.x, lm.y, lm.z])

                # Save to CSV
                with open(csv_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([gesture_name] + landmark_list)

        cv2.imshow("Collecting Data", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to stop early
            break

cap.release()
cv2.destroyAllWindows()
print("Data collection finished!")

