import cv2
import mediapipe as mp
import pyautogui
import time

# ------------------- Mediapipe Setup -------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# ------------------- Gesture Detection -------------------
def detect_gesture(hand_landmarks):
    """
    Detect simple gestures:
    - OPEN_PALM
    - FIST
    """
    fingers = []
    tips = [8, 12, 16, 20]  # tips of fingers: index, middle, ring, pinky

    for tip in tips:
        # if tip is above lower joint -> finger is up
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    if sum(fingers) == 4:
        return "OPEN_PALM"
    elif sum(fingers) == 0:
        return "FIST"
    else:
        return "UNKNOWN"

# ------------------- Swipe Detection -------------------
prev_x = None
swipe_threshold = 0.15  # Adjust for sensitivity
swipe_cooldown = 1.0    # seconds
last_swipe_time = time.time()

def detect_swipe(hand_landmarks):
    global prev_x, last_swipe_time
    x = hand_landmarks.landmark[0].x  # wrist x coordinate
    now = time.time()
    if prev_x is not None and now - last_swipe_time > swipe_cooldown:
        diff = x - prev_x
        if diff > swipe_threshold:
            last_swipe_time = now
            return "SWIPE_RIGHT"
        elif diff < -swipe_threshold:
            last_swipe_time = now
            return "SWIPE_LEFT"
    prev_x = x
    return None

# ------------------- Main Loop -------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # Mirror image
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    gesture_text = ""
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Detect gestures
            gesture = detect_gesture(hand_landmarks)
            swipe = detect_swipe(hand_landmarks)

            # Perform actions
            if gesture == "OPEN_PALM":
                gesture_text = "OPEN_PALM: Show Desktop"
                pyautogui.hotkey('win', 'd')
            elif gesture == "FIST":
                gesture_text = "FIST: Close Window"
                pyautogui.hotkey('alt', 'f4')
            elif swipe == "SWIPE_LEFT":
                gesture_text = "SWIPE_LEFT: Previous Window"
                pyautogui.hotkey('alt', 'tab')
            elif swipe == "SWIPE_RIGHT":
                gesture_text = "SWIPE_RIGHT: Next Window"
                pyautogui.hotkey('alt', 'tab')

    # Display gesture name
    cv2.putText(frame, gesture_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("Hand Gesture Controller", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
