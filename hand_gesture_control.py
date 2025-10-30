import cv2
import mediapipe as mp
import pyautogui
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

prev_time = 0
frame_skip = 0  # To skip every other frame

def recognize_gesture(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[4].y
    index_tip = hand_landmarks.landmark[8].y
    pinky_tip = hand_landmarks.landmark[20].y
    wrist = hand_landmarks.landmark[0].y

    if thumb_tip < wrist and index_tip > wrist:
        return "ACCELERATE"
    elif thumb_tip > wrist:
        return "BRAKE"
    elif thumb_tip < wrist and index_tip < wrist and pinky_tip < wrist:
        return "STOP"
    else:
        return ""

while True:
    success, frame = cap.read()
    if not success:
        break

    frame_skip += 1
    if frame_skip % 2 != 0:  # Skip every other frame for speed
        continue

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    gesture_text = ""

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            gesture_text = recognize_gesture(handLms)

            # Key press control
            if gesture_text == "ACCELERATE":
                pyautogui.press("up")
            elif gesture_text == "BRAKE":
                pyautogui.press("down")
            elif gesture_text == "STOP":
                pyautogui.press("s")

    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, gesture_text, (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.imshow("Hand Gesture Game Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
