import cv2
import pyautogui
import numpy as np

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(3, 320)
cap.set(4, 240)

prev_center = None
move_threshold = 30

print("✅ Show your hand — move it UP, DOWN, LEFT, RIGHT to control the game.")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define skin color range in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.GaussianBlur(mask, (5, 5), 100)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        max_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(max_contour) > 2000:
            x, y, w, h = cv2.boundingRect(max_contour)
            center = (x + w // 2, y + h // 2)
            cv2.circle(frame, center, 5, (0, 255, 0), -1)

            if prev_center is not None:
                dx = center[0] - prev_center[0]
                dy = center[1] - prev_center[1]

                # Detect movement direction
                if abs(dx) > abs(dy):
                    if dx > move_threshold:
                        pyautogui.press('right')
                        cv2.putText(frame, "RIGHT →", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    elif dx < -move_threshold:
                        pyautogui.press('left')
                        cv2.putText(frame, "← LEFT", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    if dy > move_threshold:
                        pyautogui.press('down')
                        cv2.putText(frame, "↓ DOWN", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    elif dy < -move_threshold:
                        pyautogui.press('up')
                        cv2.putText(frame, "↑ UP", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            prev_center = center

    cv2.imshow("Light Hand Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
