import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np
import math
import os


cap = cv2.VideoCapture(0)

screen_width, screen_height = pyautogui.size()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

pyautogui.FAILSAFE = False

previous_time = 0

smoothening = 7
previous_x = 0
previous_y = 0

left_click_cooldown = 0
right_click_cooldown = 0
volume_cooldown = 0
screenshot_cooldown = 0

scroll_previous_y = None


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def is_finger_up(landmarks, tip, pip):
    return landmarks[tip].y < landmarks[pip].y


def take_screenshot():
    folder = "screenshots"

    if not os.path.exists(folder):
        os.makedirs(folder)

    file_name = f"{folder}/screenshot_{int(time.time())}.png"
    screenshot = pyautogui.screenshot()
    screenshot.save(file_name)


while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    mode = "WAITING"
    gesture = "NO HAND"

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = hand.landmark

            index_up = is_finger_up(landmarks, 8, 6)
            middle_up = is_finger_up(landmarks, 12, 10)
            ring_up = is_finger_up(landmarks, 16, 14)
            pinky_up = is_finger_up(landmarks, 20, 18)

            open_palm = index_up and middle_up and ring_up and pinky_up

            thumb_tip = landmarks[4]
            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            ring_tip = landmarks[16]
            pinky_tip = landmarks[20]

            ix = int(index_tip.x * width)
            iy = int(index_tip.y * height)

            tx = int(thumb_tip.x * width)
            ty = int(thumb_tip.y * height)

            mx = int(middle_tip.x * width)
            my = int(middle_tip.y * height)

            rx = int(ring_tip.x * width)
            ry = int(ring_tip.y * height)

            px = int(pinky_tip.x * width)
            py = int(pinky_tip.y * height)

            index_thumb_distance = distance((ix, iy), (tx, ty))
            middle_thumb_distance = distance((mx, my), (tx, ty))

            cv2.circle(frame, (ix, iy), 14, (0, 255, 255), cv2.FILLED)
            cv2.circle(frame, (tx, ty), 9, (255, 0, 255), cv2.FILLED)

            # ===============================
            # PAUSE MODE - OPEN PALM
            # ===============================

            if open_palm:
                mode = "PAUSED"
                gesture = "OPEN PALM"
                scroll_previous_y = None

            # ===============================
            # SCREENSHOT - ROCK GESTURE
            # Index + Pinky up, Middle + Ring down
            # ===============================

            elif index_up and pinky_up and not middle_up and not ring_up:
                mode = "SCREENSHOT"
                gesture = "ROCK SIGN"

                if time.time() - screenshot_cooldown > 3:
                    take_screenshot()
                    screenshot_cooldown = time.time()

                scroll_previous_y = None

            # ===============================
            # VOLUME CONTROL
            # Index + Middle + Ring up, Pinky down
            # Thumb-index distance controls volume
            # ===============================

            elif index_up and middle_up and ring_up and not pinky_up:
                mode = "VOLUME CONTROL"
                gesture = "3 FINGERS"

                cv2.line(frame, (ix, iy), (tx, ty), (255, 255, 0), 3)

                if time.time() - volume_cooldown > 0.35:
                    if index_thumb_distance > 90:
                        pyautogui.press("volumeup")
                        gesture = "VOLUME UP"
                        volume_cooldown = time.time()

                    elif index_thumb_distance < 45:
                        pyautogui.press("volumedown")
                        gesture = "VOLUME DOWN"
                        volume_cooldown = time.time()

                scroll_previous_y = None

            # ===============================
            # RIGHT CLICK
            # Thumb + Middle finger pinch
            # ===============================

            elif middle_thumb_distance < 35 and not index_thumb_distance < 35:
                mode = "RIGHT CLICK"
                gesture = "MIDDLE PINCH"

                if time.time() - right_click_cooldown > 0.8:
                    pyautogui.rightClick()
                    right_click_cooldown = time.time()

                cv2.line(frame, (mx, my), (tx, ty), (0, 0, 255), 3)
                scroll_previous_y = None

            # ===============================
            # LEFT CLICK
            # Thumb + Index pinch
            # ===============================

            elif index_thumb_distance < 35:
                mode = "LEFT CLICK"
                gesture = "INDEX PINCH"

                if time.time() - left_click_cooldown > 0.7:
                    pyautogui.click()
                    left_click_cooldown = time.time()

                cv2.line(frame, (ix, iy), (tx, ty), (0, 255, 0), 3)
                scroll_previous_y = None

            # ===============================
            # SCROLL
            # Index + Middle up only
            # ===============================

            elif index_up and middle_up and not ring_up and not pinky_up:
                mode = "SCROLL"
                gesture = "TWO FINGERS"

                avg_y = (iy + my) // 2

                if scroll_previous_y is not None:
                    diff = scroll_previous_y - avg_y

                    if abs(diff) > 8:
                        pyautogui.scroll(int(diff * 2))

                scroll_previous_y = avg_y

                cv2.circle(frame, (mx, my), 12, (0, 255, 255), cv2.FILLED)
                cv2.line(frame, (ix, iy), (mx, my), (255, 255, 0), 3)

            # ===============================
            # MOVE CURSOR
            # Index finger only
            # ===============================

            elif index_up and not middle_up:
                mode = "MOUSE CONTROL"
                gesture = "INDEX MOVE"

                scroll_previous_y = None

                screen_x = np.interp(
                    ix,
                    (100, width - 100),
                    (0, screen_width)
                )

                screen_y = np.interp(
                    iy,
                    (100, height - 100),
                    (0, screen_height)
                )

                current_x = previous_x + (screen_x - previous_x) / smoothening
                current_y = previous_y + (screen_y - previous_y) / smoothening

                pyautogui.moveTo(current_x, current_y)

                previous_x = current_x
                previous_y = current_y

            else:
                mode = "IDLE"
                gesture = "HAND DETECTED"
                scroll_previous_y = None

    else:
        scroll_previous_y = None


    current_time = time.time()
    fps = 1 / (current_time - previous_time) if previous_time else 0
    previous_time = current_time


    # ===============================
    # CYBER HUD
    # ===============================

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (20, 20),
        (460, 185),
        (10, 20, 30),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.65,
        frame,
        0.35,
        0
    )

    cv2.rectangle(
        frame,
        (20, 20),
        (460, 185),
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "VISION MOUSE",
        (40, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"MODE    : {mode}",
        (40, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 0) if mode != "PAUSED" else (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"GESTURE : {gesture}",
        (40, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"FPS     : {int(fps)}",
        (40, 158),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2
    )


    # ===============================
    # GESTURE GUIDE
    # ===============================

    guide_top = height - 220

    cv2.rectangle(
        frame,
        (20, guide_top),
        (520, height - 20),
        (10, 20, 30),
        -1
    )

    cv2.rectangle(
        frame,
        (20, guide_top),
        (520, height - 20),
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "GESTURES",
        (40, guide_top + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2
    )

    gestures = [
        "Index Finger       : Move Cursor",
        "Index Pinch        : Left Click",
        "Middle Pinch       : Right Click",
        "Two Fingers        : Scroll",
        "3 Fingers          : Volume Control",
        "Rock Sign          : Screenshot",
        "Open Palm          : Pause",
    ]

    y_pos = guide_top + 65

    for item in gestures:
        cv2.putText(
            frame,
            item,
            (40, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        y_pos += 23


    cv2.putText(
        frame,
        "Press Q to Exit",
        (width - 210, height - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.imshow("Vision Mouse - AI Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()