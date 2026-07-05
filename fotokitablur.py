
import math
import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

BLUR_STRENGTH = 35

EXTEND_THRESHOLD = 1.1

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("File model belum ada, mendownload dari Google (sekali saja)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download model selesai.")

base_options = BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,  # deteksi per-frame satuan
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)
landmarker = vision.HandLandmarker.create_from_options(options)

WRIST_ID = 0
TIP_IDS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
# Untuk thumb pakai sendi IP (3), untuk jari lain pakai sendi PIP
MID_JOINT_IDS = {"thumb": 3, "index": 6, "middle": 10, "ring": 14, "pinky": 18}


def _distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def get_finger_states(hand_landmarks):

    wrist = hand_landmarks[WRIST_ID]
    states = {}

    for finger in ["thumb", "index", "middle", "ring", "pinky"]:
        tip = hand_landmarks[TIP_IDS[finger]]
        mid_joint = hand_landmarks[MID_JOINT_IDS[finger]]

        dist_tip = _distance(wrist, tip)
        dist_mid = _distance(wrist, mid_joint)

        states[finger] = dist_tip > dist_mid * EXTEND_THRESHOLD

    return states


def is_peace_sign(states):
    return states["index"] and states["middle"] and not states["ring"] and not states["pinky"]


def is_rock_sign(states):
    return (
        states["thumb"]
        and states["index"]
        and not states["middle"]
        and not states["ring"]
        and states["pinky"]
    )


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Tidak bisa mengakses kamera. Pastikan webcam terhubung / tidak dipakai aplikasi lain.")
        return

    print("Program berjalan. Tekan 'q' untuk keluar.")

    while True:
        success, frame = cap.read()
        if not success:
            print("Gagal membaca frame dari kamera.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = landmarker.detect(mp_image)

        gesture_terdeteksi = False
        gesture_name = ""

        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                states = get_finger_states(hand_landmarks)

                if is_peace_sign(states):
                    gesture_terdeteksi = True
                    gesture_name = "FOTO KITA BLUR"
                elif is_rock_sign(states):
                    gesture_terdeteksi = True
                    gesture_name = "FOTO KITA BLUR"

                if gesture_terdeteksi:
                    break

        if gesture_terdeteksi:
            output_frame = cv2.GaussianBlur(frame, (BLUR_STRENGTH, BLUR_STRENGTH), 0)
            cv2.putText(
                output_frame,
                gesture_name,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
        else:
            output_frame = frame
            cv2.putText(
                output_frame,
                "camera",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Fotokitablur - Tekan 'q' untuk keluar", output_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()