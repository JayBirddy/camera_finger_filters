import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

TIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

if not os.path.exists(MODEL):
    urllib.request.urlretrieve(URL, MODEL)

landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL),
        num_hands=2,
    )
)


def frames(cam=0):
    cap = cv2.VideoCapture(cam, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    fails = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                fails += 1
                print("read failed", fails)
                if fails > 30:
                    break
                continue
            fails = 0
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.hand_landmarks:
                overlay = img.copy()
                for hand in res.hand_landmarks:
                    pts = np.array([[int(hand[i].x * w), int(hand[i].y * h)] for i in TIPS], np.int32)
                    hull = cv2.convexHull(pts)
                    cv2.fillPoly(overlay, [hull], (0, 255, 0))
                    cv2.polylines(img, [hull], True, (0, 255, 0), 2)
                    for p in pts:
                        cv2.circle(img, (int(p[0]), int(p[1])), 6, (0, 0, 255), -1)
                img = cv2.addWeighted(overlay, 0.3, img, 0.7, 0)
            yield cv2.imencode(".jpg", img)[1].tobytes()
    except Exception:
        import traceback; traceback.print_exc()
    finally:
        print("stream ended")
        cap.release()