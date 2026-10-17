import os
import csv
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = "hand_landmarker.task"
OUT = "landmarks.csv"
SAMPLES_PER_LABEL = 100   # frames to record for each sign

label = input("Sign label to record (e.g. A, B, hello): ").strip()

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
landmarker = vision.HandLandmarker.create_from_options(options)

new_file = not os.path.exists(OUT)
out = open(OUT, "a", newline="")
writer = csv.writer(out)
if new_file:
    writer.writerow(["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y")])

cap = cv2.VideoCapture(0)
frame_id = 0
saved = 0
print("Hold the sign. Recording starts now. Press q to stop early.")
while saved < SAMPLES_PER_LABEL:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, frame_id * 33)
    frame_id += 1

    h, w = frame.shape[:2]
    if result.hand_landmarks:
        points = result.hand_landmarks[0]
        row = [label]
        for p in points:
            row += [p.x, p.y]
        writer.writerow(row)
        saved += 1
        for p in points:
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)

    cv2.putText(frame, f"{label}: {saved}/{SAMPLES_PER_LABEL}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Collect (press q to stop)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

out.close()
cap.release()
cv2.destroyAllWindows()
print(f"Saved {saved} samples for '{label}' to {OUT}")