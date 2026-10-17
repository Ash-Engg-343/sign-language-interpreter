import cv2
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from normalize import normalize

ckpt = torch.load("sign_model.pt")
labels = ckpt["labels"]
model = nn.Sequential(
    nn.Linear(42, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, len(labels)),
)
model.load_state_dict(ckpt["model"])
model.eval()

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
frame_id = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, frame_id * 33)
    frame_id += 1

    text = "no hand"
    if result.hand_landmarks:
        pts = [(p.x, p.y) for p in result.hand_landmarks[0]]
        vals = normalize(pts)
        with torch.no_grad():
            probs = torch.softmax(model(torch.tensor([vals], dtype=torch.float32)), dim=1)[0]
        i = int(probs.argmax())
        text = f"{labels[i]}  ({probs[i]:.0%})"

    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.imshow("Predict (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()