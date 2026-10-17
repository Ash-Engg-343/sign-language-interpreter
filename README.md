> **Status: in progress.** Results below are from live tests so far. Rows marked "Not yet tested" will be filled in soon.
# Sign Language Interpreter (prototype)

A small, software-only prototype that recognises hand signs from a webcam. It tracks 21 hand landmarks with MediaPipe, trains a small neural network on those landmarks in PyTorch, and predicts the sign on screen in real time.

**Current scope:** three classes, `A`, `B`, and `other`, using one person's recordings. This is a proof of concept for the full pipeline, not a general sign language translator.

## How it works

1. **Hand tracking:** MediaPipe Hand Landmarker finds 21 points on the hand in each webcam frame.
2. **Normalisation:** the points are shifted so the wrist is at the origin and scaled by the wrist-to-middle-knuckle distance. This makes the input independent of hand position and distance from the camera.
3. **Classifier:** a small network (42 inputs, two hidden layers of 64 units, 3 outputs) predicts the class from the normalised points.
4. **Output:** the predicted label and its confidence are drawn on the video.

## Files

| File | Purpose |
|---|---|
| `hand_test.py` | Opens the webcam and draws the detected hand. Downloads the model file if it is missing. |
| `collect.py` | Records raw hand landmark rows for one label into `landmarks.csv`. |
| `landmarks.csv` | Training data: label followed by 42 coordinates per sample. |
| `normalize.py` | Position and size normalisation, shared by training and prediction. |
| `train.py` | Trains the classifier on `landmarks.csv` and saves `sign_model.pt`. |
| `predict.py` | Live webcam prediction using `sign_model.pt`. |
| `sign_model.pt` | Trained model weights and label list. |
| `test_log.md` | Test results: known signs, unseen poses, and confidence checks. |

## Setup

Requires Python 3.11 or newer, and a webcam.

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install mediapipe opencv-python torch
```

Download the hand model if it is not already in the folder:

```
python hand_test.py
```

The first run downloads `hand_landmarker.task`. Press **q** to close the window.

## Usage

Record samples for a label (100 per run):

```
python collect.py
```

Train the model:

```
python train.py
```

Run live prediction:

```
python predict.py
```

Press **q** to quit.

## Results

See `test_log.md` for the full results, including screenshots. Summary:

- [ ] Known signs A and B at close, medium, and far distances: __
- [ ] Predictions stable when the hand moves left, right, up, or down: __
- [ ] Non-A/B poses classified as `other`: __
- [ ] Unseen poses shown with confidence: __

## Limitations

- **Two letters plus one catch-all class.** The model only recognises A and B. Any other pose is forced into one of the three classes, so "other" is a catch-all, not an understanding of other signs.
- **One person, one session.** All recordings come from one signer, one camera, and one lighting setup. Accuracy on other people is unknown.
- **Hand shape only.** The model ignores facial expression, body movement, and the motion of a sign.
- **Static signs only.** It classifies single frames, so it cannot read signs that depend on movement.
- **Labels depend on the recorder.** The model learns the poses as they were recorded. If a recording doesn't match the official sign, the model learns the wrong shape.

## Next steps

- Record more signs and more varied conditions (distance, lighting, people).
- Add a confidence threshold so uncertain frames show "unsure" instead of a letter.
- Add speech output (text to speech) for recognised letters.
- Add the reverse direction: speech in, sign shown.
- Evaluate on a separate session and a second signer.

## Reference

Hand landmark model: MediaPipe Hand Landmarker, Google. The model file is downloaded from Google's storage by `hand_test.py`.