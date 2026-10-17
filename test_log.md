# Test log: sign recognition

Model: trained on landmarks.csv with normalised hand points, labels A, B, and other.
Script: predict.py, webcam, one hand.

## Test 1: Known signs (A and B)

| # | Pose I made | Expected | Distance / position | Screen showed | Result |
|---|---|---|---|---|---|
| 1 | A (fist, thumb along side of index finger) | A | Close, centre | | |
| 2 | A | A | Medium, centre | | |
| 3 | A | A | Far, centre | | |
| 4 | A | A | Medium, left side | | |
| 5 | B (flat hand, fingers together, thumb across palm) | B | Close, centre | | |
| 6 | B | B | Medium, centre | | |
| 7 | B | B | Far, centre | | |
| 8 | B | B | Medium, right side | | |

## Test 2: Poses not trained as A or B

| # | Pose I made | Expected | Distance / position | Screen showed | Result |
|---|---|---|---|---|---|
| 9 | 1 finger up (index) | other | Medium, centre | other | As expected |
| 10 | 2 fingers up (peace sign) | other | Medium, centre | other | As expected |
| 11 | Plain fist | other | Medium, centre | other | As expected |
| 12 | Open hand, fingers spread | other | Close, left side | Not yet tested | Not yet tested |

## Test 3: Unseen pose confidence

| # | Pose I made | Screen showed (with %) | Notes |
|---|---|---|---|
| 13 | Index finger up | | Previously B (100%) before "other" class |
| 14 | Open hand, fingers spread | | Previously B (94%) before "other" class |

## Summary

- A correct: __ of __
- B correct: __ of __
- Other correct on non-A/B poses: __ of __
- Known issues:

## Screenshots

Save images in the `tests/` folder and reference them here, for example `tests/test1_A_close.png`.