# LuminaLove 3D

A Python app that moves 3D particles according to hand gestures captured by a webcam.

## Gestures

| Gesture | Result |
| --- | --- |
| Index finger | The letter I |
| Index finger and thumb | LOVE |
| Thumb | YOU |
| Thumb, index and little finger | I LOVE YOU with flowers |
| All fingers open | A pulsing 3D heart |
| Fist or no hand | Free-floating particles |

## Run

You need Python 3 and a webcam.

```
pip install opencv-python mediapipe pygame PyOpenGL numpy
python LuminaLove/index.py
```

Press Esc in the particle window or q in the camera window to quit.

## Built with

MediaPipe hand landmarker, OpenCV, Pygame, PyOpenGL, NumPy.
