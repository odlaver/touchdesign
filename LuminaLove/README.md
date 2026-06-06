# LuminaLove 3D

LuminaLove is an interactive 3D particle application controlled by real-time hand gestures. It utilizes AI-based hand tracking to manipulate thousands of particles, forming text and 3D shapes based on the user's hand movements.

## Gestures and Interactions

The application maps specific hand gestures to visual particle formations:

- **Index Finger Only**: Forms the letter "I".
- **Index and Thumb (L-Shape)**: Forms the word "LOVE".
- **Thumb Only**: Forms the word "YOU".
- **Index, Pinky, and Thumb**: Forms the complete "I LOVE YOU" text surrounded by particle flowers.
- **All Fingers Open**: Generates a massive, rotating, and pulsating 3D Heart.
- **Fist or No Hand**: Particles return to a free-floating cosmic default state.

## Technologies

- **Python 3**
- **Mediapipe Tasks Vision** (For robust, video-mode hand landmark tracking)
- **Pygame & PyOpenGL** (For rendering the 3D particle system)
- **OpenCV** (For camera capture and visual skeletal feedback)

## Installation and Usage

1. Ensure you have a working webcam connected.
2. Install the required dependencies:
   ```bash
   pip install opencv-python mediapipe pygame PyOpenGL numpy
   ```
3. Run the application:
   ```bash
   python index.py
   ```
