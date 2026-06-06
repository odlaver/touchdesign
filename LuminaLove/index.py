import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import math
import threading
import time
import random
import os
WIDTH, HEIGHT = (1000, 700)
NUM_PARTICLES = 3500
lock = threading.Lock()
shared_data = {'mode': 0, 'target_x': 0.0, 'target_y': 0.0, 'target_z': -12.0, 'frame': None, 'running': True}

def create_text_particles(text, num_particles, font_scale=3.5, thickness=10, x_offset=20, y_offset=130):
    text_img = np.zeros((200, 800), dtype=np.uint8)
    cv2.putText(text_img, text, (x_offset, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, 255, thickness, cv2.LINE_AA)
    y_indices, x_indices = np.where(text_img > 0)
    if len(x_indices) == 0:
        return np.zeros((num_particles, 3))
    x_text = (x_indices - 400) / 70.0
    y_text = -(y_indices - 100) / 70.0
    z_text = np.random.uniform(-0.1, 0.1, len(x_text))
    text_points = np.stack((x_text, y_text, z_text), axis=-1)
    chosen_indices = np.random.choice(len(text_points), num_particles)
    return text_points[chosen_indices]
pos_space = np.random.uniform(-6.0, 6.0, (NUM_PARTICLES, 3))
pos_i = create_text_particles('I', NUM_PARTICLES, font_scale=5.0, thickness=15, x_offset=350, y_offset=150)
pos_love = create_text_particles('LOVE', NUM_PARTICLES, font_scale=4.5, thickness=14, x_offset=150, y_offset=150)
pos_you = create_text_particles('YOU', NUM_PARTICLES, font_scale=4.5, thickness=14, x_offset=180, y_offset=150)
TEXT_P = 2000
FLOWER_P = NUM_PARTICLES - TEXT_P
pos_text_ily = create_text_particles('I LOVE YOU', TEXT_P, font_scale=3.5, thickness=10, x_offset=20, y_offset=130)
pos_flowers = np.zeros((FLOWER_P, 3))
flower_centers = [(np.random.uniform(-5, 5), np.random.uniform(-3, 3), np.random.uniform(-2, 2)) for _ in range(12)]
for i in range(FLOWER_P):
    cx, cy, cz = random.choice(flower_centers)
    t = np.random.uniform(0, 2 * np.pi)
    r = np.random.uniform(0.1, 0.6) * math.cos(5 * t)
    pos_flowers[i, 0] = cx + r * math.cos(t)
    pos_flowers[i, 1] = cy + r * math.sin(t)
    pos_flowers[i, 2] = cz + np.random.uniform(-0.1, 0.1)
pos_ily = np.vstack((pos_text_ily, pos_flowers))
pos_heart = np.zeros((NUM_PARTICLES, 3))
for i in range(NUM_PARTICLES):
    t = np.random.uniform(-np.pi, np.pi)
    depth = np.random.uniform(-1.0, 1.0)
    x = 1.5 * (16 * math.sin(t) ** 3)
    y = 1.5 * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
    scale = 0.15 * np.random.uniform(0.8, 1.1)
    pos_heart[i, 0] = x * scale
    pos_heart[i, 1] = y * scale + 1.0
    pos_heart[i, 2] = depth * 1.5
current_pos = np.copy(pos_space)
target_pos = np.copy(pos_space)

def hitung_mode_gestur(hand_landmarks):
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    jari_berdiri = [hand_landmarks[t].y < hand_landmarks[p].y for t, p in zip(tips, pips)]
    wrist = hand_landmarks[0]
    thumb_tip = hand_landmarks[4]
    thumb_mcp = hand_landmarks[2]
    dist_tip = math.hypot(thumb_tip.x - wrist.x, thumb_tip.y - wrist.y)
    dist_mcp = math.hypot(thumb_mcp.x - wrist.x, thumb_mcp.y - wrist.y)
    thumb_berdiri = dist_tip > dist_mcp * 1.3
    index_up = jari_berdiri[0]
    middle_up = jari_berdiri[1]
    ring_up = jari_berdiri[2]
    pinky_up = jari_berdiri[3]
    if index_up and middle_up and ring_up and pinky_up and thumb_berdiri:
        return 5
    if index_up and pinky_up and thumb_berdiri and (not middle_up) and (not ring_up):
        return 4
    if index_up and thumb_berdiri and (not middle_up) and (not ring_up) and (not pinky_up):
        return 2
    if thumb_berdiri and (not index_up) and (not middle_up) and (not ring_up) and (not pinky_up):
        return 3
    if index_up and (not middle_up) and (not ring_up) and (not pinky_up) and (not thumb_berdiri):
        return 1
    return 0

def camera_thread_func():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cv2.waitKey(500)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    base_path = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_path, 'hand_landmarker.task')
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_hands=1, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    detector = vision.HandLandmarker.create_from_options(options)
    start_time = time.time()
    while shared_data['running']:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.time() - start_time) * 1000)
        try:
            detection_result = detector.detect_for_video(mp_image, timestamp_ms)
        except Exception as e:
            continue
        local_mode = 0
        local_x, local_y, local_z = (0.0, 0.0, -12.0)
        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                for i in range(len(hand_landmarks)):
                    x = int(hand_landmarks[i].x * frame.shape[1])
                    y = int(hand_landmarks[i].y * frame.shape[0])
                    cv2.circle(frame, (x, y), 4, (255, 0, 255), -1)
                local_mode = hitung_mode_gestur(hand_landmarks)
                wrist = hand_landmarks[0]
                local_x = (wrist.x - 0.5) * 10.0
                local_y = -(wrist.y - 0.5) * 7.0
                pinky_mcp = hand_landmarks[17]
                distance = math.sqrt((wrist.x - pinky_mcp.x) ** 2 + (wrist.y - pinky_mcp.y) ** 2)
                local_z = -10.0 - 1.0 / (distance + 0.01) * 0.2
        with lock:
            shared_data['mode'] = local_mode
            shared_data['target_x'] = local_x
            shared_data['target_y'] = local_y
            shared_data['target_z'] = local_z
            shared_data['frame'] = frame
    cap.release()
camera_thread = threading.Thread(target=camera_thread_func, daemon=True)
camera_thread.start()
time.sleep(1.0)
pygame.init()
pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF | OPENGL)
pygame.display.set_caption('Pink Happy Particles - 5 Gestur Kustom')
glMatrixMode(GL_PROJECTION)
glLoadIdentity()
gluPerspective(45, WIDTH / HEIGHT, 0.1, 50.0)
glMatrixMode(GL_MODELVIEW)
glEnable(GL_DEPTH_TEST)
clock = pygame.time.Clock()
rotation_angle = 0.0
heart_pulse = 0.0
hand_x, hand_y, hand_z = (0.0, 0.0, -12.0)
particle_colors = []
for i in range(NUM_PARTICLES):
    r = random.uniform(0.9, 1.0)
    g = random.uniform(0.0, 0.3)
    b = random.uniform(0.4, 0.8)
    particle_colors.append((r, g, b, 0.9))
particle_colors = np.array(particle_colors)
while shared_data['running']:
    pygame.event.pump()
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
            shared_data['running'] = False
    with lock:
        current_mode = shared_data['mode']
        target_hand_x = shared_data['target_x']
        target_hand_y = shared_data['target_y']
        target_hand_z = shared_data['target_z']
        frame = shared_data['frame']
    if frame is not None:
        mode_labels = {0: 'PECAHAN (Default)', 1: 'I (Telunjuk Saja)', 2: 'LOVE (Telunjuk + Jempol / L)', 3: 'YOU (Jempol Saja)', 4: 'I LOVE YOU + BUNGA', 5: 'LOVE PENUH 3D (Semua Terbuka)'}
        cv2.putText(frame, f"MODE: {mode_labels.get(current_mode, '')}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow('Kamera Gestur (Smooth Tracking)', frame)
        if cv2.waitKey(1) & 255 == ord('q'):
            shared_data['running'] = False
    glClearColor(0.05, 0.0, 0.03, 1.0)
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()
    hand_x += (target_hand_x - hand_x) * 0.15
    hand_y += (target_hand_y - hand_y) * 0.15
    hand_z += (target_hand_z - hand_z) * 0.15
    if current_mode == 0:
        target_pos = pos_space
        rotation_angle += 0.5
    elif current_mode == 1:
        target_pos = pos_i
        rotation_angle = 0.0
    elif current_mode == 2:
        target_pos = pos_love
        rotation_angle = 0.0
    elif current_mode == 3:
        target_pos = pos_you
        rotation_angle = 0.0
    elif current_mode == 4:
        target_pos = pos_ily
        rotation_angle = 0.0
    elif current_mode == 5:
        target_pos = pos_heart
        rotation_angle += 1.0
    current_pos += (target_pos - current_pos) * 0.12
    if current_mode in [1, 2, 3, 4, 5]:
        glTranslatef(hand_x, hand_y, hand_z)
    else:
        glTranslatef(0.0, 0.0, -12.0)
    if current_mode == 5:
        heart_pulse += 0.1
        scale = 1.0 + 0.1 * math.sin(heart_pulse)
        glScalef(scale, scale, scale)
    glRotatef(rotation_angle, 0.0, 1.0, 0.0)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glPointSize(6.0)
    glBegin(GL_POINTS)
    for i in range(NUM_PARTICLES):
        if current_mode == 4 and i >= TEXT_P:
            alpha = random.uniform(0.4, 1.0)
            glColor4f(1.0, 0.8, 0.9, alpha)
        elif current_mode == 5:
            if i % 3 == 0:
                glColor4f(1.0, 0.0, 0.2, random.uniform(0.7, 1.0))
            else:
                glColor4f(particle_colors[i][0], particle_colors[i][1], particle_colors[i][2], particle_colors[i][3])
        else:
            glColor4f(particle_colors[i][0], particle_colors[i][1], particle_colors[i][2], particle_colors[i][3])
        glVertex3f(current_pos[i, 0], current_pos[i, 1], current_pos[i, 2])
    glEnd()
    pygame.display.flip()
    clock.tick(60)
cv2.destroyAllWindows()
pygame.quit()