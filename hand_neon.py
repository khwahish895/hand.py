"""
Neon Hand Tracking Effect
Requirements: pip install opencv-python mediapipe numpy
Run: python hand_neon.py
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
from collections import deque

# ── MediaPipe setup ──────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ── Landmark indices ──────────────────────────────────────────────────────────
FINGERTIPS  = [4, 8, 12, 16, 20]
PALM_CENTER = 9
ADJ_PAIRS   = [(4,8),(8,12),(12,16),(16,20)]

# ── Particle ──────────────────────────────────────────────────────────────────
class Particle:
    __slots__ = ("x","y","vx","vy","life","max_life","color","size")
    def __init__(self, x, y, color):
        angle  = np.random.uniform(0, 2*math.pi)
        speed  = np.random.uniform(0.5, 3.0)
        self.x, self.y   = float(x), float(y)
        self.vx, self.vy = math.cos(angle)*speed, math.sin(angle)*speed
        self.max_life = self.life = np.random.randint(18, 45)
        self.color = color
        self.size  = np.random.randint(2, 5)

    def update(self):
        self.x  += self.vx;  self.y  += self.vy
        self.vy += 0.04;     self.vx *= 0.97
        self.life -= 1
        return self.life > 0

    def draw(self, canvas):
        alpha = self.life / self.max_life
        c  = tuple(int(ch * alpha) for ch in self.color)
        r  = max(1, int(self.size * alpha))
        cv2.circle(canvas, (int(self.x), int(self.y)), r, c, -1)

# ── Glow primitives ───────────────────────────────────────────────────────────
def draw_glow_line(canvas, p1, p2, color, thickness=2, layers=6, spread=3):
    for i in range(layers, 0, -1):
        alpha = (i / layers) ** 1.6
        t = max(1, int(thickness + (layers - i) * spread))
        c = tuple(int(ch * alpha) for ch in color)
        cv2.line(canvas, p1, p2, c, t, lineType=cv2.LINE_AA)

def draw_glow_circle(canvas, center, radius, color, layers=5, spread=4):
    for i in range(layers, 0, -1):
        alpha = (i / layers) ** 1.6
        r = radius + (layers - i) * spread
        c = tuple(int(ch * alpha) for ch in color)
        cv2.circle(canvas, center, max(1,r), c, -1, lineType=cv2.LINE_AA)

# ── Neon color from hue ───────────────────────────────────────────────────────
def neon_color(hue_deg, s=255, v=255):
    hsv = np.uint8([[[int(hue_deg/2) % 180, s, v]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))

FINGER_HUE_OFFSETS = [0, 45, 90, 135, 180]

prev_tips = {}
particles = deque(maxlen=800)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
t0 = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    glow   = np.zeros((h, w, 3), dtype=np.uint8)

    elapsed  = time.time() - t0
    base_hue = (elapsed * 30) % 360

    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_id, lm_list in enumerate(result.multi_hand_landmarks):
            lm = lm_list.landmark

            def pt(idx):
                return (int(lm[idx].x * w), int(lm[idx].y * h))

            palm = pt(PALM_CENTER)
            tips = {i: pt(i) for i in FINGERTIPS}

            speeds = {}
            for tip_id, pos in tips.items():
                prev = prev_tips.get(hand_id, {}).get(tip_id)
                speeds[tip_id] = math.hypot(pos[0]-prev[0], pos[1]-prev[1]) if prev else 0.0
            prev_tips[hand_id] = tips.copy()

            # Strings fingertip → palm
            for i, tip_id in enumerate(FINGERTIPS):
                tip   = tips[tip_id]
                boost = min(speeds[tip_id] / 15.0, 1.0)
                hue   = (base_hue + FINGER_HUE_OFFSETS[i]) % 360
                r,g,b = neon_color(hue)
                color = (
                    min(255, int(b + (255-b)*boost)),
                    min(255, int(g + (255-g)*boost)),
                    min(255, int(r + (255-r)*boost)),
                )
                draw_glow_line(glow, palm, tip, color,
                               thickness=2+int(boost*3),
                               layers=5+int(boost*4),
                               spread=3+int(boost*4))
                draw_glow_circle(glow, tip, 5+int(boost*8), color, layers=6, spread=3)

                if speeds[tip_id] > 4 and np.random.rand() < 0.6:
                    for _ in range(int(speeds[tip_id] / 4)):
                        particles.append(Particle(tip[0], tip[1], color))

            # Adjacent fingertip threads
            for (a, b) in ADJ_PAIRS:
                boost = min((speeds[a]+speeds[b])/2 / 15.0, 1.0)
                hue   = (base_hue + 210) % 360
                c     = neon_color(hue)
                thread = (
                    min(255, int(c[0] + (255-c[0])*boost)),
                    min(255, int(c[1] + (255-c[1])*boost)),
                    min(255, int(c[2] + (255-c[2])*boost)),
                )
                draw_glow_line(glow, tips[a], tips[b], thread,
                               thickness=1, layers=3, spread=2)

            # Palm dot
            palm_color = neon_color((base_hue + 270) % 360)
            draw_glow_circle(glow, palm, 8, palm_color, layers=7, spread=4)

    # Particles
    alive = deque(maxlen=800)
    for p in particles:
        if p.update():
            p.draw(glow)
            alive.append(p)
    particles = alive

    # Bloom
    bloom  = cv2.GaussianBlur(glow, (0,0), sigmaX=12, sigmaY=12)
    canvas = cv2.add(canvas, glow)
    canvas = cv2.add(canvas, bloom)

    cv2.imshow("Neon Hand Tracker  [Q to quit]", canvas)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
