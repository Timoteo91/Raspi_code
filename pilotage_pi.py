"""
Pilotage Instrumental - version Raspberry Pi (tout tourne sur le Pi).

  Caméra (Picamera2) -> MediaPipe -> effets -> ffmpeg -> MediaMTX -> navigateur du PC

Voir le flux depuis n'importe quel PC connecté au même réseau :
  http://<nom-du-pi>.local:8889/live      (ex. http://raspberrypi.local:8889/live)

Gestes :
  ✊ Poing fermé 2 s          -> noir et blanc
  ✋ Main ouverte             -> retour normal (couleur + zoom 1x)
  👍 / 👎 Pouce haut / bas    -> zoom avant / arrière
  ☝️ Index levé 0,5 s         -> démarrer / arrêter l'enregistrement (dossier records/)
  🤟 Salut 3 doigts           -> geai moqueur + "1312" pendant 5 s
  Tête baissée 2 s           -> mire de barres de couleur pendant 2 s
  Bras croisés               -> lunettes de soleil (s'enlèvent quand on décroise)
  Index pointé gauche/droite -> flèche

Lancé automatiquement au démarrage par le service systemd "pilotage" (voir install.sh).
"""
import os
import signal
import subprocess
import time
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from picamera2 import Picamera2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def here(name):
    return os.path.join(BASE_DIR, name)


# --- CONFIGURATION ---
WIDTH, HEIGHT = 640, 480            # basse résolution = plus fluide sur le Pi
CAM_FPS = 30
RTSP_OUT = "rtsp://127.0.0.1:8554/live"   # MediaMTX tourne sur le Pi lui-même
MODEL_PATH = here("gesture_recognizer.task")
MIRE_IMAGE_PATH = here("mire.png")
MOCKINGJAY_IMAGE_PATH = here("mockingjay.png")
RECORD_DIR = here("records")
HOLISTIC_COMPLEXITY = 0             # 0 = rapide, 1 = plus précis mais plus lent

# --- RÉGLAGES (en secondes sauf mention) ---
FIST_HOLD = 2.0
HEAD_DOWN_HOLD = 2.0
MIRE_DURATION = 2.0
SALUTE_HOLD = 0.3
MOCKINGJAY_DURATION = 5.0
RECORD_HOLD = 0.5
GLASSES_HOLD = 0.3
GLASSES_ANIM_SPEED = 3.0
ZOOM_SPEED = 0.6
ZOOM_MAX = 2.5
GESTURE_MIN_SCORE = 0.65
HEAD_DOWN_RATIO = 0.4
WRIST_MIN_VISIBILITY = 0.3


def log(msg):
    print(msg, flush=True)   # flush : pour que ça apparaisse tout de suite dans journalctl


# =====================================================================
# Envoi du flux traité à MediaMTX via ffmpeg (se reconnecte tout seul)
# =====================================================================
class StreamOut:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.proc = None
        self.next_try = 0.0

    def _start(self):
        cmd = [
            "ffmpeg", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.w}x{self.h}",
            "-use_wallclock_as_timestamps", "1", "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
            "-pix_fmt", "yuv420p", "-g", "30", "-b:v", "1500k",
            "-f", "rtsp", "-rtsp_transport", "tcp", RTSP_OUT,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        now = time.time()
        if self.proc is None or self.proc.poll() is not None:
            if now < self.next_try:
                return
            self.next_try = now + 2.0
            log("Connexion à MediaMTX...")
            self._start()
        try:
            self.proc.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError):
            log("MediaMTX injoignable, nouvel essai dans 2 s")
            self.close()

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            self.proc = None


# =====================================================================
# Maintien d'un geste : se déclenche UNE fois quand le geste a tenu
# assez longtemps, puis il faut relâcher pour pouvoir redéclencher.
# =====================================================================
class Hold:
    def __init__(self, duration):
        self.duration = duration
        self.start = None
        self.fired = False

    def update(self, active, now):
        """Renvoie (progression entre 0 et 1, déclenché_à_cette_image)."""
        if not active:
            self.start = None
            self.fired = False
            return 0.0, False
        if self.start is None:
            self.start = now
        progress = min((now - self.start) / self.duration, 1.0)
        if progress >= 1.0 and not self.fired:
            self.fired = True
            return progress, True
        return progress, False


# =====================================================================
# Écrans plein écran (calculés une seule fois)
# =====================================================================
def fit_image(img, w, h):
    """Redimensionne sans déformer, avec des bandes noires."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(iw * s), int(ih * s)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    canvas[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh))
    return canvas


def build_mire(w, h):
    img = cv2.imread(MIRE_IMAGE_PATH) if os.path.exists(MIRE_IMAGE_PATH) else None
    if img is not None:
        return cv2.resize(img, (w, h))
    colors = [(255, 255, 255), (0, 255, 255), (255, 255, 0),
              (0, 255, 0), (255, 0, 255), (0, 0, 255), (255, 0, 0)]
    mire = np.zeros((h, w, 3), dtype=np.uint8)
    edges = np.linspace(0, w, len(colors) + 1).astype(int)
    for i, c in enumerate(colors):
        mire[:, edges[i]:edges[i + 1]] = c
    return mire


def build_mockingjay(w, h):
    img = cv2.imread(MOCKINGJAY_IMAGE_PATH) if os.path.exists(MOCKINGJAY_IMAGE_PATH) else None
    screen = fit_image(img, w, h) if img is not None else np.zeros((h, w, 3), dtype=np.uint8)

    text = "1312"
    font = cv2.FONT_HERSHEY_SIMPLEX
    base_w = cv2.getTextSize(text, font, 1.0, 2)[0][0]
    scale = 0.4 * w / base_w
    thickness = max(2, int(scale * 2.5))
    tw, th = cv2.getTextSize(text, font, scale, thickness)[0]
    x, y = (w - tw) // 2, int(h * 0.08) + th
    cv2.putText(screen, text, (x, y), font, scale, (0, 0, 0), thickness + 8)
    cv2.putText(screen, text, (x, y), font, scale, (255, 255, 255), thickness)
    return screen


# =====================================================================
# Détections
# =====================================================================
def detect_three_finger_salute(hand_landmarks):
    lm = hand_landmarks.landmark
    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_up = lm[16].y < lm[14].y
    pinky_down = lm[20].y > lm[18].y
    thumb_folded = (np.hypot(lm[4].x - lm[17].x, lm[4].y - lm[17].y)
                    < np.hypot(lm[2].x - lm[17].x, lm[2].y - lm[17].y))
    return index_up and middle_up and ring_up and pinky_down and thumb_folded


def detect_crossed_arms(pose_landmarks):
    lm = pose_landmarks.landmark
    l_sh, r_sh = lm[11], lm[12]
    l_wr, r_wr = lm[15], lm[16]
    if l_wr.visibility < WRIST_MIN_VISIBILITY or r_wr.visibility < WRIST_MIN_VISIBILITY:
        return False
    cx = (l_sh.x + r_sh.x) / 2
    crossed = ((l_wr.x - cx) * (l_sh.x - cx) < 0 and
               (r_wr.x - cx) * (r_sh.x - cx) < 0)
    at_chest = l_wr.y > l_sh.y and r_wr.y > r_sh.y
    return crossed and at_chest


def detect_head_down(pose_landmarks, w, h):
    lm = pose_landmarks.landmark
    nose, l_sh, r_sh = lm[0], lm[11], lm[12]
    if l_sh.visibility < 0.5 or r_sh.visibility < 0.5:
        return False
    shoulder_w = abs(l_sh.x - r_sh.x) * w
    if shoulder_w < 0.05 * w:
        return False
    shoulders_y = (l_sh.y + r_sh.y) / 2 * h
    return (shoulders_y - nose.y * h) < HEAD_DOWN_RATIO * shoulder_w


def detect_horizontal_pointing(hand_landmarks):
    mcp, tip = hand_landmarks.landmark[5], hand_landmarks.landmark[8]
    dx = tip.x - mcp.x
    dy = abs(tip.y - mcp.y)
    if abs(dx) > 0.12 and dy < 0.08:
        return "LEFT" if dx < 0 else "RIGHT"
    return None


# =====================================================================
# Dessins
# =====================================================================
def draw_sunglasses(frame, face_landmarks, w, h, dy=0):
    lm = face_landmarks.landmark
    lx, ly = int(lm[33].x * w), int(lm[33].y * h) + dy
    rx, ry = int(lm[263].x * w), int(lm[263].y * h) + dy
    nx, ny = int(lm[168].x * w), int(lm[168].y * h) + dy

    eye_dist = int(np.hypot(rx - lx, ry - ly))
    lens_w = max(int(eye_dist * 0.48), 4)
    lens_h = max(int(lens_w * 0.65), 3)
    angle = np.degrees(np.arctan2(ry - ly, rx - lx))
    axes = (lens_w // 2, lens_h // 2)

    c_left = ((lx + nx) // 2, (ly + ny) // 2 + 5)
    c_right = ((rx + nx) // 2, (ry + ny) // 2 + 5)

    overlay = frame.copy()
    cv2.ellipse(overlay, c_left, axes, angle, 0, 360, (15, 15, 15), -1)
    cv2.ellipse(overlay, c_right, axes, angle, 0, 360, (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    cv2.ellipse(frame, c_left, axes, angle, 0, 360, (0, 0, 0), 3)
    cv2.ellipse(frame, c_right, axes, angle, 0, 360, (0, 0, 0), 3)
    cv2.line(frame, (c_left[0] + lens_w // 3, c_left[1] - 5),
             (c_right[0] - lens_w // 3, c_right[1] - 5), (0, 0, 0), 4)


def draw_progress(frame, y, progress, color):
    if progress > 0:
        cv2.rectangle(frame, (20, y), (20 + int(150 * progress), y + 15), color, -1)


# =====================================================================
# Programme principal
# =====================================================================
running = True


def stop_handler(signum, frame):
    global running
    running = False


def main():
    signal.signal(signal.SIGTERM, stop_handler)   # arrêt propre par systemd
    signal.signal(signal.SIGINT, stop_handler)    # Ctrl+C
    os.makedirs(RECORD_DIR, exist_ok=True)

    recognizer = vision.GestureRecognizer.create_from_options(
        vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
    )
    holistic = mp.solutions.holistic.Holistic(
        model_complexity=HOLISTIC_COMPLEXITY,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    picam2 = Picamera2()
    picam2.configure(picam2.create_video_configuration(
        main={"size": (WIDTH, HEIGHT), "format": "RGB888"},   # RGB888 = ordre BGR, comme OpenCV
        controls={"FrameRate": CAM_FPS},
    ))
    picam2.start()
    try:   # autofocus continu (Camera Module 3)
        from libcamera import controls as lc
        picam2.set_controls({"AfMode": lc.AfModeEnum.Continuous})
    except Exception:
        pass

    out = StreamOut(WIDTH, HEIGHT)
    mire_img = build_mire(WIDTH, HEIGHT)
    mockingjay_img = build_mockingjay(WIDTH, HEIGHT)
    log("Pilotage démarré. Flux : http://<nom-du-pi>.local:8889/live")

    is_bw = False
    zoom = 1.0
    is_recording = False
    video_writer = None
    mire_until = 0.0
    mockingjay_until = 0.0
    glasses_target = 0.0
    glasses_anim = 0.0

    fist_hold = Hold(FIST_HOLD)
    record_hold = Hold(RECORD_HOLD)
    salute_hold = Hold(SALUTE_HOLD)
    head_hold = Hold(HEAD_DOWN_HOLD)
    glasses_on_hold = Hold(GLASSES_HOLD)
    glasses_off_hold = Hold(GLASSES_HOLD)

    last_ts = 0
    prev = time.time()
    fps = 10.0
    last_fps_log = time.time()

    try:
        while running:
            frame = picam2.capture_array()
            frame = cv2.flip(frame, 1)               # effet miroir
            h, w = frame.shape[:2]
            now = time.time()
            dt = min(now - prev, 0.1)
            if now > prev:
                fps = 0.9 * fps + 0.1 / (now - prev)
            prev = now
            if now - last_fps_log > 30:
                log(f"{fps:.1f} img/s")
                last_fps_log = now

            # --- Écrans plein écran temporaires ---
            if now < mire_until or now < mockingjay_until:
                screen = mire_img if now < mire_until else mockingjay_img
                if is_recording and video_writer:
                    video_writer.write(screen)
                out.write(screen)
                continue

            # --- Analyse ---
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = max(int(now * 1000), last_ts + 1)
            last_ts = ts
            g_result = recognizer.recognize_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            hol = holistic.process(rgb)

            gesture, best = None, GESTURE_MIN_SCORE
            for hand in g_result.gestures:
                if hand and hand[0].category_name != "None" and hand[0].score > best:
                    gesture, best = hand[0].category_name, hand[0].score

            fist_p, fist_fire = fist_hold.update(gesture == "Closed_Fist", now)
            if fist_fire:
                is_bw = True

            if gesture == "Open_Palm":
                is_bw = False
                zoom = 1.0

            if gesture == "Thumb_Up":
                zoom = min(zoom + ZOOM_SPEED * dt, ZOOM_MAX)
            elif gesture == "Thumb_Down":
                zoom = max(zoom - ZOOM_SPEED * dt, 1.0)

            _, rec_fire = record_hold.update(gesture == "Pointing_Up", now)
            if rec_fire:
                is_recording = not is_recording
                if is_recording:
                    name = os.path.join(RECORD_DIR, f"record_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
                    rec_fps = float(min(max(round(fps), 5), 30))
                    video_writer = cv2.VideoWriter(
                        name, cv2.VideoWriter_fourcc(*'mp4v'), rec_fps, (w, h))
                    log(f"Enregistrement démarré : {name} ({rec_fps:.0f} img/s)")
                else:
                    if video_writer:
                        video_writer.release()
                        video_writer = None
                    log("Enregistrement arrêté.")

            hands = [hol.left_hand_landmarks, hol.right_hand_landmarks]
            salute = any(hl is not None and detect_three_finger_salute(hl) for hl in hands)
            _, salute_fire = salute_hold.update(salute, now)
            if salute_fire:
                mockingjay_until = now + MOCKINGJAY_DURATION

            head_down = hol.pose_landmarks is not None and detect_head_down(hol.pose_landmarks, w, h)
            head_p, head_fire = head_hold.update(head_down, now)
            if head_fire:
                mire_until = now + MIRE_DURATION

            crossed = hol.pose_landmarks is not None and detect_crossed_arms(hol.pose_landmarks)
            _, on_fire = glasses_on_hold.update(crossed, now)
            _, off_fire = glasses_off_hold.update(not crossed, now)
            if on_fire:
                glasses_target = 1.0
            if off_fire:
                glasses_target = 0.0
            step = GLASSES_ANIM_SPEED * dt
            glasses_anim += float(np.clip(glasses_target - glasses_anim, -step, step))

            # 1) Lunettes (avant le zoom, elles suivent le visage)
            if glasses_anim > 0 and hol.face_landmarks:
                dy = -int((1 - glasses_anim) ** 2 * h * 0.6)
                draw_sunglasses(frame, hol.face_landmarks, w, h, dy)

            # 2) Effets vidéo
            if zoom > 1.0:
                nw, nh = int(w / zoom), int(h / zoom)
                x1, y1 = (w - nw) // 2, (h - nh) // 2
                frame = cv2.resize(frame[y1:y1 + nh, x1:x1 + nw], (w, h))
            if is_bw:
                frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

            # 3) Flèches
            point_dir = None
            for hl in hands:
                if hl is not None:
                    point_dir = detect_horizontal_pointing(hl) or point_dir
            if point_dir == "LEFT":
                cv2.arrowedLine(frame, (180, h // 2), (40, h // 2), (0, 255, 0), 10, tipLength=0.4)
            elif point_dir == "RIGHT":
                cv2.arrowedLine(frame, (w - 180, h // 2), (w - 40, h // 2), (0, 255, 0), 10, tipLength=0.4)

            # 4) Enregistrement (sans le HUD)
            if is_recording and video_writer:
                video_writer.write(frame)

            # 5) HUD
            if not is_bw:
                draw_progress(frame, 40, fist_p, (200, 200, 200))
            draw_progress(frame, 65, head_p, (0, 255, 255))
            if is_recording:
                cv2.circle(frame, (w - 40, 40), 12, (0, 0, 255), -1)
                cv2.putText(frame, "REC", (w - 95, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            status = f"Geste: {gesture or 'Aucun'} | Zoom: {zoom:.1f}x | {fps:.0f} img/s"
            cv2.putText(frame, status, (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            out.write(frame)
    finally:
        log("Arrêt...")
        if video_writer:
            video_writer.release()
        out.close()
        picam2.stop()
        holistic.close()
        recognizer.close()


if __name__ == "__main__":
    main()
