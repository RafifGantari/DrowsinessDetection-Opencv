import cv2
import mediapipe as mp
import math
import threading
import pygame

# SETUP SUARA 
pygame.mixer.init()
ALARM_SOUND = "timothy.mp3" 
def play_alarm_sound_loop():
    if not pygame.mixer.music.get_busy(): 
        pygame.mixer.music.load(ALARM_SOUND)
        pygame.mixer.music.play(-1)

def stop_alarm_sound():
    pygame.mixer.music.stop()

# 1. FUNGSI JARAK EUCLIDEAN
def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


# 2. SETUP MEDIAPIPE
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_draw = mp.solutions.drawing_utils

# Landmark mata
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# 3. FUNGSI EAR
def get_landmark_coords(landmarks, frame):
    h, w = frame.shape[:2]
    coords = []
    for lm in landmarks:
        coords.append((int(lm.x * w), int(lm.y * h)))
    return coords

def calculate_EAR(eye):
    A = euclidean(eye[1], eye[5])
    B = euclidean(eye[2], eye[4])
    C = euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


# 4. PARAMETER DETEKSI KANTUK
EAR_THRESHOLD = 0.18
MAX_CLOSED_FRAMES = 15
closed_frames = 0
alert_mode = False
sound_playing = False


# 5. WEBCAM + VIDEO ALARM
cap = cv2.VideoCapture(0)
alarm_vid = cv2.VideoCapture("timothy.mp4")

print("Running Drowsiness Detection...")
print("Press 'q' to exit.")


# 6. MAIN LOOP
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]

        left_eye = get_landmark_coords([face_landmarks.landmark[i] for i in LEFT_EYE], frame)
        right_eye = get_landmark_coords([face_landmarks.landmark[i] for i in RIGHT_EYE], frame)

        EAR = (calculate_EAR(left_eye) + calculate_EAR(right_eye)) / 2

        cv2.putText(frame, f"EAR: {EAR:.2f}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if EAR < EAR_THRESHOLD:
            closed_frames += 1
        else:
            closed_frames = 0

        if closed_frames > MAX_CLOSED_FRAMES:
            alert_mode = True
            cv2.putText(frame, "DROWSINESS ALERT!", (50, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            if not sound_playing:
                sound_playing = True
                threading.Thread(target=play_alarm_sound_loop).start()

        else:
            alert_mode = False
            sound_playing = False
            stop_alarm_sound()

        # Gambar landmark
        mp_draw.draw_landmarks(frame, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS, mp_draw.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1), mp_draw.DrawingSpec(color=(0, 255, 0), thickness=1))
        mp_draw.draw_landmarks(frame, face_landmarks, mp_face_mesh.FACEMESH_IRISES, mp_draw.DrawingSpec(color=(255, 0, 0), thickness=1, circle_radius=1), mp_draw.DrawingSpec(color=(255, 0, 0), thickness=1))
    
    # 8. TAMPILKAN FRAME
    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
alarm_vid.release()
cv2.destroyAllWindows()
stop_alarm_sound()
