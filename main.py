import cv2
import pyautogui
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from os import getenv, environ
from dotenv import load_dotenv
import warnings
import absl.logging
from urllib3.exceptions import NotOpenSSLWarning

environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
absl.logging.set_verbosity(absl.logging.ERROR)
warnings.filterwarnings("ignore", category=NotOpenSSLWarning)

load_dotenv()

pyautogui.FAILSAFE = False

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
yolomodel = YOLO("model.pt")

alpha = float(getenv("alpha", 0.5))             # сглаживание зрачков
beta = float(getenv("beta", 0.5))               # сглаживание прямоугольника
gamma = float(getenv("gamma", 5))               # скорость движения мыши
delta = float(getenv("delta", 7))               # слепая зона
show_enabled = int(getenv('show_enabled', 1))   # демонстрация камеры

right_center = left_center = [-1, -1]
right_pupil = left_pupil = [-1, -1]
left_eye = right_eye = [-1, -1, -1, -1]

screen_w, screen_h = pyautogui.size()
screen_x, screen_y = pyautogui.position()
cap = cv2.VideoCapture(0)

RIGHT_EYE_INDICES = [225, 224, 223, 222, 221, 189, 244, 233, 232, 231, 230, 229, 228, 31, 226, 113]
LEFT_EYE_INDICES = [441, 442, 443, 444, 445, 342, 446, 261, 448, 449, 450, 451, 452, 453, 464, 413]


def get_eye_frame(face_landmarks, indices, frame_w, frame_h):
    """
    Вычисляет координаты прямоугольника, окружающего глаз.

    Параметры:
        face_landmarks (NormalizedLandmarkList): Лендмарки лица из MediaPipe.
        indices (list[int]): Индексы точек глаза.
        frame_w (int): Ширина кадра.
        frame_h (int): Высота кадра.

    Возвращает:
        list[int]: [x_min, x_max, y_min, y_max] — координаты ограничивающего прямоугольника.
    """
    eye_pts = np.array([
        [int(face_landmarks.landmark[i].x * frame_w),
         int(face_landmarks.landmark[i].y * frame_h)]
        for i in indices
    ])
    return [np.min(eye_pts[:, 0]), np.max(eye_pts[:, 0]),
            np.min(eye_pts[:, 1]), np.max(eye_pts[:, 1])]


def get_pupil(frame, eye):
    """
    Находит координаты центра зрачка на переданном участке изображения с глазом.

    Параметры:
        frame (np.ndarray): Изображение глаза (фрейм), вырезанный из общего кадра.
        eye (list[int]): Координаты прямоугольника глаза [x_min, x_max, y_min, y_max].

    Возвращает:
        list[float]: [x, y] — координаты центра зрачка в глобальных координатах кадра.
                      Если зрачок не найден, возвращается [-1, -1].
    """
    if not (len(frame) and len(frame[0])):
        return [-1, -1]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for_yolo = cv2.merge([gray, gray, gray])
    results_yolo = yolomodel.predict(for_yolo, conf=0.3)
    if results_yolo[0].boxes and len(results_yolo[0].boxes) > 0:
        x1, y1, x2, y2 = results_yolo[0].boxes.xyxy[0].cpu().numpy()
        yolo_x = (x1 + x2) / 2 + eye[0]
        yolo_y = (y1 + y2) / 2 + eye[2]
        return [yolo_x, yolo_y]
    return [-1, -1]


tracking_enabled = True

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_h, frame_w, _ = frame.shape
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            left_eye_new = get_eye_frame(face_landmarks, LEFT_EYE_INDICES, frame_w, frame_h)
            if -1 not in left_eye_new:
                left_eye = [
                    int(left_eye_new[i] * beta + left_eye[i] * (1 - beta if left_eye[i] != -1 else 0))
                    for i in range(4)
                ]
            cv2.rectangle(frame, (left_eye[0], left_eye[2]), (left_eye[1], left_eye[3]), (255, 0, 0), 1)

            right_eye_new = get_eye_frame(face_landmarks, RIGHT_EYE_INDICES, frame_w, frame_h)
            if -1 not in right_eye_new:
                right_eye = [
                    int(right_eye_new[i] * beta + right_eye[i] * (1 - beta if right_eye[i] != -1 else 0))
                    for i in range(4)
                ]
            cv2.rectangle(frame, (right_eye[0], right_eye[2]), (right_eye[1], right_eye[3]), (255, 0, 0), 1)

            new_right_pupil = get_pupil(rgb_frame[right_eye[2]:right_eye[3], right_eye[0]:right_eye[1]], right_eye)
            if -1 not in new_right_pupil:
                right_pupil = [
                    int(new_right_pupil[i] * alpha + right_pupil[i] * (1 - alpha if right_pupil[i] != -1 else 0))
                    for i in range(2)
                ]
            cv2.circle(frame, (right_pupil[0], right_pupil[1]), 5, (0, 255, 0), -1)

            new_left_pupil = get_pupil(rgb_frame[left_eye[2]:left_eye[3], left_eye[0]:left_eye[1]], left_eye)
            if -1 not in new_left_pupil:
                left_pupil = [
                    int(new_left_pupil[i] * alpha + left_pupil[i] * (1 - alpha if left_pupil[i] != -1 else 0))
                    for i in range(2)
                ]
            cv2.circle(frame, (left_pupil[0], left_pupil[1]), 5, (0, 255, 0), -1)

            cv2.line(frame, (left_center[0], 0), (left_center[0], frame_h), (0, 0, 255), 1)
            cv2.line(frame, (0, left_center[1]), (frame_w, left_center[1]), (0, 0, 255), 1)

            eyelids = [face_landmarks.landmark[i] for i in [145, 159, 386, 374]]
            lips = [face_landmarks.landmark[i] for i in [13, 14]]

            if abs(eyelids[0].y - eyelids[1].y) < 0.006:
                pyautogui.click(button='left')
            if abs(eyelids[2].y - eyelids[3].y) < 0.006:
                pyautogui.click(button='right')

            tracking_enabled = abs(lips[0].y - lips[1].y) >= 0.006

            if tracking_enabled:
                if left_center[0] != -1 and abs(left_pupil[0] - left_center[0]) > delta:
                    screen_x += gamma * (1 if left_pupil[0] > left_center[0] else -1)
                if left_center[1] != -1 and abs(left_pupil[1] - left_center[1]) > delta:
                    screen_y += gamma * (1 if left_pupil[1] > left_center[1] else -1)
                pyautogui.moveTo(screen_x, screen_y)

    cv2.imshow('Eye Tracker', frame)
    key = cv2.waitKey(1) & 0xFF

    if key == 32:  # Пробел — установка центра глаз
        left_center = left_pupil
        right_center = right_pupil
    elif key == 27:  # Esc — выход
        break

cap.release()
cv2.destroyAllWindows()