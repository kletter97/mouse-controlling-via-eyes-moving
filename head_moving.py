import cv2
import mediapipe as mp
import pyautogui
import numpy as np

cam = cv2.VideoCapture(0)
face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False

alpha = 0.3
prev_x, prev_y = screen_w/2, screen_h/2

LEFT_INDICES = [474, 475, 476, 477]
RIGHT_INDICESS = [469, 470, 471, 472]
LEFT_EYE = [145, 159]

while True:
    _, frame = cam.read()
    if not _:
        break
        
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = face_mesh.process(rgb_frame)
    landmarks_points = output.multi_face_landmarks
    frame_h, frame_w, _ = frame.shape
    
    if landmarks_points:
        landmarks = landmarks_points[0].landmark
        
        iris_points = [landmarks[i] for i in LEFT_INDICES]
        iris_x = np.mean([p.x for p in iris_points])
        iris_y = np.mean([p.y for p in iris_points])
        
        # Преобразуем в координаты экрана с нормализацией
        screen_x = np.interp(iris_x, [0.3, 0.7], [0, screen_w])  # 0.2-0.8 - рабочий диапазон
        screen_y = np.interp(iris_y, [0.3, 0.5], [0, screen_h])  # 0.2-0.6 - рабочий диапазон
        
        # Сглаживание движений
        screen_x = prev_x * (1 - alpha) + screen_x * alpha
        screen_y = prev_y * (1 - alpha) + screen_y * alpha
        prev_x, prev_y = screen_x, screen_y
        
        # Двигаем курсор
        pyautogui.moveRel(screen_x, screen_y)
        
        # Отображение зрачка (для отладки)
        cv2.circle(frame, 
                  (int(iris_x * frame_w), int(iris_y * frame_h)), 
                  3, (0, 255, 0), -1)
        
        # Детект моргания
        left_eye = [landmarks[i] for i in LEFT_EYE]
        if (left_eye[0].y - left_eye[1].y) < 0.01:
            print("Click detected")
            pyautogui.click()
            pyautogui.sleep(0.5)
    
    cv2.imshow("Eye Mouse Controller", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC для выхода
        break

cam.release()
cv2.destroyAllWindows()