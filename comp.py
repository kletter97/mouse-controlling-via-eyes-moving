import cv2
import pyautogui
import mediapipe as mp
import numpy as np

pyautogui.FAILSAFE = False

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
flag = 1

screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0)

RIGHT_EYE_INDICES = [33, 246, 161, 160, 159, 158, 157, 173, 7, 163, 144, 145, 153, 154, 155]
RIGHT_EYE_CENTER = 473
LEFT_EYE_INDICES =  [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
LEFT_EYE_CENTER = 468

'''
left_eye, right_eye - координаты прямоугольников формата [x1, x2, y1, y2]
left_pupil_x (и прочие) - координаты зрачков, по одному числу на переменную
left_area, right_area - область движения зрачка (красные четырехугольники, определяющиеся при калибровке) в формате [[x, y] для 4 точек]

'''

def get_line(coords): #на вход массив формата [[x1, y1], [x2, y2]], на выход коэффициенты a и b для прямой y=ax+b
    a = (coords[1][1]-coords[0][1])/(coords[1][0]-coords[0][0])
    return [a, coords[0][1]-a*coords[0][0]]

def get_position(line1, line2, x, y): #на вход line1, line2 вида [a, b] (из get_line()), x и y - координаты точки
    return (y - (line2[0]*x)-line2[1])/((line1[0]*x)-(line2[0]*x)+line1[1]-line2[1])

def get_eye_frame(face_landmarks, indices, frame_w, frame_h): #возвращает координаты прямоугольника глаза (н)
    eye_pts = np.array([[int(face_landmarks.landmark[i].x * frame_w), int(face_landmarks.landmark[i].y * frame_h)] for i in indices])
    return [np.min(eye_pts[:, 0]),
            np.max(eye_pts[:, 0]),
            np.min(eye_pts[:, 1]),
            np.max(eye_pts[:, 1])]


def get_pupil(landmarks, frame_w, frame_h, ind): #ищет центр зрачка (н)
    return int(landmarks[ind].x * frame_w), int(landmarks[ind].y * frame_h)

def detect_pupil(image): #ищет зрачок в глазу (д)
    inv = cv2.bitwise_not(image)
    kernel = np.ones((2,2),np.uint8)
    erosion = cv2.erode(inv,kernel,iterations = 1)
    border = 200
    cnts = []
    while len(cnts) == 0:
        _,thresh1 = cv2.threshold(erosion,border,255,cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(thresh1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        border -= 5
    c = max(cnts, key = cv2.contourArea)
    (x,y),radius = cv2.minEnclosingCircle(c)
    center = (int(x),int(y))
    radius = int(radius)
    cv2.circle(image,center,radius,(255,255,255),2)
    print(center[0], center[1])
    return center[0], center[1]

def calibrate():
    left_area, right_area = [[0, 0] for i in range(4)], [[0, 0] for i in range(4)]
    for i in range(4):
        text = "Посмотрите в " + ("верхний " if i<2 else "нижний ") + ("правый " if i%2 else "левый ") + "угол и нажмите ПРОБЕЛ"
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
                    left_eye = get_eye_frame(face_landmarks, RIGHT_EYE_INDICES, frame_w, frame_h)
                    cv2.rectangle(frame, (left_eye[0], left_eye[2]), (left_eye[1], left_eye[3]), (255, 0, 0), 1)
                    right_eye = get_eye_frame(face_landmarks, LEFT_EYE_INDICES, frame_w, frame_h)
                    cv2.rectangle(frame, (right_eye[0], right_eye[2]), (right_eye[1], right_eye[3]), (255, 0, 0), 1)
                    right_pupil_x, right_pupil_y = get_pupil(face_landmarks.landmark, frame_w, frame_h, RIGHT_EYE_CENTER)
                    cv2.circle(frame, (right_pupil_x, right_pupil_y), 5, (0, 255, 0), -1)
                    left_pupil_x, left_pupil_y = get_pupil(face_landmarks.landmark, frame_w, frame_h, LEFT_EYE_CENTER)
                    cv2.circle(frame, (left_pupil_x, left_pupil_y), 5, (0, 255, 0), -1)

            cv2.putText(
                img=frame,                  # кадр, на который выводим текст
                text=text,       # сам текст
                org=(50, 50),               # координаты (x, y) текста на экране
                fontFace=cv2.FONT_HERSHEY_COMPLEX,  # шрифт
                fontScale=2,                # масштаб текста
                color=(255, 255, 255),          # цвет текста (в формате BGR)
                thickness=2                # толщина линий
            )
            cv2.imshow('Eye Tracker', frame)
            if cv2.waitKey(1) & 0xFF == 32:
                left_area[i][0] = (left_pupil_x - left_eye[0])/(left_eye[1] - left_eye[0])
                print(left_pupil_x - left_eye[0])
                print(left_eye[1] - left_eye[0])
                left_area[i][1] = (left_pupil_y - left_eye[2])/(left_eye[3] - left_eye[2])
                right_area[i][0] = (right_pupil_x - right_eye[0])/(right_eye[1] - right_eye[0])
                right_area[i][1] = (right_pupil_y - right_eye[2])/(right_eye[3] - right_eye[2])
                break
    return left_area, right_area

left_area, right_area = calibrate()
print(left_area, right_area)

while True: #основной цикл работы с вебкой
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_h, frame_w, _ = frame.shape
    results = face_mesh.process(rgb_frame)
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            left_eye = get_eye_frame(face_landmarks, RIGHT_EYE_INDICES, frame_w, frame_h)
            cv2.rectangle(frame, (left_eye[0], left_eye[2]), (left_eye[1], left_eye[3]), (255, 0, 0), 1)
            right_eye = get_eye_frame(face_landmarks, LEFT_EYE_INDICES, frame_w, frame_h)
            cv2.rectangle(frame, (right_eye[0], right_eye[2]), (right_eye[1], right_eye[3]), (255, 0, 0), 1)
            right_pupil_x, right_pupil_y = get_pupil(face_landmarks.landmark, frame_w, frame_h, RIGHT_EYE_CENTER)
            cv2.circle(frame, (right_pupil_x, right_pupil_y), 5, (0, 255, 0), -1)
            left_pupil_x, left_pupil_y = get_pupil(face_landmarks.landmark, frame_w, frame_h, LEFT_EYE_CENTER)
            cv2.circle(frame, (left_pupil_x, left_pupil_y), 5, (0, 255, 0), -1)
            for i in range(3):
                cv2.line(
                    frame, 
                    (int(left_area[i][0]*(left_eye[1]-left_eye[0])+left_eye[0]), int(left_area[i][1]*(left_eye[3]-left_eye[2])+left_eye[2])), 
                    (int(left_area[i+1][0]*(left_eye[1]-left_eye[0])+left_eye[0]), int(left_area[i+1][1]*(left_eye[3]-left_eye[2])+left_eye[2])), 
                    (0, 0, 255), 1)
            for i in range(3):
                cv2.line(
                    frame, 
                    (right_area[i][0]*(right_eye[1]-right_eye[0])+right_eye[0], right_area[i][1]*(right_eye[3]-right_eye[2])+right_eye[2]), 
                    (right_area[i+1][0]*(right_eye[1]-right_eye[0])+right_eye[0], right_area[i+1][1]*(right_eye[3]-right_eye[2])+right_eye[2]), 
                    (0, 0, 255), 1)

            left_x = (left_pupil_x - left_eye[0])/(left_eye[1] - left_eye[0])
            right_x = (right_pupil_x - right_eye[0])/(right_eye[1] - right_eye[0])
            left_y = (left_pupil_y - left_eye[2])/(left_eye[3] - left_eye[2])
            right_y = (right_pupil_y - right_eye[2])/(right_eye[3] - right_eye[2])
            screen_x = ((left_x + right_x)/2) * screen_w
            screen_y = ((left_y + right_y)/2) * screen_h
            if flag: pyautogui.moveRel(screen_x, screen_y)

            # Переместим курсор
            #screen_x = screen_w * eye_x / frame_w
            #screen_y = screen_h * eye_y / frame_h
            #pyautogui.moveTo(screen_x, screen_y)

    cv2.imshow('Eye Tracker', frame)
    if cv2.waitKey(1) & 0xFF == 32:
        flag = not(flag)
    elif cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
