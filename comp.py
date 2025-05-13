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

FACE_INDICES = [10, 338, 297, 332, 284, 251, 389, 356, 454, 366, 323, 401, 361, 435, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
RIGHT_EYE_INDICES = [33, 246, 161, 160, 159, 158, 157, 173, 7, 163, 144, 145, 153, 154, 155]
RIGHT_EYE_INDICES = [225, 224, 223, 222, 221, 189, 244, 233, 232, 231, 230, 229, 228, 31, 226, 113]
RIGHT_EYE_CENTER = 473
LEFT_EYE_INDICES = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
LEFT_EYE_INDICES = [441, 442, 443, 444, 445, 342, 446, 261, 448, 449, 450, 451, 452, 453, 464, 413]
LEFT_EYE_CENTER = 468

'''
left_eye, right_eye - координаты прямоугольников формата [x1, x2, y1, y2]
left_pupil, right_pupil - координаты зрачков, по одному числу на переменную
left_area, right_area - область движения зрачка (красные четырехугольники, определяющиеся при калибровке) в формате [[x, y] для 4 точек]

'''

def get_line(coords1, coords2): #на вход два массива формата [x, y], на выход коэффициенты a и b для прямой y=ax+b
    a = (coords2[1]-coords1[1])/(coords2[0]-coords1[0])
    return [a, coords1[1]-a*coords1[0]]

def get_position(line1, line2, x, y): #на вход line1, line2 вида [a, b] (из get_line()), x и y - координаты точки
    return (y - (line2[0]*x)-line2[1])/((line1[0]*x)-(line2[0]*x)+line1[1]-line2[1])

def get_relatives(eye, area, pupil): #на вход массивы форматов get_eye_frame() (напр. left_eye), calibrate() (напр. left_area) и get_pupil (напр. left_pupil)
    line_vert_1 = get_line(area[0], area[3])
    line_vert_2 = get_line(area[1], area[2])
    line_hor_1 = get_line(area[0], area[1])
    line_hor_2 = get_line(area[2], area[3])
    relative_1 = get_position(line_vert_1, line_vert_2, (pupil[0]-eye[0])/(eye[1]-eye[0]), (pupil[1]-eye[2])/(eye[3]-eye[2]))
    relative_2 = get_position(line_hor_1, line_hor_2, (eye[0]-eye[0])/(eye[1]-eye[0]), (pupil[1]-eye[2])/(eye[3]-eye[2]))
    return relative_1, relative_2

def get_eye_frame(face_landmarks, indices, frame_w, frame_h): #возвращает координаты прямоугольника глаза (н)
    eye_pts = np.array([[int(face_landmarks.landmark[i].x * frame_w), int(face_landmarks.landmark[i].y * frame_h)] for i in indices])
    return [np.min(eye_pts[:, 0]),
            np.max(eye_pts[:, 0]),
            np.min(eye_pts[:, 1]),
            np.max(eye_pts[:, 1])]


def get_pupil(landmarks, frame_w, frame_h, ind): #ищет центр зрачка (н)
    return [int(landmarks[ind].x * frame_w), int(landmarks[ind].y * frame_h)]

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
        text = "Посмотрите в " + ("верхний " if i<2 else "нижний ") + ("правый " if (i==1 or i==2) else "левый ") + "угол и нажмите ПРОБЕЛ"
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
            right_pupil = get_pupil(face_landmarks.landmark, frame_w, frame_h, RIGHT_EYE_CENTER)
            cv2.circle(frame, (right_pupil[0], right_pupil[1]), 5, (0, 255, 0), -1)
            left_pupil = get_pupil(face_landmarks.landmark, frame_w, frame_h, LEFT_EYE_CENTER)
            cv2.circle(frame, (left_pupil[0], left_pupil[1]), 5, (0, 255, 0), -1)
            cv2.line(frame, (0, 0), (100, 100), (0, 0, 255), 1)
            for i in range(4):
                cv2.line(
                    frame, 
                    (int(left_area[i%4][0]*(left_eye[1]-left_eye[0])+left_eye[0]), int(left_area[i%4][1]*(left_eye[3]-left_eye[2])+left_eye[2])), 
                    (int(left_area[(i+1)%4][0]*(left_eye[1]-left_eye[0])+left_eye[0]), int(left_area[(i+1)%4][1]*(left_eye[3]-left_eye[2])+left_eye[2])), 
                    (0, 0, 255), 1)
            for i in range(4):
                cv2.line(
                    frame, 
                    (int(right_area[i%4][0]*(right_eye[1]-right_eye[0])+right_eye[0]), int(right_area[i%4][1]*(right_eye[3]-right_eye[2])+right_eye[2])), 
                    (int(right_area[(i+1)%4][0]*(right_eye[1]-right_eye[0])+right_eye[0]), int(right_area[(i+1)%4][1]*(right_eye[3]-right_eye[2])+right_eye[2])), 
                    (0, 0, 255), 1)
            rel_left_x, rel_left_y = get_relatives(left_eye, left_area, left_pupil)
            rel_right_x, rel_right_y = get_relatives(right_eye, right_area, right_pupil)

            screen_x = ((rel_left_x + rel_right_x)/2) * screen_w
            screen_y = ((rel_left_y + rel_right_y)/2) * screen_h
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
