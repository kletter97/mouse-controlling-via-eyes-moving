import cv2
import numpy as np
from pynput.mouse import Controller as mouseController
from screeninfo import get_monitors

for monitor in get_monitors():
    if monitor.is_primary:
        screen = monitor
screen_w = screen.width
screen_h = screen.height

k = 0.1         #скорость перемещения курсора
alpha = 0.1     #сила сглаживания
mode = 0        #режим (0 - мышь двигается, 1 - нет)
xm = 0          #координата X верхнего угла квадрата глаза (синий квадрат на видео)
ym = 0          #координата Y верхнего угла квадрата глаза (синий квадрат на видео)
hm = 0          #длина квадрата глаза (синий квадрат на видео)
wm = 0          #ширина квадрата глаза (синий квадрат на видео)
head_x = 0      #координата X центра квадрата головы (зеленый квадрат на видео)
head_y = 0      #координата Y центра квадрата головы (зеленый квадрат на видео)
eye_x = 0       #координата X зрачка относительно головы
eye_y = 0       #координата Y зрачка относительно головы
track_x = 0     #координата X центра зрачка (красная вертикальная линия)
track_y = 0     #координата Y центра зрачка (красная горизонтальная линия)
zero_x = 0      #координата X нулевого положения зрачка (белая вертикальная линия)
zero_y = 0      #координата Y нулевого положения зрачка (белая горизонтальная линия)

EyeCascade = cv2.CascadeClassifier('haarcascade_eye_ext.xml')
HeadCascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, screen_w)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, screen_h)

mouse = mouseController()
(mouse_x, mouse_y) = mouse.position

def detect_pupil(image):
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


while True:
    (mouse_x, mouse_y) = mouse.position
    ret, frame = cap.read()
    frame_show = frame.copy()
    cv2.line(frame_show, (0, int(track_y+ym)), (screen_w, int(track_y+ym)), (0,0,255), 2)
    cv2.line(frame_show, (int(track_x+xm), 0), (int(track_x+xm), screen_h), (0,0,255), 2)
    cv2.line(frame_show, (0, int(zero_y+head_y)), (screen_w, int(zero_y+head_y)), (255,255,255), 2)
    cv2.line(frame_show, (int(zero_x+head_x), 0), (int(zero_x+head_x), screen_h), (255,255,255), 2)
    if not(ret):
        break
        
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    eyes = EyeCascade.detectMultiScale(frame, scaleFactor=6.3, minNeighbors=7)
    heads = HeadCascade.detectMultiScale(frame, scaleFactor=1.5, minNeighbors=4)

    for (x, y, w, h) in heads:
        if w == max(w for (x, y, w, h) in heads):
            cv2.rectangle(frame_show, (x, y), (x+w, y+h), (0, 255, 0), 2)
            head_x = (x+w/2)*alpha + head_x*(1-alpha)
            head_y = (y+h/2)*alpha + head_y*(1-alpha)
        else: cv2.rectangle(frame_show, (x, y), (x+w, y+h), (255, 255, 255), 2)

    cv2.line(frame_show, (0, int(head_y)), (screen_w, int(head_y)), (0,255,0), 2)
    cv2.line(frame_show, (int(head_x), 0), (int(head_x), screen_h), (0,255,0), 2)

    for (x, y, w, h) in eyes:
        cv2.rectangle(frame_show, (x, y), (x+w, y+h), (255, 0, 0), 2)
        if x < head_x and w > 0 and h > 0: (xm, ym, wm, hm) = (x, y, w, h)

    if len(eyes):
        crop = frame[ym:(ym+hm), xm:(xm+wm)]
        try: 
            old_ex, old_ey = eye_x, eye_y
            eye_x, eye_y = detect_pupil(crop)
            track_x, track_y = eye_x, eye_y
            eye_x = abs(eye_x + xm - head_x)
            eye_y = abs(eye_y + xm - head_y)
        except: pass

    if mode: mouse.position = ((mouse_x+(eye_x-zero_x)*k)*alpha + mouse_x*(1-alpha), (mouse_y+(eye_y-zero_y)*k)*alpha + mouse_y*(1-alpha))

    cv2.imshow('Eye Tracking', frame_show)
    
    pressed_key = cv2.waitKey(1)
    if pressed_key == ord('q'):
        break                               #закрытие программы на кнопку Q
    if pressed_key == ord('w'):
        mode = not mode                     #включение или выключение управления мышью глазами на кнопку W
    if pressed_key == ord('e'):
        zero_x = track_x + xm - head_x      #установка нулевого положения зрачка (калибровка) на кнопку E
        zero_y = track_y + ym - head_y

cap.release()
cv2.destroyAllWindows()