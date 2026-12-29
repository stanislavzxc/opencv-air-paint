import cv2
import numpy as np

cap = cv2.VideoCapture(0)

colors_down = np.array([0, 110, 50])
colors_up = np.array([179, 255, 255])
points = []

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)

    hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )
    
    mask = cv2.inRange(
        hsv,
        colors_down,
        colors_up
    )
  
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE        
    )
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) > 500:
            x,y,w,h = cv2.boundingRect(biggest)
            cx = x + w // 2
            cy = y + h // 2

            points.append((cx, cy))

            cv2.rectangle(
                frame,
                (x,y),
                (x+w, y+h),
                (0,255,0),
                3
            )
            cv2.circle(
                frame,
                (cx,cy),
                2,
                (0,100,150),
                -1
            )

    for i in range(1, len(points)):
        cv2.line(frame, points[i-1], points[i], (255,0,100), 4)
        

    
    cv2.imshow("paint", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()