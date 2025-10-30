import cv2
import time
import numpy as np
from datetime import datetime

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
video = cv2.VideoCapture(0)
time.sleep(1)

# parameters
alpha = 0.02  # running average weight (0.01-0.05). Larger = background updates faster
blur_size = (9, 9)
min_area_ratio = 0.0015  # fraction of frame area to treat as motion (tweak)
first_frame_f = None

face_start_time = None
face_present = False

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, blur_size, 0)

    if first_frame_f is None:
        first_frame_f = gray_blur.astype("float")
        continue

    # Update running background model
    cv2.accumulateWeighted(gray_blur, first_frame_f, alpha)
    background = cv2.convertScaleAbs(first_frame_f)

    # difference between current frame and background model
    delta = cv2.absdiff(background, gray_blur)
    _, thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)

    # morphological clean-up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_DILATE, kernel, iterations=2)

    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    motion_detected = False

    frame_area = frame.shape[0] * frame.shape[1]
    min_area = int(frame_area * min_area_ratio)

    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        motion_detected = True
        (x, y, w, h) = cv2.boundingRect(c)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Optional: Optical flow for more sensitive motion (uncomment to try)
    # Uncommenting optical flow will be slower but can detect subtle motion
    # prev = background
    # next = gray_blur
    # flow = cv2.calcOpticalFlowFarneback(prev, next, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    # mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
    # if np.mean(mag) > 0.5: motion_detected = True

    # face detection
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) > 0:
        if not face_present:
            face_present = True
            face_start_time = datetime.now()
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    else:
        if face_present:
            face_end_time = datetime.now()
            dwell_time = (face_end_time - face_start_time).seconds
            print(f"Person dwell time: {dwell_time} seconds")
            face_present = False
            face_start_time = None

    # display
    cv2.putText(frame, "MOTION DETECTED!" if motion_detected else "No Motion", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    if face_present and face_start_time:
        cv2.putText(frame, f"Dwell Time: {(datetime.now() - face_start_time).seconds}s", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Smart Surveillance", frame)
    # cv2.imshow("Thresh", thresh)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
