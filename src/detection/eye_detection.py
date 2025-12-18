# src/detection/eye_detection.py

import cv2
import time

from utils.config import FRAME_WIDTH, FRAME_HEIGHT, EYE_BLINK_MIN_FRAMES


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
    )

    blink_count = 0
    no_eye_frames = 0
    eyes_prev_frame_present = False
    blinks_last_minute = []

    print("Eye detection (OpenCV) started. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera not available.")
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            eye_status = "no_face"
            blink_rate = 0

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                roi_gray = gray[y:y + h, x:x + w]
                roi_color = frame[y:y + h, x:x + w]

                eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
                eyes_present = len(eyes) > 0

                if eyes_present:
                    for (ex, ey, ew, eh) in eyes:
                        cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh),
                                      (255, 0, 0), 2)

                    eye_status = "open"

                    if (not eyes_prev_frame_present) and no_eye_frames >= EYE_BLINK_MIN_FRAMES:
                        blink_count += 1
                        blinks_last_minute.append(time.time())

                    eyes_prev_frame_present = True
                    no_eye_frames = 0
                else:
                    eye_status = "closed"
                    no_eye_frames += 1
                    eyes_prev_frame_present = False

                now = time.time()
                blinks_last_minute = [t for t in blinks_last_minute if now - t <= 60]
                blink_rate = len(blinks_last_minute)

                break  # first face only

            cv2.putText(frame, "Eye Detection (OpenCV)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Eye: {eye_status}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Blinks/min: {blink_rate}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

            cv2.imshow("Eye Detection (OpenCV)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
