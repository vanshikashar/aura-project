# src/detection/face_detection.py

import cv2

from utils.config import (
    FRAME_WIDTH,
    FRAME_HEIGHT,
    FACE_TOO_CLOSE_WIDTH,
    FACE_TOO_FAR_WIDTH,
)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    print("Face detection (OpenCV) started. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera not available.")
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            face_status = "no_face"
            distance_status = "unknown"

            for (x, y, w, h) in faces:
                if w > FACE_TOO_CLOSE_WIDTH:
                    distance_status = "too_close"
                    color = (0, 0, 255)
                elif w < FACE_TOO_FAR_WIDTH:
                    distance_status = "too_far"
                    color = (0, 255, 255)
                else:
                    distance_status = "ok"
                    color = (0, 255, 0)

                face_status = "face_detected"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, distance_status,
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 2)
                break

            cv2.putText(frame, "Face Detection (OpenCV)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Face: {face_status}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Distance: {distance_status}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

            cv2.imshow("Face Detection (OpenCV)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
