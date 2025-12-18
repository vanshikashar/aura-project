# src/detection/emotion_detection.py

import time
import cv2

try:
    from fer import FER
    FER_AVAILABLE = True
except ImportError:
    FER_AVAILABLE = False
    print("[EmotionDetector] FER library not available. Emotion will be 'unknown'.")


class EmotionDetector:
    """
    Lightweight emotion detector using FER.
    - Runs at a slower interval (every few seconds) to reduce CPU load.
    - Converts BGR (OpenCV) frame to RGB before detection.
    - Returns {'emotion': str, 'score': float}
    """

    def __init__(self, interval: float = 3.0):
        self.interval = interval
        self.last_run_time = 0.0
        self.last_emotion = {"emotion": "unknown", "score": 0.0}

        if FER_AVAILABLE:
            # mtcnn=True uses MTCNN face detector; if it is too slow, change to mtcnn=False
            try:
                self.detector = FER(mtcnn=True)
                print("[EmotionDetector] FER initialized with MTCNN.")
            except Exception as e:
                print("[EmotionDetector] Error initializing FER with MTCNN:", e)
                print("[EmotionDetector] Falling back to FER without MTCNN.")
                self.detector = FER(mtcnn=False)
        else:
            self.detector = None

    def process_frame(self, frame):
        """
        frame: BGR image from OpenCV.
        Returns last known emotion dict:
            { 'emotion': 'happy', 'score': 0.87 }
        """
        # If FER not available, keep returning last_emotion (unknown)
        if not FER_AVAILABLE or self.detector is None:
            return self.last_emotion

        now = time.time()
        # Run only every self.interval seconds to save CPU
        if now - self.last_run_time < self.interval:
            return self.last_emotion

        self.last_run_time = now

        # Resize to smaller size for faster processing
        small_bgr = cv2.resize(frame, (320, 240))

        # VERY IMPORTANT: convert BGR → RGB for FER
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

        try:
            detections = self.detector.detect_emotions(small_rgb)
        except Exception as e:
            print("[EmotionDetector] Error during detect_emotions:", e)
            return self.last_emotion

        if not detections:
            # No face detected
            self.last_emotion = {"emotion": "unknown", "score": 0.0}
            return self.last_emotion

        # Take first face only
        emo_dict = detections[0].get("emotions", {})
        if not emo_dict:
            self.last_emotion = {"emotion": "unknown", "score": 0.0}
            return self.last_emotion

        # Pick emotion with highest probability
        emotion = max(emo_dict, key=emo_dict.get)
        score = float(emo_dict[emotion])

        self.last_emotion = {"emotion": emotion, "score": score}
        return self.last_emotion


def main():
    cap = cv2.VideoCapture(0)
    emo = EmotionDetector(interval=2.0)
    print("Emotion detection test. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            info = emo.process_frame(frame)

            txt = f"Emotion: {info['emotion']} ({info['score']:.2f})"
            cv2.putText(
                frame, txt, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )

            cv2.imshow("Emotion Detector Test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
