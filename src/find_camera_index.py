# src/find_camera_index.py

import cv2

def test_camera(idx: int):
    print(f"\n==============================")
    print(f"🔍 Testing camera index {idx}")
    print("A window will open if this camera works.")
    print("Look at the video and press 'q' to close this camera.")
    print("==============================\n")

    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"❌ Could not open camera index {idx}")
        return

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"⚠ Camera index {idx} opened but no frames.")
            break

        # Show index on screen
        cv2.putText(
            frame,
            f"Camera index {idx}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2,
        )

        cv2.imshow(f"Camera {idx} - press 'q' to close", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Finished testing camera index {idx}")


def main():
    print("This script will help you find which camera index is your EXTERNAL webcam.\n")
    print("For each working index, a window will open showing the video.")
    print("Look which one is your USB/external webcam, and note its index.\n")

    # Test indices 0..5 (you can change range if needed)
    for i in range(5):
        test_camera(i)

    print("\nDone scanning.")
    print("👉 Use the index where you saw your external webcam in config.py (CAMERA_INDEX).")


if __name__ == "__main__":
    main()
