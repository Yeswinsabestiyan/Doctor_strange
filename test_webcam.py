"""Webcam test script for Doctor Strange project."""
import cv2


def test_webcam():
    """Open webcam and display live feed. Press 'q' to quit."""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not open webcam. Please check:")
        print("  - Webcam is connected and not in use by another application")
        print("  - Camera permissions are granted")
        print("  - Correct camera index (try 0, 1, 2...)")
        return False

    print("Webcam opened successfully. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to capture frame")
                break

            cv2.imshow('Doctor Strange - Webcam Test', frame)

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released and windows closed.")

    return True


if __name__ == "__main__":
    test_webcam()