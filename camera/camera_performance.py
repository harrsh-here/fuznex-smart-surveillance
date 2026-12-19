import cv2
import time
from config import get_camera_url

TEST_DURATION = 30


def main():
    url = get_camera_url()
    cap = cv2.VideoCapture(url)

    try:
        if not cap.isOpened():
            print("ERROR: Camera connection failed.")
            return 1

        print(f"Camera connected. Testing for {TEST_DURATION} seconds.")

        start = time.perf_counter()
        frames = 0
        read_failures = 0

        while time.perf_counter() - start < TEST_DURATION:
            success, frame = cap.read()

            if not success:
                read_failures += 1
                print("ERROR: Frame read failed.")
                break

            frames += 1

        elapsed = time.perf_counter() - start
        average_fps = frames / elapsed if elapsed > 0 else 0

        print("\n===== CAMERA PERFORMANCE RESULTS =====")
        print(f"Duration: {elapsed:.2f} seconds")
        print(f"Frames received: {frames}")
        print(f"Average FPS: {average_fps:.2f}")
        print(f"Read failures: {read_failures}")
        print("======================================")

        return 1 if read_failures else 0

    finally:
        cap.release()


if __name__ == "__main__":
    raise SystemExit(main())