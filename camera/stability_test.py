import cv2
import time
from datetime import datetime
from config import get_camera_url

TEST_DURATION = 600
REPORT_INTERVAL = 60


def main():
    url = get_camera_url()

    print("Connecting to camera...")
    cap = cv2.VideoCapture(url)

    try:
        if not cap.isOpened():
            print("ERROR: Camera connection failed.")
            return 1

        print("Camera connected. Starting 10-minute test.")

        start = time.perf_counter()
        last_report = start
        total_frames = 0
        read_failures = 0
        interrupted = False

        while time.perf_counter() - start < TEST_DURATION:
            success, frame = cap.read()

            if not success:
                read_failures += 1
                interrupted = True
                print("ERROR: Stream read failed.")
                break

            total_frames += 1

            cv2.imshow("Camera Stability Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                interrupted = True
                print("Test stopped manually.")
                break

            now = time.perf_counter()

            if now - last_report >= REPORT_INTERVAL:
                elapsed = now - start
                fps = total_frames / elapsed

                print(
                    f"Elapsed: {elapsed:.0f}s | "
                    f"Frames: {total_frames} | "
                    f"Average FPS: {fps:.2f}"
                )

                last_report = now

        elapsed = time.perf_counter() - start
        average_fps = total_frames / elapsed if elapsed > 0 else 0

        print("\n===== STABILITY TEST RESULTS =====")
        print("Date:", datetime.now())
        print(f"Duration: {elapsed:.2f} seconds")
        print(f"Total frames: {total_frames}")
        print(f"Average FPS: {average_fps:.2f}")
        print(f"Read failures: {read_failures}")
        print(f"Interrupted: {interrupted}")
        print("==================================")

        return 1 if interrupted else 0

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())