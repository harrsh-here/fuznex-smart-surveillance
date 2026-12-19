import cv2
from config import get_camera_url


def main():
    url = get_camera_url()
    cap = cv2.VideoCapture(url)

    try:
        if not cap.isOpened():
            print("ERROR: Cannot open camera stream.")
            return 1

        print("Camera connected.")

        while True:
            success, frame = cap.read()

            if not success:
                print("ERROR: Could not read a frame.")
                return 1

            cv2.imshow("Phone Camera", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        return 0

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())