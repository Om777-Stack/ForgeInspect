r"""
grab_photos.py

Take still photos with the USB webcam and save them into a folder.
It does not use the GPU or any model, so it is safe to run while training.

Run from the project folder:
  D:\project\conda\envs\steeldefect\python.exe grab_photos.py real_data_test\not_steel\normal

Keys:  Space = take a photo     q or Esc = quit
Optional second argument = camera number (default 0).
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

WIN = "grab_photos"


def main():
    if len(sys.argv) < 2:
        print("Usage: python grab_photos.py <folder> [camera_number]")
        print("Example: python grab_photos.py real_data_test\\not_steel\\normal")
        sys.exit(1)
    folder = Path(sys.argv[1])
    cam = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, frame = cap.read()
    if not ok:
        print("Cannot read from camera number %d. Close other apps that use the webcam and try again." % cam)
        sys.exit(1)
    print("Camera %d opened, frame size %dx%d" % (cam, frame.shape[1], frame.shape[0]))
    print("Saving into: %s" % folder)

    saved = 0
    flash_until = 0.0
    frames = 0
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost the camera.")
            break
        shown = frame.copy()
        cv2.putText(shown, "saved %d   |   space = photo   q = quit" % saved, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        if time.time() < flash_until:
            cv2.rectangle(shown, (0, 0), (shown.shape[1] - 1, shown.shape[0] - 1), (255, 255, 255), 8)
        cv2.imshow(WIN, shown)
        k = cv2.waitKey(1) & 0xFF
        frames += 1
        if k in (ord("q"), 27):
            break
        if k == 32:
            name = time.strftime("%Y%m%d-%H%M%S") + "-%03d.jpg" % int((time.time() % 1) * 1000)
            good, buf = cv2.imencode(".jpg", frame)
            if good:
                buf.tofile(str(folder / name))
                saved += 1
                flash_until = time.time() + 0.15
        if frames > 10 and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cap.release()
    cv2.destroyAllWindows()
    print("Saved %d photos into %s" % (saved, folder))


main()
