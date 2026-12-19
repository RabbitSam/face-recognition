import sys
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
from PIL import Image

from app.preprocess import detect_largest_face

WINDOW_NAME: str = "Camera: SPACE = capture, ESC = cancel"
IMAGE_FILE_TYPES: list[tuple[str, str]] = [
    ("Images", "*.png *.jpg *.jpeg *.bmp *.webp"),
    ("All files", "*.*"),
]


def find_camera_index(max_index: int = 3) -> int | None:
    """Return the first camera index that opens and delivers a frame, or None."""
    backend: int = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY   # DirectShow is much faster to open on Windows
    for index in range(max_index):
        capture = cv2.VideoCapture(index, backend)
        try:
            if not capture.isOpened():
                continue
            frame_ok: bool = False
            for _ in range(5):                         # the first frames are often black while the sensor warms up
                frame_ok, frame = capture.read()
            if frame_ok and frame is not None:
                return index
        finally:
            capture.release()
    return None


def capture_from_camera(camera_index: int, detect_every_frames: int = 3) -> Image.Image | None:
    """Live preview with the detected face boxed. SPACE returns the frame, ESC or closing the window returns None."""
    backend: int = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_index, backend)
    if not capture.isOpened():
        return None

    face_box: tuple[int, int, int, int] | None = None
    frame_count: int = 0
    captured: Image.Image | None = None
    try:
        while True:
            frame_ok, frame_bgr = capture.read()
            if not frame_ok or frame_bgr is None:
                break

            if frame_count % detect_every_frames == 0:            # detecting on every frame is wasteful
                face_box = detect_largest_face(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
            frame_count += 1

            preview: np.ndarray = frame_bgr.copy()
            if face_box is not None:
                x, y, width, height = face_box
                cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 255, 0), 2)
            message: str = "face found" if face_box is not None else "no face found"
            cv2.putText(preview, message, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if face_box is not None else (0, 0, 255), 2)
            cv2.imshow(WINDOW_NAME, cv2.flip(preview, 1))        # mirrored preview feels natural; the capture is not mirrored

            key: int = cv2.waitKey(1) & 0xFF
            if key == 32:                                         # SPACE
                captured = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                break
            if key == 27:                                         # ESC
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:   # the window's X button
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return captured


def pick_image_file() -> str | None:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)                             # keep the dialog from hiding behind other windows
    path: str = filedialog.askopenfilename(title="Choose an image", filetypes=IMAGE_FILE_TYPES)
    root.destroy()
    return path or None


def get_input_image() -> Image.Image | str | None:
    """Camera if one works, otherwise (or if the capture is cancelled) a file dialog.

    Returns a PIL image (from the camera), a file path (from the dialog), or None if the user chose nothing.
    """
    camera_index: int | None = find_camera_index()
    if camera_index is not None:
        print(f"camera found at index {camera_index}")
        captured: Image.Image | None = capture_from_camera(camera_index)
        if captured is not None:
            return captured
        print("no capture taken, falling back to file selection")
    else:
        print("no camera found, choose a file")
    return pick_image_file()