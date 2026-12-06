"""Stage 7a - PRIVACY: blur faces before frames leave the pipeline (GDPR / DPDP-friendly datasets).
Uses OpenCV's bundled Haar cascade (no extra download). Swap for a stronger detector
(e.g. YuNet / RetinaFace) if you need higher recall."""
import cv2


class FaceBlurrer:
    def __init__(self, cfg):
        path = cfg["privacy"].get("cascade_path") or (
            getattr(getattr(cv2, "data", None), "haarcascades", "") + "haarcascade_frontalface_default.xml")
        self.det = cv2.CascadeClassifier(path)
        if self.det.empty():
            raise RuntimeError(f"face cascade not found at {path} (OpenCV 5 wheels dropped it: pin opencv-python-headless<5 or set privacy.cascade_path)")
        self.min_size = cfg["privacy"]["face_min_size_px"]

    def __call__(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(self.min_size, self.min_size))
        for (x, y, w, h) in faces:
            pad = int(0.15 * max(w, h))
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
            roi = img[y0:y1, x0:x1]
            k = max(15, (max(w, h) // 3) | 1)
            img[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
        return img, len(faces)
