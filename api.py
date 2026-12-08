import os
import uuid
from pathlib import Path

from PIL import Image

from youtube import video_pred
from image import image_pred

ALLOWED_VIDEO_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm"}
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def allowed_file(filename, accepted_extensions):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in accepted_extensions


def process_image(image, model="EfficientNetAutoAttB4", dataset="DFDC", threshold=0.5):
    temp_path = UPLOAD_DIR / f"image-{uuid.uuid4().hex}.jpg"
    try:
        with Image.open(image) as opened:
            opened.convert("RGB").save(temp_path, "JPEG")
        return image_pred(image_path=str(temp_path), model=model, dataset=dataset, threshold=threshold)
    except Exception as exc:
        return f"error: {exc}", -1
    finally:
        temp_path.unlink(missing_ok=True)


def process_video(video_path, model="EfficientNetAutoAttB4", dataset="DFDC", threshold=0.5, frames=50):
    try:
        return video_pred(video_path=video_path, model=model, dataset=dataset, threshold=threshold, frames=frames)
    except Exception as exc:
        return f"error: {exc}", -1
