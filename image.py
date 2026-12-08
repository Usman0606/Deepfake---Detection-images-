import torch
from torch.utils.model_zoo import load_url
from PIL import Image
import functools

from blazeface import FaceExtractor, BlazeFace
from architectures import fornet, weights
from isplutils import utils


@functools.lru_cache(maxsize=8)
def _load_model(model_name, dataset):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_url = weights.weight_url[f"{model_name}_{dataset}"]
    net = getattr(fornet, model_name)().eval().to(device)
    net.load_state_dict(load_url(model_url, map_location=device, check_hash=True))
    facedet = BlazeFace().to(device)
    facedet.load_weights("blazeface/blazeface.pth")
    facedet.load_anchors("blazeface/anchors.npy")
    return net, facedet, device


def image_pred(threshold=0.5, model="EfficientNetAutoAttB4", dataset="DFDC", image_path=""):
    if not image_path:
        raise ValueError("No image was provided")

    net, facedet, device = _load_model(model, dataset)
    face_extractor = FaceExtractor(facedet=facedet)

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable image") from exc

    detected = face_extractor.process_image(img=image)
    faces = detected.get("faces", [])
    if not faces:
        raise ValueError("No face could be detected. Try a clear, front-facing photo.")

    transf = utils.get_transformer("scale", 224, net.get_normalizer(), train=False)
    tensors = torch.stack([transf(image=face)["image"] for face in faces])
    with torch.no_grad():
        probabilities = torch.sigmoid(net(tensors.to(device))).cpu().numpy().flatten()

    probability = float(probabilities.mean())
    return ("fake" if probability >= threshold else "real", probability)

