import functools
import torch
from torch.utils.model_zoo import load_url

from blazeface import FaceExtractor, BlazeFace, VideoReader
from architectures import fornet, weights
from isplutils import utils


@functools.lru_cache(maxsize=8)
def _load_video_model(model_name, dataset):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_url = weights.weight_url[f"{model_name}_{dataset}"]
    net = getattr(fornet, model_name)().eval().to(device)
    net.load_state_dict(load_url(model_url, map_location=device, check_hash=True))
    facedet = BlazeFace().to(device)
    facedet.load_weights("blazeface/blazeface.pth")
    facedet.load_anchors("blazeface/anchors.npy")
    return net, facedet, device


def video_pred(threshold=0.5, model="EfficientNetAutoAttB4", dataset="DFDC", frames=50, video_path=""):
    if not video_path:
        raise ValueError("No video was provided")

    net, facedet, device = _load_video_model(model, dataset)
    videoreader = VideoReader(verbose=False)
    video_read_fn = lambda path: videoreader.read_frames(path, num_frames=max(1, int(frames)))
    face_extractor = FaceExtractor(video_read_fn=video_read_fn, facedet=facedet)

    sampled_frames = face_extractor.process_video(video_path)
    faces = [frame["faces"][0] for frame in sampled_frames if frame.get("faces")]
    if not faces:
        raise ValueError("No faces could be detected in this video.")

    transf = utils.get_transformer("scale", 224, net.get_normalizer(), train=False)
    tensors = torch.stack([transf(image=face)["image"] for face in faces])
    with torch.no_grad():
        probabilities = torch.sigmoid(net(tensors.to(device))).cpu().numpy().flatten()

    probability = float(probabilities.mean())
    return ("fake" if probability >= threshold else "real", probability)
