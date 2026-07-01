import gc
import torch
import numpy as np
import depth_anything_3.api

MODEL = {}


def get_model(_key):
    global MODEL

    if _key not in MODEL:
        model = depth_anything_3.api.DepthAnything3.from_pretrained(_key)
        model.eval().cuda()
        MODEL[_key] = model
    return MODEL[_key]


def clear_model():
    global MODEL
    if len(MODEL) > 0:
        del MODEL
        MODEL = {}
        gc.collect()
        torch.cuda.empty_cache()


def inference_depth(images):

    key = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"

    if not isinstance(images, list) and len(images.shape) == 3:
        images = [images]

    elif isinstance(images, np.ndarray) and len(images.shape) == 4:
        images = [img for img in images]

    assert isinstance(images, list)
    images = [i[..., :3] for i in images]

    inputs = []
    for img in images:

        if isinstance(img, torch.Tensor):
            img = img.cpu().permute(1, 2, 0).numpy()

        assert isinstance(img, np.ndarray)

        if np.max(img) <= 1.0:
            img = (img * 255).astype(np.uint8)

        inputs.append(img)

    preds = []
    with torch.no_grad():

        for img in inputs:
            pred = get_model(key).inference([img], process_res=img.shape[1])
            preds.append(pred.depth[0])

    return preds


def inference_sky(images):

    key = "depth-anything/DA3METRIC-LARGE"

    if not isinstance(images, list) and len(images.shape) == 3:
        images = [images]

    elif isinstance(images, np.ndarray) and len(images.shape) == 4:
        images = [img for img in images]

    assert isinstance(images, list)
    images = [i[..., :3] for i in images]

    inputs = []
    for img in images:

        if isinstance(img, torch.Tensor):
            img = img.cpu().permute(1, 2, 0).numpy()

        assert isinstance(img, np.ndarray)

        if np.max(img) <= 1.0:
            img = (img * 255).astype(np.uint8)

        inputs.append(img)

    preds = []
    with torch.no_grad():

        for img in inputs:
            pred = get_model(key).inference([img], process_res=img.shape[1])
            preds.append(pred.sky[0])

    return preds
