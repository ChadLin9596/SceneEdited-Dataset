import scene_point_etk.scene_db as scene_db
from .wrappers import LidarImageCDWrapper, LidarLidarCDWrapper
from .collate import (
    make_ME_collate_fn,
    make_PTF_collate_fn,
    make_PTF_collate_fn2,
    make_torch_3Dpts_collate_fn,
)
from .dataset import SingleScene
from .dataset.misc.img_seq import _prepare_chunk_indices


def _list_pairs_from_file(file):

    with open(file, "r") as f:
        pairs = f.read().splitlines()
        pairs = [i.split() for i in pairs]
        pairs = [i if len(i) == 2 else (i[0], None) for i in pairs]
    return pairs


def list_train_pairs(file):

    _pairs = _list_pairs_from_file(file)

    pairs = []
    for scene_id, version in _pairs:
        if version is None:
            pairs.append((scene_id, version))
            continue

        valid_vs = scene_db.list_versions_by_scene_id(scene_id)
        if version not in valid_vs:
            continue

        pairs.append((scene_id, version))

    return pairs


def list_val_pairs(file):

    _pairs = _list_pairs_from_file(file)

    pairs = []
    for scene_id, version in _pairs:
        if version is None:
            raise ValueError("Evaluation cannot accept None version pairs")

        valid_vs = scene_db.list_versions_by_scene_id(scene_id)
        if version not in valid_vs:
            continue

        pairs.append((scene_id, version))

    return pairs
