import torch
import numpy as np
import MinkowskiEngine as ME
from . import augment


class MinkCollateFn:

    def __init__(self):
        pass

    def __call__(self, batches):

        indices = [b["idx"] for b in batches]
        vox_1 = [b["vox_1"] for b in batches]
        vox_2 = [b["vox_2"] for b in batches]
        vox_feat_1 = np.vstack([b["vox_feat_1"] for b in batches])
        vox_feat_2 = np.vstack([b["vox_feat_2"] for b in batches])
        vox_1_cd_gt = np.vstack([b["vox_1_cd_gt"] for b in batches])
        vox_2_cd_gt = np.vstack([b["vox_2_cd_gt"] for b in batches])

        assert len(vox_1) == len(vox_feat_1) == len(vox_1_cd_gt)
        assert len(vox_2) == len(vox_feat_2) == len(vox_2_cd_gt)

        return {
            "indices": indices,
            "vox_1": ME.utils.batched_coordinates(vox_1),
            "vox_2": ME.utils.batched_coordinates(vox_2),
            "vox_feat_1": torch.from_numpy(vox_feat_1).float(),
            "vox_feat_2": torch.from_numpy(vox_feat_2).float(),
            "vox_1_cd_gt": torch.from_numpy(vox_1_cd_gt).float(),
            "vox_2_cd_gt": torch.from_numpy(vox_2_cd_gt).float(),
        }


def make_ME_collate_fn():
    return MinkCollateFn()
