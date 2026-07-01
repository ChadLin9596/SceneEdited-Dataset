import torch
import numpy as np
import MinkowskiEngine as ME
from . import augment


class MinkCollateFn:

    def __init__(
        self,
        shift_range=[0, 0, 0],
        rotation_ks=[0, 1, 2, 3],
    ):
        self.shift_range = shift_range
        self.rotation_ks = rotation_ks

    def __call__(self, batches):

        shift_range = self.shift_range
        rotation_ks = self.rotation_ks

        rotation_k = int(np.random.choice(rotation_ks))
        shift = np.array(shift_range)
        shift = np.random.uniform(-shift, shift, size=(1, 3))
        shift = shift.astype(np.int32)

        vox_1s = []
        vox_2s = []
        for sample in batches:

            vox_1 = sample["vox_1"]
            vox_2 = sample["vox_2"]

            # rotation augmentation
            center = np.min(vox_1, axis=0) + np.max(vox_1, axis=0)
            center = center // 2

            vox_1 = augment._apply_rotation(vox_1, rotation_k, center)
            vox_2 = augment._apply_rotation(vox_2, rotation_k, center)

            # shift the second vox only to create unalign scenario
            vox_2 = vox_2 + shift

            vox_1s.append(vox_1)
            vox_2s.append(vox_2)

        indices = [b["idx"] for b in batches]
        vox_1 = ME.utils.batched_coordinates(vox_1s)
        vox_2 = ME.utils.batched_coordinates(vox_2s)
        vox_feat_1 = np.vstack([b["vox_feat_1"] for b in batches])
        vox_feat_2 = np.vstack([b["vox_feat_2"] for b in batches])
        vox_1_cd_gt = np.vstack([b["vox_1_cd_gt"] for b in batches])
        vox_2_cd_gt = np.vstack([b["vox_2_cd_gt"] for b in batches])

        assert len(vox_1) == len(vox_feat_1) == len(vox_1_cd_gt)
        assert len(vox_2) == len(vox_feat_2) == len(vox_2_cd_gt)

        return {
            "indices": indices,
            "vox_1": vox_1,
            "vox_2": vox_2,
            "vox_feat_1": torch.from_numpy(vox_feat_1).float(),
            "vox_feat_2": torch.from_numpy(vox_feat_2).float(),
            "vox_1_cd_gt": torch.from_numpy(vox_1_cd_gt).float(),
            "vox_2_cd_gt": torch.from_numpy(vox_2_cd_gt).float(),
        }


def make_ME_collate_fn(
    shift_range=[0, 0, 0],
    rotation_ks=[0, 1, 2, 3],
):
    return MinkCollateFn(
        shift_range=shift_range,
        rotation_ks=rotation_ks,
    )
