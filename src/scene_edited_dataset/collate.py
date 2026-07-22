import torch
import torch_geometric.data
import numpy as np
import MinkowskiEngine as ME


class MinkCollateFn:

    def __call__(self, batches):

        indices = [b["idx"] for b in batches]
        vox_1 = ME.utils.batched_coordinates([b["vox_1"] for b in batches])
        vox_2 = ME.utils.batched_coordinates([b["vox_2"] for b in batches])
        vox_feat_1 = np.vstack([b["vox_feat_1"] for b in batches])
        vox_feat_2 = np.vstack([b["vox_feat_2"] for b in batches])
        vox_cd_gt_1 = np.vstack([b["vox_cd_gt_1"] for b in batches])
        vox_cd_gt_2 = np.vstack([b["vox_cd_gt_2"] for b in batches])

        assert len(vox_1) == len(vox_feat_1) == len(vox_cd_gt_1)
        assert len(vox_2) == len(vox_feat_2) == len(vox_cd_gt_2)

        return {
            "indices": indices,
            "vox_1": vox_1,
            "vox_2": vox_2,
            "vox_feat_1": torch.from_numpy(vox_feat_1).float(),
            "vox_feat_2": torch.from_numpy(vox_feat_2).float(),
            "vox_cd_gt_1": torch.from_numpy(vox_cd_gt_1).float(),
            "vox_cd_gt_2": torch.from_numpy(vox_cd_gt_2).float(),
        }


class PointTransformerCollateFn:

    voxel_size = 0.2

    def __call__(self, batches):

        v_size = self.voxel_size

        original_coords = []
        coords = []
        feats = []
        grid_coords = []
        offsets = []
        labels = []

        for b in batches:

            vox_1 = b["vox_1"]
            vox_2 = b["vox_2"]
            vox_feat_1 = b["vox_feat_1"]
            vox_feat_2 = b["vox_feat_2"]
            vox_cd_gt_1 = b["vox_cd_gt_1"]
            vox_cd_gt_2 = b["vox_cd_gt_2"]

            N1 = len(vox_1)
            N2 = len(vox_2)

            vox = np.vstack([vox_1, vox_2])
            min_vox = np.min(vox, axis=0)
            vox_feat = np.vstack([vox_feat_1, vox_feat_2])
            src_flag = np.hstack([np.zeros(N1), np.ones(N2)])
            vox_feat = np.vstack([vox_feat.T, src_flag]).T

            label = np.zeros((N1 + N2, 4), dtype=np.float32)
            label[:N1, :2] = vox_cd_gt_1
            label[N1:, 2:] = vox_cd_gt_2

            original_coords.append([vox_1, vox_2])
            coords.append((vox - min_vox) * v_size + v_size / 2)
            feats.append(vox_feat)
            grid_coords.append(vox - min_vox)
            offsets.append(N1 + N2)
            labels.append(label)

        indices = [b["idx"] for b in batches]
        coord = torch.from_numpy(np.concatenate(coords)).float()
        feat = torch.from_numpy(np.concatenate(feats)).float()
        grid_coord = torch.from_numpy(np.concatenate(grid_coords)).int()
        offset = torch.cumsum(torch.tensor(offsets, dtype=torch.long), dim=0)
        label = torch.from_numpy(np.concatenate(labels)).float()

        return {
            "indices": indices,
            "original_coord": original_coords,
            "coord": coord,
            "feat": feat,
            "grid_coord": grid_coord,
            "offset": offset,
            "label": label,
        }


class PointTransformerCollateFn2:

    voxel_size = 0.2

    def __call__(self, batches):

        indices = [b["idx"] for b in batches]
        original_vox_1 = [b["vox_1"] for b in batches]
        original_vox_2 = [b["vox_2"] for b in batches]

        offset_1 = np.cumsum([len(b["vox_1"]) for b in batches])
        offset_2 = np.cumsum([len(b["vox_2"]) for b in batches])

        vox_1 = np.vstack(original_vox_1)
        vox_2 = np.vstack(original_vox_2)
        min_vox = np.min(np.vstack([vox_1, vox_2]), axis=0)
        vox_1 = vox_1 - min_vox
        vox_2 = vox_2 - min_vox
        vox_feat_1 = np.vstack([b["vox_feat_1"] for b in batches])
        vox_feat_2 = np.vstack([b["vox_feat_2"] for b in batches])
        vox_cd_gt_1 = np.vstack([b["vox_cd_gt_1"] for b in batches])
        vox_cd_gt_2 = np.vstack([b["vox_cd_gt_2"] for b in batches])

        return {
            "indices": indices,
            "original_vox_1": original_vox_1,
            "original_vox_2": original_vox_2,
            "offset_1": torch.from_numpy(offset_1).int(),
            "offset_2": torch.from_numpy(offset_2).int(),
            "vox_1": torch.from_numpy(vox_1).int(),
            "vox_2": torch.from_numpy(vox_2).int(),
            "vox_feat_1": torch.from_numpy(vox_feat_1).float(),
            "vox_feat_2": torch.from_numpy(vox_feat_2).float(),
            "vox_cd_gt_1": torch.from_numpy(vox_cd_gt_1).float(),
            "vox_cd_gt_2": torch.from_numpy(vox_cd_gt_2).float(),
        }


class TorchPoint3DCollateFn:

    voxel_size = 0.2

    def __call__(self, batches):

        v_size = self.voxel_size

        pos_1s = []
        pos_2s = []
        feat_1s = []
        feat_2s = []
        batch_1s = []
        batch_2s = []
        vox_1s = [b["vox_1"] for b in batches]
        vox_2s = [b["vox_2"] for b in batches]
        vox_cd_gt_1 = np.vstack([b["vox_cd_gt_1"] for b in batches])
        vox_cd_gt_2 = np.vstack([b["vox_cd_gt_2"] for b in batches])

        for n, b in enumerate(batches):

            vox_1 = b["vox_1"]
            vox_2 = b["vox_2"]
            vox_feat_1 = b["vox_feat_1"]
            vox_feat_2 = b["vox_feat_2"]

            vox = np.vstack([vox_1, vox_2])
            min_vox = np.min(vox, axis=0)

            pos_1s.append((vox_1 - min_vox) * v_size + v_size / 2)
            pos_2s.append((vox_2 - min_vox) * v_size + v_size / 2)
            feat_1s.append(vox_feat_1)
            feat_2s.append(vox_feat_2)
            batch_1s.append(np.repeat(n, len(vox_1)))
            batch_2s.append(np.repeat(n, len(vox_2)))

        pos_1 = torch.from_numpy(np.concatenate(pos_1s)).float()
        pos_2 = torch.from_numpy(np.concatenate(pos_2s)).float()
        feat_1 = torch.from_numpy(np.concatenate(feat_1s)).float()
        feat_2 = torch.from_numpy(np.concatenate(feat_2s)).float()
        batch_1 = torch.from_numpy(np.concatenate(batch_1s)).long()
        batch_2 = torch.from_numpy(np.concatenate(batch_2s)).long()

        data1 = torch_geometric.data.Data(
            x=feat_1,
            pos=pos_1,
            batch=batch_1,
        )
        data2 = torch_geometric.data.Data(
            x=feat_2,
            pos=pos_2,
            batch=batch_2,
        )
        return {
            "data1": data1,
            "data2": data2,
            "vox_1": vox_1s,
            "vox_2": vox_2s,
            "vox_cd_gt_1": torch.from_numpy(vox_cd_gt_1).float(),
            "vox_cd_gt_2": torch.from_numpy(vox_cd_gt_2).float(),
        }


def make_ME_collate_fn():
    return MinkCollateFn()


def make_PTF_collate_fn():
    return PointTransformerCollateFn()


def make_PTF_collate_fn2():
    return PointTransformerCollateFn2()


def make_torch_3Dpts_collate_fn():
    return TorchPoint3DCollateFn()
