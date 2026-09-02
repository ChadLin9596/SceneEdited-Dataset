import multiprocessing
import numpy as np
import torch
import py_utils.utils_img as utils_img
import py_utils.utils_minkowski as utils_minkowski

from . import augment
from . import dataset
from . import loss


class Base(torch.utils.data.Dataset):

    def _formulate_feature(self, vox, rgb, center):

        if self.feat_choice == "rgb":
            return rgb

        if self.feat_choice == "xyz":
            return vox - center

        if self.feat_choice == "xyzrgb":
            return np.hstack([vox - center, rgb])

        return np.ones((len(vox), 1))


class LidarLidarCDWrapper(
    Base,
    augment.RandInserAndDelMixin,
    augment.RandShiftAndRotateMixin,
):

    def __init__(
        self,
        scene: dataset.SingleScene,
        feat_choice="rgb",
        cd_label_strategy="hard",
        # RandInserAndDelMixin
        random_deletion=False,
        random_insertion=False,
        # RandShiftAndRotateMixin
        shift_range=[0, 0, 0],
        rotation_ks=[0],
    ):

        super().__init__()

        self.scene = scene
        feat_choice = None if feat_choice == "NULL" else feat_choice
        self.feat_choice = feat_choice
        self.cd_label_strategy = cd_label_strategy

        # RandInserAndDelMixin
        self._augment = {}
        self.random_deletion = random_deletion
        self.random_insertion = random_insertion
        self._lock = multiprocessing.Lock()

        # RandShiftAndRotateMixin
        self.shift_range = shift_range
        self.rotation_ks = rotation_ks

    def __len__(self):
        return len(self.scene)

    def __getitem__(self, index):

        scene = self.scene
        voxel_size = self.scene.voxel_size

        # voxel indices
        vox_unc = scene.get_unchanged_vox_nearest_center(index) // voxel_size
        vox_add = scene.get_added_vox_nearest_center(index) // voxel_size
        vox_del = scene.get_deleted_vox_nearest_center(index) // voxel_size

        # voxel colors
        vox_unc_rgb = scene.get_unchanged_vox_nearest_center_rgb(index)
        vox_add_rgb = scene.get_added_vox_nearest_center_rgb(index)
        vox_del_rgb = scene.get_deleted_vox_nearest_center_rgb(index)

        # ============================= #
        # Random Insertion and Deletion #
        # ============================= #

        # whole scene augmentation
        _augment = self.fetch_augment()
        _vox_ran_add, _vox_ran_add_rgb = _augment["add"]
        _vox_ran_del, _vox_ran_del_rgb = _augment["del"]

        # FOV filter
        K = scene.get_intrinsic(index)
        E = scene.get_extrinsic(index)
        H, W = scene.get_figsize(index)
        args = (K, E, H, W)
        _add_xyz = _vox_ran_add * voxel_size + voxel_size / 2
        _del_xyz = _vox_ran_del * voxel_size + voxel_size / 2
        _add_map = utils_img.is_points_in_FOV(_add_xyz, *args)
        _del_map = utils_img.is_points_in_FOV(_del_xyz, *args)
        _vox_ran_add = _vox_ran_add[_add_map]
        _vox_ran_del = _vox_ran_del[_del_map]
        _vox_ran_add_rgb = _vox_ran_add_rgb[_add_map]
        _vox_ran_del_rgb = _vox_ran_del_rgb[_del_map]

        # exclude voxels which have been taken already
        # ensure random added voxels are entirely newly added
        func = utils_minkowski.A_occupied_by_B
        _occ = func(_vox_ran_add, np.vstack([vox_unc, vox_add]))
        _vox_ran_add = _vox_ran_add[~_occ]
        _vox_ran_add_rgb = _vox_ran_add_rgb[~_occ]
        vox_add = np.vstack([vox_add, _vox_ran_add])
        vox_add_rgb = np.vstack([vox_add_rgb, _vox_ran_add_rgb])

        # exclude voxels which have been taken already
        # ensure random deleted voxels are taken already
        func = utils_minkowski.A_occupied_by_B
        _occ = func(_vox_ran_del, vox_unc)
        _vox_ran_del = _vox_ran_del[_occ]
        _vox_ran_del_rgb = _vox_ran_del_rgb[_occ]

        _occ = func(vox_unc, _vox_ran_del)
        vox_unc = vox_unc[~_occ]
        vox_unc_rgb = vox_unc_rgb[~_occ]
        vox_del = np.vstack([vox_del, _vox_ran_del])
        vox_del_rgb = np.vstack([vox_del_rgb, _vox_ran_del_rgb])

        # ========================== #
        # Random Rotation & Deletion #
        # ========================== #

        _rot_k = self.get_rotation_k()
        _shift = self.get_shift()
        _center = self.get_center(vox_unc)

        vox_unc = self.apply_rotation(vox_unc, _rot_k, _center) + _shift
        vox_add = self.apply_rotation(vox_add, _rot_k, _center) + _shift
        vox_del = self.apply_rotation(vox_del, _rot_k, _center) + _shift

        # ======== #
        # Features #
        # ======== #

        _center = self.get_center(vox_unc)
        vox_unc_feat = self._formulate_feature(vox_unc, vox_unc_rgb, _center)
        vox_add_feat = self._formulate_feature(vox_add, vox_add_rgb, _center)
        vox_del_feat = self._formulate_feature(vox_del, vox_del_rgb, _center)

        # ========= #
        # CD Labels #
        # ========= #

        vox_1 = np.vstack([vox_unc, vox_add])  # unchanged + outdated(add)
        vox_feat_1 = np.vstack([vox_unc_feat, vox_add_feat])
        vox_cd_1 = np.hstack([np.zeros(len(vox_unc)), np.ones(len(vox_add))])

        func = loss.hard_targets
        if self.cd_label_strategy == "soft":
            func = loss.soft_targets

        vox_2 = np.vstack([vox_unc, vox_del])  # unchanged + missing(deleted)
        vox_feat_2 = np.vstack([vox_unc_feat, vox_del_feat])
        vox_cd_2 = func(vox_2, vox_del)

        # (N, 2)
        vox_cd_labels_1 = np.vstack([1 - vox_cd_1, vox_cd_1]).T
        vox_cd_labels_2 = np.vstack([1 - vox_cd_2, vox_cd_2]).T

        R = {
            "idx": index,
            "vox_1": vox_1,
            "vox_2": vox_2,
            "vox_feat_1": vox_feat_1,
            "vox_feat_2": vox_feat_2,
            "vox_cd_gt_1": vox_cd_labels_1,
            "vox_cd_gt_2": vox_cd_labels_2,
        }
        return R


class LidarImageCDWrapper(
    Base,
    augment.RandInserAndDelMixin,
    augment.RandShiftAndRotateMixin,
):

    def __init__(
        self,
        scene: dataset.SingleScene,
        method="vggt",
        feat_choice="rgb",
        cd_label_strategy="soft",
        # RandInserAndDelMixin
        random_deletion=False,
        random_insertion=False,
        # RandShiftAndRotateMixin
        shift_range=[0, 0, 0],
        rotation_ks=[0],
    ):
        super().__init__()

        self.scene = scene
        feat_choice = None if feat_choice == "NULL" else feat_choice
        self.feat_choice = feat_choice
        self.cd_label_strategy = cd_label_strategy
        self.method = method

        # RandInserAndDelMixin
        self._augment = {}
        self.random_deletion = random_deletion
        self.random_insertion = random_insertion
        self._lock = multiprocessing.Lock()

        # RandShiftAndRotateMixin
        self.shift_range = shift_range
        self.rotation_ks = rotation_ks

    def __len__(self):
        return len(self.scene)

    def __getitem__(self, index):

        scene = self.scene
        voxel_size = self.scene.voxel_size

        # voxel indices
        vox_unc = scene.get_unchanged_vox_nearest_center(index) // voxel_size
        vox_add = scene.get_added_vox_nearest_center(index) // voxel_size
        vox_del = scene.get_deleted_vox_nearest_center(index) // voxel_size

        # voxel colors
        vox_unc_rgb = scene.get_unchanged_vox_nearest_center_rgb(index)
        vox_add_rgb = scene.get_added_vox_nearest_center_rgb(index)

        # Image
        if self.method == "vggt":
            vox_img, vox_img_rgb = scene.get_VGGT_vox_rgb(index)
        elif self.method == "mapany":
            vox_img, vox_img_rgb = scene.get_mapany_vox_rgb(index)
        elif self.method == "depany":
            vox_img, vox_img_rgb = scene.get_DA_vox_rgb(index)
        elif self.method == "colmap":
            vox_img, vox_img_rgb = scene.get_colmap_vox_rgb(index)
        else:
            raise ValueError

        vox_img = vox_img // voxel_size

        # ============================= #
        # Random Insertion and Deletion #
        # ============================= #

        # whole scene augmentation
        _augment = self.fetch_augment()
        _vox_ran_add, _vox_ran_add_rgb = _augment["add"]
        _vox_ran_del, _vox_ran_del_rgb = _augment["del"]

        # FOV filter
        K = scene.get_intrinsic(index)
        E = scene.get_extrinsic(index)
        H, W = scene.get_figsize(index)
        args = (K, E, H, W)
        _add_xyz = _vox_ran_add * voxel_size + voxel_size / 2
        _del_xyz = _vox_ran_del * voxel_size + voxel_size / 2
        _add_map = utils_img.is_points_in_FOV(_add_xyz, *args)
        _del_map = utils_img.is_points_in_FOV(_del_xyz, *args)
        _vox_ran_add = _vox_ran_add[_add_map]
        _vox_ran_del = _vox_ran_del[_del_map]
        _vox_ran_add_rgb = _vox_ran_add_rgb[_add_map]

        # exclude voxels which have been taken already
        # ensure random added voxels are entirely newly added
        func = utils_minkowski.A_occupied_by_B
        _occ = func(_vox_ran_add, np.vstack([vox_unc, vox_add]))
        _vox_ran_add = _vox_ran_add[~_occ]
        _vox_ran_add_rgb = _vox_ran_add_rgb[~_occ]
        vox_add = np.vstack([vox_add, _vox_ran_add])
        vox_add_rgb = np.vstack([vox_add_rgb, _vox_ran_add_rgb])

        # exclude voxels which have been taken already
        # ensure random deleted voxels are taken already
        func = utils_minkowski.A_occupied_by_B
        _occ = func(_vox_ran_del, vox_unc)
        _vox_ran_del = _vox_ran_del[_occ]

        _occ = func(vox_unc, _vox_ran_del)
        vox_unc = vox_unc[~_occ]
        vox_unc_rgb = vox_unc_rgb[~_occ]
        vox_del = np.vstack([vox_del, _vox_ran_del])

        # ========================== #
        # Random Rotation & Deletion #
        # ========================== #

        _rot_k = self.get_rotation_k()
        _shift = self.get_shift()
        _center = self.get_center(vox_unc)

        vox_unc = self.apply_rotation(vox_unc, _rot_k, _center) + _shift
        vox_add = self.apply_rotation(vox_add, _rot_k, _center) + _shift
        vox_del = self.apply_rotation(vox_del, _rot_k, _center) + _shift
        vox_img = self.apply_rotation(vox_img, _rot_k, _center) + _shift

        # ======== #
        # Features #
        # ======== #

        _center = self.get_center(vox_unc)
        vox_unc_feat = self._formulate_feature(vox_unc, vox_unc_rgb, _center)
        vox_add_feat = self._formulate_feature(vox_add, vox_add_rgb, _center)
        vox_img_feat = self._formulate_feature(vox_img, vox_img_rgb, _center)

        # ========= #
        # CD Labels #
        # ========= #

        vox_1 = np.vstack([vox_unc, vox_add])  # unchanged + outdated(add)
        vox_feat_1 = np.vstack([vox_unc_feat, vox_add_feat])
        vox_cd_1 = np.hstack([np.zeros(len(vox_unc)), np.ones(len(vox_add))])

        func = loss.hard_targets
        if self.cd_label_strategy == "soft":
            func = loss.soft_targets

        vox_2 = vox_img
        vox_feat_2 = vox_img_feat
        vox_cd_2 = func(vox_2, vox_del)

        vox_cd_labels_1 = np.vstack([1 - vox_cd_1, vox_cd_1]).T
        vox_cd_labels_2 = np.vstack([1 - vox_cd_2, vox_cd_2]).T

        R = {
            "idx": index,
            "vox_1": vox_1,
            "vox_2": vox_2,
            "vox_feat_1": vox_feat_1,
            "vox_feat_2": vox_feat_2,
            "vox_cd_gt_1": vox_cd_labels_1,
            "vox_cd_gt_2": vox_cd_labels_2,
        }
        return R
