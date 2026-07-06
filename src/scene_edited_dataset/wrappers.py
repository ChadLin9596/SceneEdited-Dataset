import copy
import multiprocessing
import numpy as np
import torch
import py_utils.utils_img as utils_img
import py_utils.utils_minkowski as utils_minkowski

from . import augment
from . import dataset
from . import loss


class RandInserAndDelMixin:

    def fetch_augment(
        self,
        # random deletion
        ground_threshold=0.5,
        max_size=6500,
        connectivity=18,
        # random insertion
        max_distance=15,
        area_per_point=3.0,
        default_num_patches=5,
    ):

        if len(self._augment) > 0:
            return self._augment

        with self._lock:

            voxel_size = self.scene.voxel_size
            num_cluster = self.scene.trajectory // 10  # every 10 meter
            num_cluster = int(max(1, num_cluster))

            del_voxels = np.empty((0, 3), np.int32)
            add_voxels = np.empty((0, 3), np.int32)

            if self.random_deletion:
                del_voxels = augment.random_grow_non_ground_clusters(
                    self.scene.unchanged_vox_center() // voxel_size,
                    voxel_size,
                    self.scene.scene_id,
                    ground_threshold=ground_threshold,
                    num_cluster=num_cluster,
                    max_size=max_size,
                    connectivity=connectivity,
                    return_details=False,
                )

            if self.random_insertion:
                add_voxels = augment.random_retrieve_objects(
                    self.scene.unchanged_vox_center() // voxel_size,
                    voxel_size,
                    self.scene.cameras.get_a_camera(0).xyz,
                    self.scene.scene_id,
                    ground_threshold=ground_threshold,
                    max_distance=max_distance,
                    area_per_point=area_per_point,
                    num_patches_max=default_num_patches + num_cluster,
                    return_details=False,
                )
            self._augment["add"] = add_voxels
            self._augment["del"] = del_voxels

        return self._augment

    def clear_augment(self):

        with self._lock:
            if "add" in self._augment:
                self._augment.pop("add")
            if "del" in self._augment:
                self._augment.pop("del")

        return


class RandShiftAndRotateMixin:

    def get_rotation_k(self):
        return int(np.random.choice(self.rotation_ks))

    def get_shift(self):
        shift = np.array(self.shift_range)
        shift = np.random.uniform(-shift, shift, size=(1, 3))
        shift = shift.astype(np.int32)
        return shift

    def apply_rotation(self, vox, rotation_k, center):

        if rotation_k == 0:
            return vox

        vox = augment._apply_rotation(vox, rotation_k, center)
        return vox

    def apply_shift(self, vox, shift):
        return vox + shift


class LidarLidarCDWrapper(
    torch.utils.data.Dataset,
    RandInserAndDelMixin,
    RandShiftAndRotateMixin,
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
        vox_unc_1 = scene.get_unchanged_vox_nearest_center(index) // voxel_size
        vox_unc_2 = copy.deepcopy(vox_unc_1)
        vox_add = scene.get_added_vox_nearest_center(index) // voxel_size
        vox_del = scene.get_deleted_vox_nearest_center(index) // voxel_size

        # voxel feature
        if self.feat_choice == "rgb":
            vox_unc_feat_1 = scene.get_unchanged_vox_nearest_center_rgb(index)
            vox_unc_feat_2 = copy.deepcopy(vox_unc_feat_1)
            vox_add_feat = scene.get_added_vox_nearest_center_rgb(index)
            vox_del_feat = scene.get_deleted_vox_nearest_center_rgb(index)

        elif self.feat_choice is None:
            vox_unc_feat_1 = np.ones((len(vox_unc_1), 1))
            vox_unc_feat_2 = copy.deepcopy(vox_unc_feat_1)
            vox_add_feat = np.ones((len(vox_add), 1))
            vox_del_feat = np.ones((len(vox_del), 1))
        else:
            raise ValueError

        # change label
        vox_unc_cd_1 = np.zeros(len(vox_unc_1))
        vox_add_cd = np.ones(len(vox_add))

        # apply random deletion & insertion
        augment = self.fetch_augment()
        rand_vox_add = augment["add"]
        rand_vox_del = augment["del"]

        # limit whole scene random insertion into one field of view
        if len(rand_vox_add) > 0:
            M = utils_img.is_points_in_FOV(
                rand_vox_add * voxel_size + voxel_size / 2,
                scene.get_intrinsic(index),
                scene.get_extrinsic(index),
                *scene.get_figsize(index),
            )
            rand_vox_add = rand_vox_add[M]

        # exclude voxels which have been taken already
        if len(rand_vox_add) > 0:
            rand_vox_add = utils_minkowski.set_difference(
                rand_vox_add,
                np.vstack([vox_unc_1, vox_add]),
            )

        # update vox_add by rand_vox_add
        if (len(rand_vox_add) > 0) and (self.feat_choice == "rgb"):
            rand_vox_add_feat = utils_img.retrieve_2D_info_from_3D_points(
                rand_vox_add * voxel_size + voxel_size / 2,
                scene.get_intrinsic(index),
                scene.get_extrinsic(index),
                scene.get_RGB_img(index),
            )
            vox_add = np.vstack([vox_add, rand_vox_add])
            vox_add_feat = np.vstack([vox_add_feat, rand_vox_add_feat])
            vox_add_cd = np.ones(len(vox_add))

        elif self.feat_choice is None:
            vox_add = np.vstack([vox_add, rand_vox_add])
            vox_add_feat = np.ones((len(vox_add), 1))
            vox_add_cd = np.ones(len(vox_add))

        # apply random deletion onto both vox 1 and 2
        if len(rand_vox_del) > 0:
            M = utils_minkowski.A_occupied_by_B(vox_unc_1, rand_vox_del)

            # remove voxels from the first voxel
            vox_unc_1 = vox_unc_1[~M]
            vox_unc_feat_1 = vox_unc_feat_1[~M]
            vox_unc_cd_1 = vox_unc_cd_1[~M]

            # make the corresponding labels to `add`
            # vox_unc_cd_2[M] = True

        if self.cd_label_strategy == "soft":
            vox_2_cd = loss.soft_targets(
                np.vstack([vox_unc_2, vox_del]),
                np.vstack([rand_vox_del, vox_del]),
            )
        elif self.cd_label_strategy == "hard":
            vox_2_cd = loss.hard_targets(
                np.vstack([vox_unc_2, vox_del]),
                np.vstack([rand_vox_del, vox_del]),
            )
        else:
            raise NotImplementedError

        vox_1 = np.vstack([vox_unc_1, vox_add])  # unchanged + outdated(add)
        vox_2 = np.vstack([vox_unc_2, vox_del])  # unchanged + missing(deleted)
        vox_feat_1 = np.vstack([vox_unc_feat_1, vox_add_feat])
        vox_feat_2 = np.vstack([vox_unc_feat_2, vox_del_feat])

        # 1d labels to one hot encoding
        vox_1_cd_labels = np.hstack([vox_unc_cd_1, vox_add_cd])
        vox_1_cd_labels = vox_1_cd_labels.astype(np.int32)
        vox_1_cd_labels = np.eye(2)[vox_1_cd_labels]

        vox_2_cd_labels = np.vstack([1 - vox_2_cd, vox_2_cd]).T

        R = {
            "idx": index,
            "vox_1": vox_1,
            "vox_2": vox_2,
            "vox_feat_1": vox_feat_1,
            "vox_feat_2": vox_feat_2,
            "vox_1_cd_gt": vox_1_cd_labels,
            "vox_2_cd_gt": vox_2_cd_labels,
        }
        return R


class LidarImageCDWrapper_(
    torch.utils.data.Dataset,
    RandInserAndDelMixin,
    RandShiftAndRotateMixin,
):

    def __init__(
        self,
        scene: dataset.SingleScene,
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

    def __getitem__(self, idx):

        scene = self.scene
        voxel_size = self.scene.voxel_size

        # Lidar
        vox_lid_unc = scene.get_unchanged_vox_nearest_center(idx)
        vox_lid_add = scene.get_added_vox_nearest_center(idx)
        vox_lid_del = scene.get_deleted_vox_nearest_center(idx)
        vox_lid_unc = vox_lid_unc // voxel_size
        vox_lid_add = vox_lid_add // voxel_size
        vox_lid_del = vox_lid_del // voxel_size

        # Image
        vox_img, vox_img_rgb = scene.get_VGGT_vox_rgb(idx)
        vox_img = vox_img // voxel_size

        # voxel feature
        if self.feat_choice == "rgb":
            vox_lid_unc_feat = scene.get_unchanged_vox_nearest_center_rgb(idx)
            vox_lid_add_feat = scene.get_added_vox_nearest_center_rgb(idx)

            vox_img_feat = vox_img_rgb

        elif self.feat_choice is None:
            vox_lid_unc_feat = np.ones((len(vox_lid_unc), 1))
            vox_lid_add_feat = np.ones((len(vox_lid_add), 1))

            # override the default RGB feat
            vox_img_feat = np.ones((len(vox_img), 1))

        else:
            raise ValueError

        # change label
        vox_lid_unc_cd = np.zeros(len(vox_lid_unc))
        vox_lid_add_cd = np.ones(len(vox_lid_add))

        # apply random deletion & insertion
        augment = self.fetch_augment()
        rand_vox_add = augment["add"]
        rand_vox_del = augment["del"]

        # limit whole scene random insertion into one field of view
        if len(rand_vox_add) > 0:
            M = utils_img.is_points_in_FOV(
                rand_vox_add * voxel_size + voxel_size / 2,
                scene.get_intrinsic(idx),
                scene.get_extrinsic(idx),
                *scene.get_figsize(idx),
            )
            rand_vox_add = rand_vox_add[M]

        # exclude voxels which have been taken already
        if len(rand_vox_add) > 0:
            rand_vox_add = utils_minkowski.set_difference(
                rand_vox_add,
                np.vstack([vox_lid_unc, vox_lid_add]),
            )

        # update vox_lid_add by rand_vox_add
        if (len(rand_vox_add) > 0) and (self.feat_choice == "rgb"):
            rand_vox_add_feat = utils_img.retrieve_2D_info_from_3D_points(
                rand_vox_add * voxel_size + voxel_size / 2,
                scene.get_intrinsic(idx),
                scene.get_extrinsic(idx),
                scene.get_RGB_img(idx),
            )
            vox_lid_add = np.vstack([vox_lid_add, rand_vox_add])
            vox_lid_add_feat = np.vstack([vox_lid_add_feat, rand_vox_add_feat])
            vox_lid_add_cd = np.ones(len(vox_lid_add))

        elif self.feat_choice is None:
            vox_lid_add = np.vstack([vox_lid_add, rand_vox_add])
            vox_lid_add_feat = np.ones((len(vox_lid_add), 1))
            vox_lid_add_cd = np.ones(len(vox_lid_add))

        # apply random deletion onto vox_lid_unc
        if len(rand_vox_del) > 0:
            M = utils_minkowski.A_occupied_by_B(vox_lid_unc, rand_vox_del)

            # remove voxels from the first voxel
            vox_lid_unc = vox_lid_unc[~M]
            vox_lid_unc_feat = vox_lid_unc_feat[~M]
            vox_lid_unc_cd = vox_lid_unc_cd[~M]

        # generate vox_img_cd labels by occupancy of vox_lid_unc & vox_lid_del
        vox_lid_del = np.vstack([vox_lid_del, rand_vox_del])
        if self.cd_label_strategy == "soft":
            vox_img_cd = loss.soft_targets(vox_img, vox_lid_del)
        elif self.cd_label_strategy == "hard":
            vox_img_cd = loss.hard_targets(vox_img, vox_lid_del)
        else:
            raise NotImplementedError

        vox_1 = np.vstack([vox_lid_unc, vox_lid_add])
        vox_feat_1 = np.vstack([vox_lid_unc_feat, vox_lid_add_feat])
        vox_1_cd_labels = np.hstack([vox_lid_unc_cd, vox_lid_add_cd])
        vox_1_cd_labels = vox_1_cd_labels.astype(np.int32)
        vox_1_cd_labels = np.eye(2)[vox_1_cd_labels]

        vox_2 = vox_img
        vox_feat_2 = vox_img_feat
        vox_2_cd_labels = np.vstack([1 - vox_img_cd, vox_img_cd]).T

        R = {
            "idx": idx,
            "vox_1": vox_1,
            "vox_2": vox_2,
            "vox_feat_1": vox_feat_1,
            "vox_feat_2": vox_feat_2,
            "vox_1_cd_gt": vox_1_cd_labels,
            "vox_2_cd_gt": vox_2_cd_labels,
        }
        return R
