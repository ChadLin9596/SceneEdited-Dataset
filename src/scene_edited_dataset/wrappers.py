import copy
import multiprocessing
import numpy as np
import torch
import py_utils.utils_img as utils_img
import py_utils.utils_minkowski as utils_minkowski

from . import augment
from . import dataset


class RandInserAndDelMixin:

    _lock = multiprocessing.Lock()
    _augment = {}
    random_deletion = True
    random_insertion = True

    def fetch_augment(self):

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
                    ground_threshold=0.5,
                    num_cluster=num_cluster,
                    max_size=30000,
                    connectivity=26,
                    return_details=False,
                )

            if self.random_insertion:
                add_voxels = augment.random_retrieve_objects(
                    self.scene.unchanged_vox_center() // voxel_size,
                    voxel_size,
                    self.scene.cameras.get_a_camera(0).xyz,
                    self.scene.scene_id,
                    ground_threshold=0.5,
                    max_distance=15.0,
                    area_per_point=3.0,
                    num_patches_max=5 + num_cluster,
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


class LidarLidarCDWrapper(torch.utils.data.Dataset, RandInserAndDelMixin):

    def __init__(
        self,
        scene: dataset.SingleScene,
        feat_choice="rgb",
        random_deletion=False,
        random_insertion=False,
    ):
        self.scene = scene
        self.feat_choice = feat_choice
        self.random_deletion = random_deletion
        self.random_insertion = random_insertion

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
        vox_unc_cd_2 = np.zeros(len(vox_unc_2))
        vox_add_cd = np.ones(len(vox_add))
        vox_del_cd = np.ones(len(vox_del))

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
            _, I = utils_minkowski.set_difference(
                vox_unc_1,
                rand_vox_del,
                return_indices=True,
            )
            # remove voxels from the first voxel
            vox_unc_1 = vox_unc_1[I]
            vox_unc_feat_1 = vox_unc_feat_1[I]
            vox_unc_cd_1 = vox_unc_cd_1[I]

            # make the corresponding labels to `add`
            vox_unc_cd_2[I] = True

        vox_1 = np.vstack([vox_unc_1, vox_add])  # unchanged + outdated(add)
        vox_2 = np.vstack([vox_unc_2, vox_del])  # unchanged + missing(deleted)
        vox_feat_1 = np.vstack([vox_unc_feat_1, vox_add_feat])
        vox_feat_2 = np.vstack([vox_unc_feat_2, vox_del_feat])
        vox_1_cd_labels = np.hstack([vox_unc_cd_1, vox_add_cd])
        vox_2_cd_labels = np.hstack([vox_unc_cd_2, vox_del_cd])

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


class LidarImageCDWrapper(torch.utils.data.Dataset, RandInserAndDelMixin):

    def __init__(
        self,
        scene,
        rgb_map=False,
        random_deletion=False,
        random_insertion=False,
    ):
        self.scene = scene
        self.rgb_map = rgb_map
        self.random_deletion = random_deletion
        self.random_insertion = random_insertion

    def __len__(self):
        return len(self.scene)

    def __getitem__(self, index):
        pass
