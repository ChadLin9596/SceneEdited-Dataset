import numpy as np
import py_utils.utils_img as utils_img
from .random_deletion import random_grow_non_ground_clusters
from .random_insertion import random_retrieve_objects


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
                del_voxels = random_grow_non_ground_clusters(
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
                add_voxels = random_retrieve_objects(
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

            # colour voxels
            del_rgbs = np.zeros((len(del_voxels), 3), dtype=np.float64)
            add_rgbs = np.zeros((len(add_voxels), 3), dtype=np.float64)
            _del_xyz = del_voxels * voxel_size + voxel_size / 2
            _add_xyz = add_voxels * voxel_size + voxel_size / 2

            for idx in range(len(self.scene)):

                rgb = self.scene.get_RGB_img(idx)
                K = self.scene.get_intrinsic(idx)
                E = self.scene.get_extrinsic(idx)
                H, W = self.scene.get_figsize(idx)
                args = (K, E, H, W)

                del_ind_map = utils_img.points_to_index_map(_del_xyz, *args)
                add_ind_map = utils_img.points_to_index_map(_add_xyz, *args)

                M_del = del_ind_map >= 0
                M_add = add_ind_map >= 0

                del_rgbs[del_ind_map[M_del]] = rgb[M_del]
                add_rgbs[add_ind_map[M_add]] = rgb[M_add]

            self._augment["add"] = add_voxels, add_rgbs
            self._augment["del"] = del_voxels, del_rgbs

        return self._augment

    def clear_augment(self):

        with self._lock:
            if "add" in self._augment:
                self._augment.pop("add")
            if "del" in self._augment:
                self._augment.pop("del")

        return


def _apply_shift(vox, shift=[0, 0, 0]):
    vox = vox.copy()
    vox[:, :3] += shift
    return vox


def _apply_rotation(vox, k, center):

    k = k % 4
    if k == 0:
        return vox

    vox = vox.copy()
    cx, cy = int(center[0]), int(center[1])

    x = vox[:, 0] - cx
    y = vox[:, 1] - cy

    for _ in range(k):
        # equivalent to
        # theta = pi / 2
        # R = [ [cos(theta), -sin(theta)], [sin(theta),  cos(theta)] ]
        # R = [ [0,          -1],          [1,           0],         ]
        x, y = -y, x

    vox[:, 0] = x + cx
    vox[:, 1] = y + cy
    return vox


class RandShiftAndRotateMixin:

    def get_rotation_k(self):
        return int(np.random.choice(self.rotation_ks))

    def get_shift(self):
        shift = np.array(self.shift_range)
        shift = np.random.uniform(-shift, shift, size=(1, 3))
        shift = shift.astype(np.int32)
        return shift

    def get_center(self, vox):
        center = np.min(vox, axis=0) + np.max(vox, axis=0)
        center = center // 2
        return center

    def apply_rotation(self, vox, rotation_k, center):
        return _apply_rotation(vox, rotation_k, center)

    def apply_shift(self, vox, shift):
        return _apply_shift(vox, shift)
