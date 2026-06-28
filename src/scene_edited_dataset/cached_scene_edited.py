import json
import os
import hashlib
import pickle

import numpy as np
import py_utils.utils_img
import py_utils.utils_cache
import py_utils.voxel_grid as voxel_grid
import scene_point_etk.scene_db as scene_db

from . import mixins
from . import scene_edited
from .img_seq import (
    _prepare_chunk_indices,
    _hardcoded_camera_DA3,
    _hardcoded_camera_vggt,
    _hardcoded_camera_mast3r,
    _hardcoded_camera_dust3r,
    _hardcoded_camera_yolo26,
    _get_depth_from_DA3,
    _get_sky_from_DA3,
    _get_info_from_vggt,
    _get_info_from_dust3r,
    _get_info_from_mast3r,
    _get_info_from_yolo26,
)

_file = os.path.abspath(os.path.dirname(__file__))

ROOT = None


def _init_root(config_path=os.path.join(_file, "../../config.json")):
    global ROOT
    with open(config_path, "r") as f:
        config = json.load(f)
    ROOT = config["cached_scene_edited_root"]


_init_root()

#######################
# Scene Version Pairs #
#######################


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


##########################
# Cached Dataset Loaders #
##########################


class SingleScene(
    mixins.YOLOMixin,
    mixins.DepV3Mixin,
    mixins.VggtMixin,
    mixins.MASt3RMixin,
    mixins.DUSt3RMixin,
    mixins.SceneMeta,
    scene_edited.SingleScene,
):

    def __init__(
        self,
        scene_id,
        version,
        cameras=None,
        min_dist=0.0,
        max_dist=50.0,
        # vision parameters
        use_CD_map=False,
        conf_level=1.0,
        masked_out_car=True,
    ):

        if cameras is None:
            cameras = _hardcoded_camera_DA3(scene_id)

        super().__init__(scene_id, version, cameras)
        self.idx_to_chunk_idxs = self._prepare_chunk_info()

        self.min_dist = min_dist
        self.max_dist = max_dist
        self.use_CD_map = use_CD_map
        self.conf_level = conf_level
        self.masked_out_car = masked_out_car

        # distance-based uid for caching
        dis_uid = {"min_dist": min_dist, "max_dist": max_dist}
        dis_uid = pickle.dumps(dis_uid)
        dis_uid = hashlib.sha256(dis_uid).hexdigest()[:8]

        # camera-based uid for caching
        cam_uid = self.cameras.list_image_sequences()
        cam_uid = [cam.unique_id for cam in cam_uid]
        cam_uid = ".".join(cam_uid)

        # vision-param uid for caching (use_CD_map is only meaningful when version
        # is not None, but we hash it unconditionally for simplicity)
        vision_uid = {
            "use_CD_map": use_CD_map,
            "conf_level": conf_level,
            "min_dist": min_dist,
            "max_dist": max_dist,
            "masked_out_car": self.masked_out_car,
        }
        vision_uid = pickle.dumps(vision_uid)
        vision_uid = hashlib.sha256(vision_uid).hexdigest()[:8]

        # cached roots
        join = os.path.join
        scene_version = f"{scene_id}.NULL"
        if version is not None:
            scene_version = f"{scene_id}.{version}"

        # cached roots
        self._cached_root_img = join(ROOT, scene_id, cam_uid)
        self._cached_root_edited = join(ROOT, scene_version, dis_uid)
        self._cached_root_edited_rgb = join(self._cached_root_edited, cam_uid)

        # vggt vox depends on version (CD map), camera config, and vggt params
        self._cached_root_vision = join(self._cached_root_edited, vision_uid)

    def _prepare_chunk_info(self):
        """
        global idx -> cam_idx, img_idx -> chunk [img_idx0, img_idx1, ...]
        """

        # reverse mapping: img_idx -> global dataset idx for this camera
        cam_to_global = {}
        for g, (c, i) in self._idx_to_img_idx.items():
            cam_to_global[(c, i)] = g

        idx_to_chunks_idxs = {}
        for glob_i, (cam_i, img_i) in self._idx_to_img_idx.items():

            img_seq = self.cameras.get_a_camera(cam_i)
            indices = _prepare_chunk_indices(img_seq)
            i = np.searchsorted(indices, img_i, side="right") - 1
            chunk_start = indices[i]
            chunk_end = indices[i + 1]

            glob_js = []
            for img_j in range(chunk_start, chunk_end):
                glob_js.append(cam_to_global[(cam_i, img_j)])

            idx_to_chunks_idxs[glob_i] = glob_js

        return idx_to_chunks_idxs

    ######################################
    # PCD FORMULATIONS                   #
    # at ROOT / SCENE_VERSION / DISTANCE #
    ######################################

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"unchanged_vox_nearest_center.{idx}.npy",
        serializer="numpy",
    )
    def get_unchanged_vox_nearest_center(self, idx):
        M = py_utils.utils_img.points_to_index_map(
            self.unchanged_vox_center,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        return self.unchanged_vox_center[M[M >= 0]]

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"added_vox_nearest_center.{idx}.npy",
        serializer="numpy",
    )
    def get_added_vox_nearest_center(self, idx):
        M = py_utils.utils_img.points_to_index_map(
            self.added_vox_center,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        return self.added_vox_center[M[M >= 0]]

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"deleted_vox_nearest_center.{idx}.npy",
        serializer="numpy",
    )
    def get_deleted_vox_nearest_center(self, idx):
        M = py_utils.utils_img.points_to_index_map(
            self.deleted_vox_center,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        return self.deleted_vox_center[M[M >= 0]]

    ###############################################
    # PCD FORMULATIONS                            #
    # at ROOT / SCENE_VERSION / DISTANCE / CAMERA #
    ###############################################

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited_rgb,
        lambda self, idx: f"unchanged_vox_nearest_center_rgb.{idx}.npy",
        serializer="numpy",
    )
    def get_unchanged_vox_nearest_center_rgb(self, idx):
        xyz = self.get_unchanged_vox_nearest_center(idx)
        img = self.get_RGB_img(idx)
        H, W = img.shape[:2]
        K = self.get_intrinsic(idx)
        E = self.get_extrinsic(idx)

        index_map = py_utils.utils_img.points_to_index_map(xyz, K, E, H, W)

        rgb = np.full((len(xyz), 3), 0, dtype=np.float32)
        valid = index_map >= 0
        rgb[index_map[valid]] = img[valid]

        return rgb

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited_rgb,
        lambda self, idx: f"added_vox_nearest_center_rgb.{idx}.npy",
        serializer="numpy",
    )
    def get_added_vox_nearest_center_rgb(self, idx):
        xyz = self.get_added_vox_nearest_center(idx)
        img = self.get_RGB_img(idx)
        H, W = img.shape[:2]
        K = self.get_intrinsic(idx)
        E = self.get_extrinsic(idx)

        index_map = py_utils.utils_img.points_to_index_map(xyz, K, E, H, W)

        rgb = np.full((len(xyz), 3), 0, dtype=np.float32)
        valid = index_map >= 0
        rgb[index_map[valid]] = img[valid]

        return rgb

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited_rgb,
        lambda self, idx: f"deleted_vox_nearest_center_rgb.{idx}.npy",
        serializer="numpy",
    )
    def get_deleted_vox_nearest_center_rgb(self, idx):
        xyz = self.get_deleted_vox_nearest_center(idx)
        img = self.get_RGB_img(idx)
        H, W = img.shape[:2]
        K = self.get_intrinsic(idx)
        E = self.get_extrinsic(idx)

        index_map = py_utils.utils_img.points_to_index_map(xyz, K, E, H, W)

        rgb = np.full((len(xyz), 3), 0, dtype=np.float32)
        valid = index_map >= 0
        rgb[index_map[valid]] = img[valid]

        return rgb

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited_rgb,
        lambda self, idx: f"change_map.{idx}.npy",
        serializer="numpy",
    )
    def get_change_map(self, idx):
        cd_mask = super()._get_missing_change_map(idx)
        return cd_mask

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited_rgb,
        lambda self, idx: f"change_map.outdated.{idx}.npy",
        serializer="numpy",
    )
    def get_outdated_change_map(self, idx):
        cd_mask = super()._get_outdated_change_map(idx)
        return cd_mask

    ############################
    # IMAGE TO 3D              #
    # at ROOT / SCENE / CAMERA #
    ############################

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_img,
        lambda self, idx: f"RGB_img.{idx}.npy",
        serializer="numpy",
    )
    def get_RGB_img(self, idx):
        img = super().get_RGB_img(idx)
        return img

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"vggt.xyz.{idx}.npy",
        serializer="numpy",
    )
    def get_VGGT_xyz(self, idx):
        xyz = super().get_VGGT_xyz(idx)
        return xyz

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"mast3r.xyz.{idx}.npy",
        serializer="numpy",
    )
    def get_MASt3R_xyz(self, idx):
        xyz = super().get_MASt3R_xyz(idx)
        return xyz

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"dust3r.xyz.{idx}.npy",
        serializer="numpy",
    )
    def get_DUSt3R_xyz(self, idx):
        xyz = super().get_DUSt3R_xyz(idx)
        return xyz

    def get_VGGT_vox_rgb(self, idx):

        img_xyz = self.get_VGGT_xyz(idx)
        img_rgb = self.get_RGB_img(idx)

        img_xyz = img_xyz.reshape(-1, 3)
        img_rgb = img_rgb.reshape(-1, 3)
        valid = ~np.isnan(img_xyz).any(axis=1)
        img_xyz = img_xyz[valid]
        img_rgb = img_rgb[valid]
        vg = voxel_grid.VoxelGrid(
            img_xyz,
            voxel_size=self.voxel_size,
            attributes=[img_rgb],
        )
        return vg.voxel_centers, vg.voxel_attributes[0]

    def get_VGGT_vox_cdmap(self, idx):

        img_xyz = self.get_VGGT_xyz(idx)
        img_cd = self.get_change_map(idx)

        img_xyz = img_xyz.reshape(-1, 3)
        img_cd = img_cd.reshape(-1, 1)

        valid = ~np.isnan(img_xyz).any(axis=1)
        img_xyz = img_xyz[valid]
        img_cd = img_cd[valid]

        vg = voxel_grid.VoxelGrid(
            img_xyz,
            voxel_size=self.voxel_size,
            attributes=[img_cd],
        )
        return vg.voxel_centers, vg.voxel_attributes[0]
