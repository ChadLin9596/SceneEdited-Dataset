import os
import json
import cv2
import hashlib
import pickle
import pptk.kdtree

import numpy as np
import py_utils.utils
import py_utils.utils_img
import py_utils.utils_cache
import py_utils.utils_open3d
import py_utils.voxel_grid as voxel_grid

import scene_point_etk.utils as scene_utils

from .misc import mixins
from . import scene_edited
from .misc.img_seq import (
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


def _init_root(config_path=os.path.join(_file, "../../../config.json")):
    global ROOT
    with open(config_path, "r") as f:
        config = json.load(f)
    ROOT = config["cached_scene_edited_root"]


_init_root()


class SingleScene(
    mixins.YOLOMixin,
    mixins.DepV3Mixin,
    mixins.VggtMixin,
    mixins.MASt3RMixin,
    mixins.DUSt3RMixin,
    mixins.ColMapMixin,
    mixins.MapAnythingMixin,
    mixins.MeshMixin,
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
        conf_level=1.0,
        masked_out_car=True,
    ):

        # initialize scene_edited.SingleScene
        super().__init__(scene_id, version, cameras)

        self.idx_to_chunk_idxs = self._prepare_chunk_info()

        self.min_dist = min_dist
        self.max_dist = max_dist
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

        # calibration
        vision_uid = {
            "min_dist": min_dist,
            "max_dist": max_dist,
            "conf_level": conf_level,
            "masked_out_car": self.masked_out_car,
        }
        vision_uid = pickle.dumps(vision_uid)
        vision_uid = hashlib.sha256(vision_uid).hexdigest()[:8]

        # cached roots
        # fmt: off
        join = os.path.join
        version = "NULL" if version is None else version

        # root_img:    cache vggt's results and images
        # root_edited: cache point clouds
        # root_vision: cache calibrated vggt point cloud
        self._cached_root_img    = join(ROOT, scene_id, cam_uid)
        self._cached_root_edited = join(ROOT, f"{scene_id}.{version}", dis_uid)
        self._cached_root_vision = join(ROOT, f"{scene_id}.NULL", vision_uid)
        # fmt: on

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
        lambda self: self._cached_root_edited,
        lambda self: f"added_vox_center.npy",
        serializer="numpy",
    )
    def added_vox_center(self):
        # overrided added_vox_center property

        vox_center = super().added_vox_center
        if len(vox_center) == 0:
            return vox_center

        FOV_masks = np.zeros(len(vox_center), dtype=bool)
        for idx in range(len(self)):
            M = py_utils.utils_img.is_points_in_FOV(
                vox_center,
                self.get_intrinsic(idx),
                self.get_extrinsic(idx),
                *self.get_figsize(idx),
                min_distance=self.min_dist,
                max_distance=self.max_dist,
                closest_only=False,
            )
            FOV_masks = FOV_masks | M

        return vox_center[FOV_masks]

    @py_utils.utils_cache.cache_to_file(
        lambda self: self._cached_root_edited,
        lambda self: f"deleted_vox_center.npy",
        serializer="numpy",
    )
    def deleted_vox_center(self):
        # overrided deleted_vox_center property

        vox_center = super().deleted_vox_center
        if len(vox_center) == 0:
            return vox_center

        FOV_masks = np.zeros(len(vox_center), dtype=bool)
        for idx in range(len(self)):
            M = py_utils.utils_img.is_points_in_FOV(
                vox_center,
                self.get_intrinsic(idx),
                self.get_extrinsic(idx),
                *self.get_figsize(idx),
                min_distance=self.min_dist,
                max_distance=self.max_dist,
                closest_only=False,
            )
            FOV_masks = FOV_masks | M

        return vox_center[FOV_masks]

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx, ratio: self._cached_root_vision,
        lambda self, idx, ratio: f"visible_ori_sweeps_inds.{idx}.{ratio}.npy",
        serializer="numpy",
    )
    def get_visible_origin_lidar_sweeps_indices(self, idx, ratio):

        xyz = self.visible_origin_lidar_sweeps_xyz()

        ind = py_utils.utils_img.points_to_index_map(
            xyz,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        M = ind >= 0

        if ratio < 1.0:

            H, W = self.get_figsize(idx)
            _H = int(H * ratio)
            _W = int(W * ratio)
            resized_cam = self.cameras.resize(_H, _W)

            cam_idx, img_idx = self._idx_to_img_idx[idx]
            _K = resized_cam.get_a_camera(cam_idx).intrinsic
            _E = resized_cam.get_a_camera(cam_idx).extrinsic[img_idx]

            # point index that is visible at 1*ratio resolution
            resized_ind = py_utils.utils_img.points_to_index_map(
                xyz,
                _K,
                _E,
                _H,
                _W,
                min_distance=self.min_dist,
                max_distance=self.max_dist,
            )

            mask = np.isin(
                ind[M],
                resized_ind[resized_ind >= 0],
                assume_unique=True,
            )
            M[M] = M[M] & mask

        ind[~M] = -1
        return ind

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx, ratio: self._cached_root_vision,
        lambda self, idx, ratio: f"visible_ori_sweeps_xyz.{idx}.{ratio}.npy",
        serializer="numpy",
    )
    def get_visible_origin_lidar_sweeps_xyz(self, idx, ratio=1.0):

        xyz = self.visible_origin_lidar_sweeps_xyz()

        tgt_shp = self.get_figsize(idx) + (3,)

        point_map = np.full(tgt_shp, np.nan, dtype=np.float64)
        ind = py_utils.utils_img.points_to_index_map(
            xyz,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        M = ind >= 0

        if ratio < 1.0:

            H, W = self.get_figsize(idx)
            _H = int(H * ratio)
            _W = int(W * ratio)
            resized_cam = self.cameras.resize(_H, _W)

            cam_idx, img_idx = self._idx_to_img_idx[idx]
            _K = resized_cam.get_a_camera(cam_idx).intrinsic
            _E = resized_cam.get_a_camera(cam_idx).extrinsic[img_idx]

            # point index that is visible at 1*ratio resolution
            resized_ind = py_utils.utils_img.points_to_index_map(
                xyz,
                _K,
                _E,
                _H,
                _W,
                min_distance=self.min_dist,
                max_distance=self.max_dist,
            )

            mask = np.isin(
                ind[M],
                resized_ind[resized_ind >= 0],
                assume_unique=True,
            )
            M[M] = M[M] & mask

        point_map[M] = xyz[ind[M]]
        return point_map

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx, ratio: self._cached_root_edited,
        lambda self, idx, ratio: f"visible_edi_sweeps_xyz.{idx}.{ratio}.npy",
        serializer="numpy",
    )
    def get_visible_edited_lidar_sweeps_xyz(self, idx, ratio=1.0):

        xyz = self.visible_edited_lidar_sweeps_xyz()

        tgt_shp = self.get_figsize(idx) + (3,)

        point_map = np.full(tgt_shp, np.nan, dtype=np.float64)
        ind = py_utils.utils_img.points_to_index_map(
            xyz,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        M = ind >= 0

        if ratio < 1.0:

            H, W = self.get_figsize(idx)
            _H = int(H * ratio)
            _W = int(W * ratio)
            resized_cam = self.cameras.resize(_H, _W)

            cam_idx, img_idx = self._idx_to_img_idx[idx]
            _K = resized_cam.get_a_camera(cam_idx).intrinsic
            _E = resized_cam.get_a_camera(cam_idx).extrinsic[img_idx]

            # point index that is visible at 1*ratio resolution
            resized_ind = py_utils.utils_img.points_to_index_map(
                xyz,
                _K,
                _E,
                _H,
                _W,
                min_distance=self.min_dist,
                max_distance=self.max_dist,
            )

            mask = np.isin(
                ind[M],
                resized_ind[resized_ind >= 0],
                assume_unique=True,
            )
            M[M] = M[M] & mask

        point_map[M] = xyz[ind[M]]
        return point_map

    def unchanged_vox_nearest_center_point_map(self, idx):

        vox = self.unchanged_vox_center()

        tgt_shp = self.get_figsize(idx) + (3,)
        point_map = np.full(tgt_shp, np.nan, dtype=np.float64)
        ind = py_utils.utils_img.points_to_index_map(
            vox,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        M = ind >= 0
        point_map[M] = vox[ind[M]]
        return point_map

    @py_utils.utils_cache.cache_to_file(
        lambda self: self._cached_root_edited,
        lambda self: f"unchanged_vox_center.npy",
        serializer="numpy",
    )
    def unchanged_vox_center(self):
        # overrided unchanged_vox_center property

        vox_center = super().unchanged_vox_center
        if len(vox_center) == 0:
            return vox_center

        FOV_masks = np.zeros(len(vox_center), dtype=bool)
        for idx in range(len(self)):
            M = py_utils.utils_img.is_points_in_FOV(
                vox_center,
                self.get_intrinsic(idx),
                self.get_extrinsic(idx),
                *self.get_figsize(idx),
                min_distance=self.min_dist,
                max_distance=self.max_dist,
                closest_only=False,
            )
            FOV_masks = FOV_masks | M

        return vox_center[FOV_masks]

    def get_unchanged_vox_nearest_point_map(self, idx):

        xyz = self.unchanged_xyz
        point_map = np.full(
            self.get_figsize(idx) + (3,),
            np.nan,
            dtype=np.float64,
        )

        ind = py_utils.utils_img.points_to_index_map(
            xyz,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        M = ind >= 0
        point_map[M] = xyz[ind[M]]
        return point_map

    def get_unchanged_vox_nearest_center_point_map(self, idx):

        vox = self.unchanged_vox_center()
        point_map = np.full(
            self.get_figsize(idx) + (3,),
            np.nan,
            dtype=np.float64,
        )

        ind = py_utils.utils_img.points_to_index_map(
            vox,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        M = ind >= 0
        point_map[M] = vox[ind[M]]
        return point_map

    def get_added_vox_nearest_center_point_map(self, idx):

        vox = self.added_vox_center()
        point_map = np.full(
            self.get_figsize(idx) + (3,),
            np.nan,
            dtype=np.float64,
        )

        ind = py_utils.utils_img.points_to_index_map(
            vox,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        M = ind >= 0
        point_map[M] = vox[ind[M]]
        return point_map

    def get_deleted_vox_nearest_center_point_map(self, idx):

        vox = self.deleted_vox_center()
        point_map = np.full(
            self.get_figsize(idx) + (3,),
            np.nan,
            dtype=np.float64,
        )

        ind = py_utils.utils_img.points_to_index_map(
            vox,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        M = ind >= 0
        point_map[M] = vox[ind[M]]
        return point_map

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"unchanged_vox_nearest_center.{idx}.npy",
        serializer="numpy",
    )
    def get_unchanged_vox_nearest_center(self, idx):

        vox = self.unchanged_vox_center()
        M = py_utils.utils_img.points_to_index_map(
            vox,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        return vox[M[M >= 0]]

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"added_vox_nearest_center.{idx}.npy",
        serializer="numpy",
    )
    def get_added_vox_nearest_center(self, idx):
        vox = self.added_vox_center()
        M = py_utils.utils_img.points_to_index_map(
            vox,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        return vox[M[M >= 0]]

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"deleted_vox_nearest_center.{idx}.npy",
        serializer="numpy",
    )
    def get_deleted_vox_nearest_center(self, idx):
        vox = self.deleted_vox_center()
        M = py_utils.utils_img.points_to_index_map(
            vox,
            self.get_intrinsic(idx),
            self.get_extrinsic(idx),
            *self.get_figsize(idx),
            min_distance=self.min_dist,
            max_distance=self.max_dist,
        )
        return vox[M[M >= 0]]

    ######################################
    # MESH FORMULATIONS                  #
    # at ROOT / SCENE_VERSION / DISTANCE #
    ######################################

    @py_utils.utils_cache.cache_to_file(
        lambda self: self._cached_root_edited,
        lambda self: f"deleted_meshes.pkl",
        serializer="pickle",
    )
    def _generate_deleted_mesh(self):
        return super()._generate_deleted_mesh()

    @py_utils.utils_cache.cache_to_file(
        lambda self: self._cached_root_edited,
        lambda self: f"unchanged_nonground_meshes.pkl",
        serializer="pickle",
    )
    def _generate_unchanged_nonground_meshes(self):
        return super()._generate_unchanged_nonground_meshes()

    @py_utils.utils_cache.cache_to_file(
        lambda self: self._cached_root_edited,
        lambda self: f"unchanged_ground_meshes.pkl",
        serializer="pickle",
    )
    def _generate_unchanged_ground_mesh(self):
        return super()._generate_unchanged_ground_mesh()

    @py_utils.utils_cache.cache_to_file(
        lambda self: self._cached_root_edited,
        lambda self: f"added_meshes.pkl",
        serializer="pickle",
    )
    def _generate_added_mesh(self):
        return super()._generate_added_mesh()

    @property
    def deleted_mesh(self):
        if hasattr(self, "_deleted_mesh"):
            return self._deleted_mesh

        x = self._generate_deleted_mesh()
        self._deleted_mesh = [x["vertices"]], [x["triangles"]]
        return self._deleted_mesh

    @property
    def unchanged_mesh(self):
        if hasattr(self, "_unchanged_mesh"):
            return self._unchanged_mesh

        nonground_mesh = self._generate_unchanged_nonground_meshes()
        ground_mesh = self._generate_unchanged_ground_mesh()

        vertices = [ground_mesh["vertices"]]
        triangles = [ground_mesh["triangles"]]
        for v in nonground_mesh.values():
            vertices.append(v["vertices"])
            triangles.append(v["triangles"])

        self._unchanged_mesh = vertices, triangles
        return self._unchanged_mesh

    @property
    def added_mesh(self):
        raise NotImplementedError

    def get_outdated_mesh_point_map(self, idx):

        vertices, triangles = self.unchanged_mesh

        # v, t = self.added_mesh()
        # vertices.append(v)
        # triangles.append(t)

        point_map = py_utils.utils_open3d.meshes_to_point_map(
            vertices,
            triangles,
            self.get_intrinsic(idx),
            np.linalg.inv(self.get_extrinsic(idx)),
            *self.get_figsize(idx),
        )
        return point_map

    def get_updated_mesh_point_map(self, idx):

        _vertices, _triangles = self.unchanged_mesh
        v, t = self.deleted_mesh
        vertices = _vertices + v
        triangles = _triangles + t

        point_map = py_utils.utils_open3d.meshes_to_point_map(
            vertices,
            triangles,
            self.get_intrinsic(idx),
            np.linalg.inv(self.get_extrinsic(idx)),
            *self.get_figsize(idx),
        )
        return point_map

    # def get_deleted_mesh_point_map(self, idx):

    #     mesh = self.deleted_mesh()
    #     point_map = py_utils.utils_open3d.mesh_to_point_map(
    #         mesh["vertices"],
    #         mesh["triangles"],
    #         self.get_intrinsic(idx),
    #         np.linalg.inv(self.get_extrinsic(idx)),
    #         *self.get_figsize(idx),
    #     )
    #     return point_map

    # def get_deleted_mesh_depth_map(self, idx):

    #     point_map = self.get_deleted_mesh_point_map(idx)
    #     valid_map = ~np.any(np.isnan(point_map), axis=-1)

    #     func = py_utils.utils_img._trans_from_world_to_camera
    #     H, W = self.get_figsize(idx)
    #     E = self.get_extrinsic(idx)

    #     depth_map = np.full((H, W), fill_value=np.inf, dtype=np.float64)
    #     depth_map[valid_map] = func(point_map[valid_map], E)[:, 2]
    #     return depth_map

    # def get_unchanged_mesh_point_map(self, idx):

    #     gnd_mesh = self.unchanged_ground_mesh()
    #     nongnd_meshes = self.unchanged_nonground_meshes()

    #     vertices = [gnd_mesh["vertices"]]
    #     triangles = [gnd_mesh["triangles"]]
    #     for v in nongnd_meshes.values():
    #         vertices.append(v["vertices"])
    #         triangles.append(v["triangles"])

    #     point_map = py_utils.utils_open3d.meshes_to_point_map(
    #         vertices,
    #         triangles,
    #         self.get_intrinsic(idx),
    #         np.linalg.inv(self.get_extrinsic(idx)),
    #         *self.get_figsize(idx),
    #     )
    #     return point_map

    # def get_unchanged_mesh_depth_map(self, idx):

    #     gnd_mesh = self.unchanged_ground_mesh()
    #     nongnd_meshes = self.unchanged_nonground_meshes()

    #     vertices = [gnd_mesh["vertices"]]
    #     triangles = [gnd_mesh["triangles"]]
    #     for v in nongnd_meshes.values():
    #         vertices.append(v["vertices"])
    #         triangles.append(v["triangles"])

    #     point_map = py_utils.utils_open3d.meshes_to_depth_map(
    #         vertices,
    #         triangles,
    #         self.get_intrinsic(idx),
    #         np.linalg.inv(self.get_extrinsic(idx)),
    #         *self.get_figsize(idx),
    #     )
    #     return point_map

    ######################################
    # PCD FORMULATIONS                   #
    # at ROOT / SCENE_VERSION / DISTANCE #
    ######################################

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"unchanged_vox_nearest_center.rgb.{idx}.npy",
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
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"added_vox_nearest_center.rgb.{idx}.npy",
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
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"deleted_vox_nearest_center.rgb.{idx}.npy",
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
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"change_map.missed.{idx}.npy",
        serializer="numpy",
    )
    def get_missed_change_map(self, idx):
        cd_mask = super()._get_missing_change_map(idx)
        return cd_mask

    def get_missed_change_map_2(self, idx):

        cd_map = self.get_missed_change_map(idx)
        sky_map = self.get_DA_sky(idx)
        car_map = self.get_yolo_car(idx)
        cd_map[sky_map | car_map] = False

        return cd_map

    # def get_missed_change_map2(self, idx, dist_threshold=7.0):

    #     cd_mask = self.get_missed_change_map(idx)
    #     lid_d = self.get_deleted_mesh_depth_map(idx)
    #     img_d = self.get_VGGT_depth(idx)

    #     valid_img_d = img_d != -1
    #     valid_lid_d = np.isfinite(lid_d)
    #     valid = valid_img_d & valid_lid_d
    #     cd_mask[~valid] = False

    #     valid_d = np.abs(lid_d - img_d) < dist_threshold
    #     cd_mask[~valid_d] = False
    #     return cd_mask

    # def get_missed_change_map3(self, idx):

    #     cd_mask = self.get_missed_change_map(idx)
    #     lid_c_d = self.get_deleted_mesh_depth_map(idx)
    #     lid_u_d = self.get_unchanged_mesh_depth_map(idx)
    #     foreground_map = lid_c_d > lid_u_d

    #     valid = np.isfinite(lid_c_d)
    #     cd_mask[~valid] = False
    #     cd_mask[foreground_map] = False
    #     return cd_mask

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"change_map.missed_3.{idx}.npy",
        serializer="numpy",
    )
    def get_missed_change_map_3(self, idx):

        out_pmap = self.get_outdated_mesh_point_map(idx)
        upd_pmap = self.get_updated_mesh_point_map(idx)
        E = self.get_extrinsic(idx)

        out_dmap = py_utils.utils_img.point_map_to_depth_image(out_pmap, E)
        upd_dmap = py_utils.utils_img.point_map_to_depth_image(upd_pmap, E)

        M_out = np.isfinite(out_dmap)
        M_upd = np.isfinite(upd_dmap)

        cd_map = M_upd & ~M_out

        M = M_upd & M_out
        cd_map[M] = upd_dmap[M] < out_dmap[M]
        return cd_map

    def get_missed_change_map_4(self, idx, ratios=[7, 6, 5, 4, 3, 2, 1]):

        cd_map = self.get_missed_change_map_2(idx)
        if not np.any(cd_map):
            return cd_map

        o_pt_map = self.get_visible_origin_lidar_sweeps_xyz(idx)
        e_pt_map = self.get_visible_edited_lidar_sweeps_xyz(idx)

        o_xyz = o_pt_map[np.all(np.isfinite(o_pt_map), axis=-1)]
        e_xyz = e_pt_map[np.all(np.isfinite(e_pt_map), axis=-1)]

        H, W = self.get_figsize(idx)

        cams = [self.cameras.resize(int(H / i), int(W / i)) for i in ratios]

        cam_idx, img_idx = self._idx_to_img_idx[idx]

        for cam in cams:

            _K = cam.get_a_camera(cam_idx).intrinsic
            _E = cam.get_a_camera(cam_idx).extrinsic[img_idx]
            _H, _W = cam.get_a_camera(cam_idx).figsize

            _o_dep = py_utils.utils_img.points_to_depth_image(
                o_xyz,
                _K,
                _E,
                _H,
                _W,
                invalid_value=np.inf,
            )
            _e_dep = py_utils.utils_img.points_to_depth_image(
                e_xyz,
                _K,
                _E,
                _H,
                _W,
                invalid_value=np.inf,
            )

            M1 = np.isfinite(_o_dep) & np.isfinite(_e_dep)
            M2 = _e_dep == _o_dep
            _cd_map = np.ones_like(M1, dtype=bool)
            _cd_map[M1 & M2] = False
            _cd_map = cv2.resize(
                _cd_map.astype(np.float64),
                (W, H),
                interpolation=cv2.INTER_NEAREST,
            )
            _cd_map = _cd_map > 0.5

            cd_map = _cd_map & cd_map

        return cd_map

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_edited,
        lambda self, idx: f"change_map.outdated.{idx}.npy",
        serializer="numpy",
    )
    def get_outdated_change_map(self, idx):
        cd_mask = super()._get_outdated_change_map(idx)
        return cd_mask

    #####################################
    # IMAGE                             #
    # CACHE at ROOT / SCENE ID / CAMERA #
    #####################################

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_img,
        lambda self, idx: f"RGB_img.{idx}.npy",
        serializer="numpy",
    )
    def get_RGB_img(self, idx):
        img = super().get_RGB_img(idx)
        return img

    @py_utils.utils_cache.cache_to_file(
        lambda self: self._cached_root_img,
        lambda self: f"origin_lidar_sweeps.xyz.npy",
        serializer="numpy",
    )
    def visible_origin_lidar_sweeps_xyz(self):

        xyz = self.origin_lidar_sweeps_xyz
        mask = self.cameras.FOV_mask(
            xyz,
            max_distance=self.max_dist,
            verbose=False,
        )
        visible_xyz = xyz[mask]
        return visible_xyz

    @py_utils.utils_cache.cache_to_file(
        lambda self: self._cached_root_img,
        lambda self: f"edited_lidar_sweeps.xyz.npy",
        serializer="numpy",
    )
    def visible_edited_lidar_sweeps_xyz(self):

        xyz = self.edited_lidar_sweeps_xyz
        mask = self.cameras.FOV_mask(
            xyz,
            max_distance=self.max_dist,
            verbose=False,
        )
        visible_xyz = xyz[mask]
        return visible_xyz

    ##################################
    # IMAGE TO 3D                    #
    # CACHE at ROOT / SCENE / CAMERA #
    ##################################

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"vggt.xyz.{idx}.npy",
        serializer="numpy",
    )
    def get_VGGT_xyz(self, idx):
        # cache VggtMixin
        xyz = super().get_VGGT_xyz(idx)
        return xyz

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"mast3r.xyz.{idx}.npy",
        serializer="numpy",
    )
    def get_MASt3R_xyz(self, idx):
        # cache MASt3RMixin
        xyz = super().get_MASt3R_xyz(idx)
        return xyz

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"dust3r.xyz.{idx}.npy",
        serializer="numpy",
    )
    def get_DUSt3R_xyz(self, idx):
        # cache DUSt3RMixin
        xyz = super().get_DUSt3R_xyz(idx)
        return xyz

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"colmap.xyz.{idx}.npy",
        serializer="numpy",
    )
    def get_COLMAP_xyz(self, idx):
        # cache ColMapMixin
        xyz = super()._get_COLMAP_xyz(idx)
        return xyz

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"mapany.xyz.{idx}.npy",
        serializer="numpy",
    )
    def get_mapany_xyz(self, idx):
        # cache MapAnythingMixin
        xyz = super()._get_mapany_xyz(idx)
        return xyz

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"depany.xyz.{idx}.npy",
        serializer="numpy",
    )
    def get_DA_xyz(self, idx):
        return super().get_DA_xyz(idx)

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"depany.sky.{idx}.npy",
        serializer="numpy",
    )
    def get_DA_sky(self, idx):
        return super().get_DA_sky(idx, self.cameras)

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"yolo.car.{idx}.npy",
        serializer="numpy",
    )
    def get_yolo_car(self, idx):
        return super().get_yolo_car(idx, self.cameras)

    @py_utils.utils_cache.cache_to_file(
        lambda self, idx: self._cached_root_vision,
        lambda self, idx: f"yolo.semantic.{idx}.npy",
        serializer="numpy",
    )
    def get_yolo_semantic(self, idx):
        return super().get_yolo_semantic(idx, self.cameras)

    ############################
    # IMAGE TO 3D VOXEL        #
    ############################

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

    def get_mapany_vox_rgb(self, idx):

        img_xyz = self.get_mapany_xyz(idx)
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

    def get_DA_vox_rgb(self, idx):

        img_xyz = self.get_DA_xyz(idx)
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

    def get_colmap_vox_rgb(self, idx):

        img_xyz = self.get_COLMAP_xyz(idx)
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
        img_cd = self.get_missed_change_map(idx)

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
