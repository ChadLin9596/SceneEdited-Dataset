import os
import pickle
import subprocess
import shutil
import tempfile
import sqlite3
import pptk.kdtree
from PIL import Image

import numpy as np
import py_utils.utils
import py_utils.utils_colmap
import py_utils.utils_img
import py_utils.utils_align
import py_utils.utils_open3d

import scene_point_etk.argoverse2 as argo2
import scene_point_etk.utils as scene_utils
import scene_point_etk.evaluation as evaluation

import py_utils.voxel_grid as voxel_grid

from .img_seq import (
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
    _get_info_from_mapanything,
    _get_semantic_info_from_yolo26,
)


class YOLOMixin:

    scene_id = ""
    _cached_root_img = ""

    def _cached_YOLO26_info(self):

        if hasattr(self, "_yolo26_info_memo"):
            return self._yolo26_info_memo

        path = os.path.join(self._cached_root_img, "yolo_info.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self._yolo26_info_memo = pickle.load(f)
            return self._yolo26_info_memo

        results = _get_info_from_yolo26(self.scene_id)
        os.makedirs(self._cached_root_img, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(results, f)

        self._yolo26_info_memo = results
        return self._yolo26_info_memo

    def _cached_YOLO26_semantic_info(self):

        if hasattr(self, "_yolo26_semantic_memo"):
            return self._yolo26_semantic_memo

        path = os.path.join(self._cached_root_img, "yolo_semantic_info.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self._yolo26_semantic_memo = pickle.load(f)
            return self._yolo26_semantic_memo

        results = _get_semantic_info_from_yolo26(self.scene_id)
        os.makedirs(self._cached_root_img, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(results, f)

        self._yolo26_semantic_memo = results
        return self._yolo26_semantic_memo

    def _get_yolo_car(self, idx, target_cam):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)

        yolo_img_seq = _hardcoded_camera_yolo26(self.scene_id)
        yolo_img_seq = yolo_img_seq.get_a_camera(cam_idx)
        targ_img_seq = target_cam.get_a_camera(cam_idx)

        car_mask = self._cached_YOLO26_info()[cam][img_idx]
        if yolo_img_seq.unique_id == targ_img_seq.unique_id:
            return car_mask

        car_mask = yolo_img_seq._reverse_transforms(car_mask)
        car_mask = targ_img_seq._apply_transforms(car_mask)
        return car_mask

    def _get_yolo_semantic(self, idx, target_cam):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)

        yolo_img_seq = _hardcoded_camera_yolo26(self.scene_id)
        yolo_img_seq = yolo_img_seq.get_a_camera(cam_idx)
        targ_img_seq = target_cam.get_a_camera(cam_idx)

        semantic_mask = self._cached_YOLO26_semantic_info()[cam][img_idx]
        if yolo_img_seq.unique_id == targ_img_seq.unique_id:
            return semantic_mask

        semantic_mask = yolo_img_seq._reverse_transforms(semantic_mask)
        semantic_mask = targ_img_seq._apply_transforms(semantic_mask)
        return semantic_mask


class DepV3Mixin:

    scene_id = ""
    _cached_root_img = ""

    def _cached_DA_info(self):

        if hasattr(self, "_da_info_memo"):
            return self._da_info_memo

        path = os.path.join(self._cached_root_img, "da_info.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self._da_info_memo = pickle.load(f)
            return self._da_info_memo

        results = {}
        camera_seq = _hardcoded_camera_DA3(self.scene_id)
        depths = _get_depth_from_DA3(self.scene_id)
        skies = _get_sky_from_DA3(self.scene_id)

        for img_seq in camera_seq.list_image_sequences():
            cam = img_seq.camera
            results[cam] = {
                "depths": np.stack(depths[cam]),
                "skies": np.stack(skies[cam]),
            }

        os.makedirs(self._cached_root_img, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(results, f)
        self._da_info_memo = results
        return self._da_info_memo

    def _get_DA_xyz(self, idx):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(cam_idx)
        info = self._cached_DA_info()[cam]

        img_seq = self.cameras.list_image_sequences()[cam_idx]
        D = info["depths"][img_idx]
        xyz = py_utils.utils_img.depth_image_to_points(
            D,
            img_seq.intrinsic,
            img_seq.extrinsic[img_idx],
            *img_seq.figsize,
        )
        xyz = xyz.reshape(*img_seq.figsize, 3)

        valid = info["skies"][img_idx] <= 0.5
        valid[D < self.min_dist] = False
        valid[D > self.max_dist] = False
        valid[self._get_yolo_car(idx, self.cameras)] = False
        xyz[~valid] = np.nan
        return xyz

    def _get_DA_sky(self, idx, target_cam):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)

        dep3_img_seq = _hardcoded_camera_DA3(self.scene_id)
        dep3_img_seq = dep3_img_seq.get_a_camera(cam_idx)
        targ_img_seq = target_cam.get_a_camera(cam_idx)

        sky = self._cached_DA_info()[cam]["skies"][img_idx]
        if dep3_img_seq.unique_id == targ_img_seq.unique_id:
            return sky

        sky = dep3_img_seq._reverse_transforms(sky)
        sky = targ_img_seq._apply_transforms(sky)
        return sky


#############
# BASELINES #
#############


class VggtMixin:

    scene_id = ""
    _cached_root_img = ""

    def _cached_VGGT_info(self):

        if hasattr(self, "_vggt_info_memo"):
            return self._vggt_info_memo

        path = os.path.join(self._cached_root_img, "vggt_info.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self._vggt_info_memo = pickle.load(f)
            return self._vggt_info_memo

        results = _get_info_from_vggt(self.scene_id)
        os.makedirs(self._cached_root_img, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(results, f)

        self._vggt_info_memo = results
        return self._vggt_info_memo

    def get_VGGT_raw_xyz(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_VGGT_info()[cam]["dense_pts3d"][img_idx]

    def get_VGGT_raw_conf(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_VGGT_info()[cam]["dense_confs"][img_idx]

    def get_VGGT_raw_intrinsic(self, idx):
        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_VGGT_info()[cam]["intrinsics"][img_idx]

    def get_VGGT_raw_extrinsic(self, idx):
        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_VGGT_info()[cam]["extrinsics"][img_idx]

    def _get_VGGT_xyz(
        self,
        idx,
        s=1.0,
        R=np.eye(3),
        t=np.zeros(3),
        masked_out_dist=True,
        masked_out_sky=True,
    ):
        """Apply a precomputed Umeyama transform (s, R, t) to raw VGGT pts3d.

        Sky pixels are set to nan after transforming.
        """
        raw_xyz = self.get_VGGT_raw_xyz(idx)
        raw_conf = self.get_VGGT_raw_conf(idx)

        H, W = raw_xyz.shape[:2]
        raw_xyz = raw_xyz.reshape(-1, 3)
        img_xyz = (s * R @ raw_xyz.T).T + t
        img_xyz = img_xyz.reshape(H, W, 3)

        # confidence filter
        img_xyz[raw_conf <= self.conf_level] = np.nan

        # distance filter
        if masked_out_dist:
            E = self.get_extrinsic(idx)
            sensor_pos = E[:3, 3]
            dist = np.linalg.norm(img_xyz - sensor_pos, axis=-1)
            img_xyz[dist < self.min_dist] = np.nan
            img_xyz[dist > self.max_dist] = np.nan

        # sky filter
        if masked_out_sky:
            vggt_cam = _hardcoded_camera_vggt(self.scene_id)
            sky = self._get_DA_sky(idx, vggt_cam)
            img_xyz[sky > 0.5] = np.nan

        # car filter
        if self.masked_out_car:
            vggt_cam = _hardcoded_camera_vggt(self.scene_id)
            car_mask = self._get_yolo_car(idx, vggt_cam)
            img_xyz[car_mask] = np.nan

        return img_xyz

    def _calibrate_vggt_xyz(self, idx):

        cam_idx, img_idx = self._idx_to_img_idx[idx]

        # vggt or DA have exact process on img_seq
        img_seq = _hardcoded_camera_vggt(self.scene_id).get_a_camera(cam_idx)

        # prepare input for calibration
        all_raw_xyz = []
        all_lid_xyz = []

        for j in self.idx_to_chunk_idxs[idx]:

            # origin voxels = unchanged vox + deleted vox
            # use origin voxels for calibration => calibration won't
            # be changed whether outdated version is
            unchanged_vox = self.get_unchanged_vox_nearest_center(j)
            deleted_vox = self.get_deleted_vox_nearest_center(j)
            ref_xyz = [unchanged_vox, deleted_vox]
            ref_xyz = np.concatenate(ref_xyz, axis=0)

            # project ref_xyz to that particular image &
            # get ref_xyz indices map
            _, img_idx = self._idx_to_img_idx[j]
            index_map = img_seq.get_a_point_index_map(img_idx, ref_xyz)
            valid = index_map >= 0

            shp = index_map.shape + (3,)
            lid_xyz_j = np.full(shp, np.nan, dtype=np.float32)
            lid_xyz_j[valid] = ref_xyz[index_map[valid]]

            raw_xyz_j = self._get_VGGT_xyz(
                j,
                masked_out_dist=False,
                masked_out_sky=True,
            )

            M = ~np.any(np.isnan(raw_xyz_j), axis=-1)
            M = M & ~np.any(np.isnan(lid_xyz_j), axis=-1)

            all_raw_xyz.append(raw_xyz_j[M])
            all_lid_xyz.append(lid_xyz_j[M])

        all_raw_xyz = np.concatenate(all_raw_xyz, axis=0)
        all_lid_xyz = np.concatenate(all_lid_xyz, axis=0)

        s, R, t, _ = py_utils.utils_align.umeyama_ransac_alignment(
            all_raw_xyz,
            all_lid_xyz,
            with_scale=True,
            max_iterations=100,
            inlier_threshold=0.05,
            min_samples=4,
            seed=123,
        )
        return s, R, t

    def get_VGGT_xyz(self, idx):

        s, R, t = self._calibrate_vggt_xyz(idx)
        xyz = self._get_VGGT_xyz(idx, s, R, t)
        return xyz

    def get_VGGT_cd_map(self, idx):

        cam_idx, _ = self._idx_to_img_idx[idx]

        src_img_seq = self.cameras.get_a_camera(cam_idx)
        tgt_img_seq = _hardcoded_camera_vggt(self.scene_id)
        tgt_img_seq = tgt_img_seq.get_a_camera(cam_idx)

        cd_map = self.get_change_map(idx)
        if src_img_seq.unique_id == tgt_img_seq.unique_id:
            return cd_map

        cd_map = src_img_seq._reverse_transforms(cd_map)
        cd_map = tgt_img_seq._apply_transforms(cd_map)
        return cd_map

    def get_VGGT_ground_map(self, idx):

        xyz = self.get_VGGT_xyz(idx)
        valid_2d = ~np.any(np.isnan(xyz), axis=-1)
        valid_1d = np.where(valid_2d.reshape(-1))[0]

        H, W = xyz.shape[:2]
        ground_map = np.zeros(H * W, dtype=bool)

        _xyz = xyz[valid_2d]
        _, ground_I = scene_utils.infer_ground_points_by_av2_log_id(
            self.scene_id,
            _xyz,
            threshold=0.5,
            return_indices=True,
        )
        ground_map[valid_1d[ground_I]] = True
        ground_map = ground_map.reshape(H, W)
        return ground_map


class MASt3RMixin:

    scene_id = ""
    _cached_root_img = ""

    def _cached_MAST3R_info(self):

        if hasattr(self, "_mast3r_info_memo"):
            return self._mast3r_info_memo

        path = os.path.join(self._cached_root_img, "mast3r_info.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self._mast3r_info_memo = pickle.load(f)
            return self._mast3r_info_memo

        results = _get_info_from_mast3r(self.scene_id)
        os.makedirs(self._cached_root_img, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(results, f)

        self._mast3r_info_memo = results
        return self._mast3r_info_memo

    def get_MASt3R_raw_xyz(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_MAST3R_info()[cam]["dense_pts3d"][img_idx]

    def get_MASt3R_raw_conf(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_MAST3R_info()[cam]["dense_confs"][img_idx]

    def _get_MASt3R_xyz(
        self,
        idx,
        s=1.0,
        R=np.eye(3),
        t=np.zeros(3),
        masked_out_dist=True,
        masked_out_sky=True,
        masked_out_car=True,
    ):

        raw_xyz = self.get_MASt3R_raw_xyz(idx)
        raw_conf = self.get_MASt3R_raw_conf(idx)

        H, W = raw_xyz.shape[:2]
        raw_xyz = raw_xyz.reshape(-1, 3)
        img_xyz = (s * R @ raw_xyz.T).T + t
        img_xyz = img_xyz.reshape(H, W, 3)

        # confidence filter
        img_xyz[raw_conf <= self.conf_level] = np.nan

        # distance filter
        if masked_out_dist:
            E = self.get_extrinsic(idx)
            sensor_pos = E[:3, 3]
            dist = np.linalg.norm(img_xyz - sensor_pos, axis=-1)
            img_xyz[dist < self.min_dist] = np.nan
            img_xyz[dist > self.max_dist] = np.nan

        # sky filter
        if masked_out_sky:
            vggt_cam = _hardcoded_camera_mast3r(self.scene_id)
            sky = self._get_DA_sky(idx, vggt_cam)
            img_xyz[sky > 0.5] = np.nan

        # car filter
        if masked_out_car:
            vggt_cam = _hardcoded_camera_mast3r(self.scene_id)
            car_mask = self._get_yolo_car(idx, vggt_cam)
            img_xyz[car_mask] = np.nan

        return img_xyz

    def _calibrate_MASt3R_xyz(self, idx, masked_out_car=False):

        cam_idx, img_idx = self._idx_to_img_idx[idx]

        # vggt or DA have exact process on img_seq
        img_seq = _hardcoded_camera_mast3r(self.scene_id).get_a_camera(cam_idx)

        # prepare input for calibration
        all_raw_xyz = []
        all_lid_xyz = []

        for j in self.idx_to_chunk_idxs[idx]:

            # origin voxels = unchanged vox + deleted vox
            # use origin voxels for calibration => calibration won't
            # be changed whether outdated version is
            unchanged_vox = self.get_unchanged_vox_nearest_center(j)
            deleted_vox = self.get_deleted_vox_nearest_center(j)
            ref_xyz = [unchanged_vox, deleted_vox]
            ref_xyz = np.concatenate(ref_xyz, axis=0)

            # project ref_xyz to that particular image &
            # get ref_xyz indices map
            _, img_idx = self._idx_to_img_idx[j]
            index_map = img_seq.get_a_point_index_map(img_idx, ref_xyz)
            valid = index_map >= 0

            shp = index_map.shape + (3,)
            lid_xyz_j = np.full(shp, np.nan, dtype=np.float32)
            lid_xyz_j[valid] = ref_xyz[index_map[valid]]

            raw_xyz_j = self._get_MASt3R_xyz(
                j,
                masked_out_dist=False,
                masked_out_sky=True,
                masked_out_car=masked_out_car,
            )
            M = ~np.any(np.isnan(raw_xyz_j), axis=-1)
            M = M & ~np.any(np.isnan(lid_xyz_j), axis=-1)

            all_raw_xyz.append(raw_xyz_j[M])
            all_lid_xyz.append(lid_xyz_j[M])

        all_raw_xyz = np.concatenate(all_raw_xyz, axis=0)
        all_lid_xyz = np.concatenate(all_lid_xyz, axis=0)

        s, R, t, _ = py_utils.utils_align.umeyama_ransac_alignment(
            all_raw_xyz,
            all_lid_xyz,
            with_scale=True,
            max_iterations=100,
            inlier_threshold=0.05,
            min_samples=4,
            seed=123,
        )
        return s, R, t

    def get_MASt3R_xyz(self, idx):

        s, R, t = self._calibrate_MASt3R_xyz(idx)
        xyz = self._get_MASt3R_xyz(idx, s, R, t)
        return xyz

    def get_MASt3R_cd_map(self, idx):

        cam_idx, _ = self._idx_to_img_idx[idx]

        src_img_seq = self.cameras.get_a_camera(cam_idx)
        tgt_img_seq = _hardcoded_camera_mast3r(self.scene_id)
        tgt_img_seq = tgt_img_seq.get_a_camera(cam_idx)

        cd_map = self.get_change_map(idx)
        if src_img_seq.unique_id == tgt_img_seq.unique_id:
            return cd_map

        cd_map = src_img_seq._reverse_transforms(cd_map)
        cd_map = tgt_img_seq._apply_transforms(cd_map)
        return cd_map


class DUSt3RMixin:

    scene_id = ""
    _cached_root_img = ""

    def _cached_DUST3R_info(self):

        if hasattr(self, "_dust3r_info_memo"):
            return self._dust3r_info_memo

        path = os.path.join(self._cached_root_img, "dust3r_info.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self._dust3r_info_memo = pickle.load(f)
            return self._dust3r_info_memo

        results = _get_info_from_dust3r(self.scene_id)
        os.makedirs(self._cached_root_img, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(results, f)

        self._dust3r_info_memo = results
        return self._dust3r_info_memo

    def get_DUSt3R_raw_xyz(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_DUST3R_info()[cam]["dense_pts3d"][img_idx]

    def get_DUSt3R_raw_conf(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_DUST3R_info()[cam]["dense_confs"][img_idx]

    def _get_DUSt3R_xyz(
        self,
        idx,
        s=1.0,
        R=np.eye(3),
        t=np.zeros(3),
        masked_out_dist=True,
        masked_out_sky=True,
        masked_out_car=True,
    ):

        raw_xyz = self.get_DUSt3R_raw_xyz(idx)
        raw_conf = self.get_DUSt3R_raw_conf(idx)

        H, W = raw_xyz.shape[:2]
        raw_xyz = raw_xyz.reshape(-1, 3)
        img_xyz = (s * R @ raw_xyz.T).T + t
        img_xyz = img_xyz.reshape(H, W, 3)

        # confidence filter
        img_xyz[raw_conf <= self.conf_level] = np.nan

        # distance filter
        if masked_out_dist:
            E = self.get_extrinsic(idx)
            sensor_pos = E[:3, 3]
            dist = np.linalg.norm(img_xyz - sensor_pos, axis=-1)
            img_xyz[dist < self.min_dist] = np.nan
            img_xyz[dist > self.max_dist] = np.nan

        # sky filter
        if masked_out_sky:
            vggt_cam = _hardcoded_camera_dust3r(self.scene_id)
            sky = self._get_DA_sky(idx, vggt_cam)
            img_xyz[sky > 0.5] = np.nan

        # car filter
        if masked_out_car:
            vggt_cam = _hardcoded_camera_dust3r(self.scene_id)
            car_mask = self._get_yolo_car(idx, vggt_cam)
            img_xyz[car_mask] = np.nan

        return img_xyz

    def _calibrate_DUSt3R_xyz(self, idx, masked_out_car=False):

        cam_idx, img_idx = self._idx_to_img_idx[idx]

        # vggt or DA have exact process on img_seq
        img_seq = _hardcoded_camera_dust3r(self.scene_id).get_a_camera(cam_idx)

        # prepare input for calibration
        all_raw_xyz = []
        all_lid_xyz = []

        for j in self.idx_to_chunk_idxs[idx]:

            # origin voxels = unchanged vox + deleted vox
            # use origin voxels for calibration => calibration won't
            # be changed whether outdated version is
            unchanged_vox = self.get_unchanged_vox_nearest_center(j)
            deleted_vox = self.get_deleted_vox_nearest_center(j)
            ref_xyz = [unchanged_vox, deleted_vox]
            ref_xyz = np.concatenate(ref_xyz, axis=0)

            # project ref_xyz to that particular image &
            # get ref_xyz indices map
            _, img_idx = self._idx_to_img_idx[j]
            index_map = img_seq.get_a_point_index_map(img_idx, ref_xyz)
            valid = index_map >= 0

            shp = index_map.shape + (3,)
            lid_xyz_j = np.full(shp, np.nan, dtype=np.float32)
            lid_xyz_j[valid] = ref_xyz[index_map[valid]]

            raw_xyz_j = self._get_DUSt3R_xyz(
                j,
                masked_out_dist=False,
                masked_out_sky=True,
                masked_out_car=masked_out_car,
            )
            M = ~np.any(np.isnan(raw_xyz_j), axis=-1)
            M = M & ~np.any(np.isnan(lid_xyz_j), axis=-1)

            all_raw_xyz.append(raw_xyz_j[M])
            all_lid_xyz.append(lid_xyz_j[M])

        all_raw_xyz = np.concatenate(all_raw_xyz, axis=0)
        all_lid_xyz = np.concatenate(all_lid_xyz, axis=0)

        s, R, t, _ = py_utils.utils_align.umeyama_ransac_alignment(
            all_raw_xyz,
            all_lid_xyz,
            with_scale=True,
            max_iterations=100,
            inlier_threshold=0.05,
            min_samples=4,
            seed=123,
        )
        return s, R, t

    def get_DUSt3R_xyz(self, idx):

        s, R, t = self._calibrate_DUSt3R_xyz(idx)
        xyz = self._get_DUSt3R_xyz(idx, s, R, t)
        return xyz

    def get_DUSt3R_cd_map(self, idx):

        cam_idx, _ = self._idx_to_img_idx[idx]

        src_img_seq = self.cameras.get_a_camera(cam_idx)
        tgt_img_seq = _hardcoded_camera_dust3r(self.scene_id)
        tgt_img_seq = tgt_img_seq.get_a_camera(cam_idx)

        cd_map = self.get_change_map(idx)
        if src_img_seq.unique_id == tgt_img_seq.unique_id:
            return cd_map

        cd_map = src_img_seq._reverse_transforms(cd_map)
        cd_map = tgt_img_seq._apply_transforms(cd_map)
        return cd_map


class ColMapMixin:

    def _get_info_from_colmap(self):
        """
        assume colmap cli has been installed
        assume DepV3Mixin & YOLOMixin have been inherited
        """

        if len(self.cameras) != 1:
            raise NotImplementedError()

        project_dir = tempfile.mkdtemp(prefix="colmap_")

        # fmt: off
        images_dir =       os.path.join(project_dir, "images")
        masks_dir =        os.path.join(project_dir, "masks")
        sparse_dir =       os.path.join(project_dir, "sparse")
        triangulated_dir = os.path.join(project_dir, "triangulated", "sparse")
        dense_dir =        os.path.join(project_dir, "dense")
        dense_depth_dir =  os.path.join(project_dir, "dense", "stereo", "depth_maps")
        dense_normal_dir = os.path.join(project_dir, "dense", "stereo", "normal_maps")
        db_path =          os.path.join(project_dir, "database.db")

        os.makedirs(images_dir,       exist_ok=False)
        os.makedirs(masks_dir,        exist_ok=False)
        os.makedirs(sparse_dir,       exist_ok=False)
        os.makedirs(triangulated_dir, exist_ok=False)
        os.makedirs(dense_dir,        exist_ok=False)
        # fmt: on

        N = len(self)
        n_fill = len(str(N)) + 1

        print(f"project: {project_dir}")
        print("[1/7] writing images and masks")
        for i in range(N):

            img = (self.get_RGB_img(i) * 255).astype(np.uint8)
            sky_mask = self._get_DA_sky(i, self.cameras)  # DepV3Mixin
            mov_mask = self.get_yolo_car(i, self.cameras)  # YOLOMixin

            # sky & car -> 0, others -> 255
            combined = (sky_mask | mov_mask).astype(np.uint8) * 255
            combined = 255 - combined

            name = f"frame_{str(i + 1).zfill(n_fill)}.jpg"
            mask_path = os.path.join(masks_dir, name + ".png")
            img_path = os.path.join(images_dir, name)

            Image.fromarray(combined).save(mask_path)
            Image.fromarray(img).save(img_path)

        # assume all images come from a camera (shared intrinsic)
        K = self.get_intrinsic(0)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        camera_params = f"{fx},{fy},{cx},{cy}"

        # fmt: off
        print("[2/7] feature extraction")
        subprocess.run(
            [
                "colmap", "feature_extractor",
                "--database_path",             db_path,
                "--image_path",                images_dir,
                "--ImageReader.mask_path",     masks_dir,
                "--ImageReader.camera_model",  "PINHOLE",
                "--ImageReader.camera_params", camera_params,
                # assume all images come from a camera
                "--ImageReader.single_camera",            "1",
                "--SiftExtraction.max_num_features",      "16384",
                "--SiftExtraction.estimate_affine_shape", "1",
                "--SiftExtraction.domain_size_pooling",   "1",
            ],
            check=True,
        )
        # fmt: on

        # fmt: off
        print("[3/7] sequential matching")
        subprocess.run(
            [
                "colmap", "sequential_matcher",
                "--database_path", db_path,
                "--SequentialMatching.overlap",      "20",
                "--FeatureMatching.guided_matching", "1",
            ],
            check=True,
        )
        # fmt: on

        # fetch colmap internal id map
        db = sqlite3.connect(db_path)
        cmd = "SELECT image_id, name FROM images ORDER BY image_id"
        db_map = {}
        for img_id, name in db.execute(cmd).fetchall():
            db_map[name] = img_id
        db.close()

        # assume all images share the same height, width
        H, W = self.get_figsize(0)
        with open(os.path.join(sparse_dir, "cameras.txt"), "w") as fd:
            fd.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
            fd.write(f"1 PINHOLE {W} {H} {fx} {fy} {cx} {cy}")

        # fmt: off
        with open(os.path.join(sparse_dir, "images.txt"), "w") as fd:
            fd.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
            fd.write("# POINTS2D[] as (X, Y, POINT3D_ID)\n")

            for i in range(N):
                E = self.get_extrinsic(i)
                _R = E[:3, :3]
                _t = E[:3, 3]
                R = _R.T
                t = -_R.T @ _t
                Q = py_utils.utils.R_to_Q(R)
                qx, qy, qz, qw = Q
                tx, ty, tz = t

                name = f"frame_{str(i + 1).zfill(n_fill)}.jpg"
                fd.write(f"{db_map[name]} {qw} {qx} {qy} {qz} {tx} {ty} {tz} 1 {name}\n")
                fd.write("\n")
        # fmt: on
        with open(os.path.join(sparse_dir, "points3D.txt"), "w"):
            pass

        # fmt: off
        print("[4/7] point triangulation")
        subprocess.run(
            [
                "colmap", "point_triangulator",
                "--database_path", db_path,
                "--image_path",    images_dir,
                "--input_path",    sparse_dir,
                "--output_path",   triangulated_dir,
                "--Mapper.ba_refine_focal_length", "0",
                "--Mapper.ba_refine_extra_params", "0",
            ],
            check=True,
        )
        # fmt: on

        # fmt: off
        print("[5/7] image undistortion")
        subprocess.run(
            [
                "colmap", "image_undistorter",
                "--image_path", images_dir,
                "--input_path", triangulated_dir,
                "--output_path", dense_dir,
            ],
            check=True,
        )
        # fmt: on

        # fmt: off
        print("[6/7] patch match stereo")
        subprocess.run(
            [
                "colmap", "patch_match_stereo",
                "--workspace_path", dense_dir,
                "--PatchMatchStereo.num_iterations", "10",
                "--PatchMatchStereo.window_radius", "7",
                "--PatchMatchStereo.depth_min", "1",
                "--PatchMatchStereo.depth_max", "100",
                "--PatchMatchStereo.geom_consistency", "1",
            ],
            check=True,
        )
        # fmt: on

        print("[7/7] archive depth and normal")
        info = {
            "depth.photometric": [],
            "depth.geometric": [],
            "normal.photometric": [],
            "normal.geometric": [],
        }
        for i in range(N):

            name = f"frame_{str(i + 1).zfill(n_fill)}.jpg"
            p_name = name + ".photometric.bin"
            g_name = name + ".geometric.bin"

            f_dep_p = os.path.join(dense_depth_dir, p_name)
            f_dep_g = os.path.join(dense_depth_dir, g_name)
            f_nor_p = os.path.join(dense_normal_dir, p_name)
            f_nor_g = os.path.join(dense_normal_dir, g_name)

            read = py_utils.utils_colmap.read_bin
            info["depth.photometric"].append(read(f_dep_p))
            info["depth.geometric"].append(read(f_dep_g))
            info["normal.photometric"].append(read(f_nor_p))
            info["normal.geometric"].append(read(f_nor_g))

        print(f"done and remove {project_dir}")
        shutil.rmtree(project_dir)

        return info

    def _cached_COLMAP_info(self):

        if hasattr(self, "_colmap_info_memo"):
            return self._colmap_info_memo

        path = os.path.join(self._cached_root_img, "colmap_info.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self._colmap_info_memo = pickle.load(f)
            return self._colmap_info_memo

        results = self._get_info_from_colmap()
        os.makedirs(self._cached_root_img, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(results, f)

        self._colmap_info_memo = results
        return self._colmap_info_memo

    def _get_COLMAP_depth(self, idx):
        return self._cached_COLMAP_info()["depth.geometric"][idx][..., 0]

    def _get_COLMAP_xyz(self, idx):

        d = self._get_COLMAP_depth(idx)
        K = self.get_intrinsic(idx)
        E = self.get_extrinsic(idx)
        H, W = self.get_figsize(idx)
        xyz = py_utils.utils_img.depth_image_to_points(d, K, E, H, W)
        xyz = xyz.reshape(H, W, 3)

        valid_M = d > 0
        valid_M[d < self.min_dist] = False
        valid_M[d > self.max_dist] = False
        valid_M[self._get_yolo_car(idx, self.cameras)] = False
        valid_M[self._get_DA_sky(idx, self.cameras)] = False

        xyz[~valid_M] = np.nan
        return xyz

    def _get_COLMAP_normal(self, idx):
        return self._cached_COLMAP_info()["normal.geometric"][idx]


class MapAnythingMixin:

    def _cached_MapAnything_info(self):

        if hasattr(self, "_mapany_info_memo"):
            return self._mapany_info_memo

        path = os.path.join(self._cached_root_img, "mapany_info.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self._mapany_info_memo = pickle.load(f)
            return self._mapany_info_memo

        results = _get_info_from_mapanything(self.scene_id)
        os.makedirs(self._cached_root_img, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(results, f)

        self._mapany_info_memo = results
        return self._mapany_info_memo

    def _get_mapany_raw_xyz(self, idx):
        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)

        # H, W, 3
        return self._cached_MapAnything_info()[cam]["pts3d"][img_idx]

    def _get_mapany_depth(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_MapAnything_info()[cam]["depth_z"][img_idx]

    def _get_mapany_depth_along_ray(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_MapAnything_info()[cam]["depth_along_ray"][img_idx]

    def _get_mapany_ray_direction(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_MapAnything_info()[cam]["ray_directions"][img_idx]

    def _get_mapany_K(self, idx):

        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_MapAnything_info()[cam]["intrinsics"][img_idx]

    def _get_mapany_E(self, idx):
        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_MapAnything_info()[cam]["camera_poses"][img_idx]

    def _get_mapany_conf(self, idx):
        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_MapAnything_info()[cam]["conf"][img_idx]

    def _get_mapany_mask(self, idx):
        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        return self._cached_MapAnything_info()[cam]["mask"][img_idx]

    def _get_mapany_non_ambig_mask(self, idx):
        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        key = "non_ambiguous_mask"
        return self._cached_MapAnything_info()[cam][key][img_idx]

    def _get_mapany_non_ambig_mask_logits(self, idx):
        _, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(idx)
        key = "non_ambiguous_mask_logits"
        return self._cached_MapAnything_info()[cam][key][img_idx]

    def _get_mapany_xyz(self, idx):

        cam_idx, _ = self._idx_to_img_idx[idx]

        # H, W, 3
        xyz = self._get_mapany_raw_xyz(idx)
        H, W = xyz.shape[:2]
        xyz = xyz.reshape(-1, 3)

        # transform from mapany world frame (1st img)to the lidar world frame
        E = self.cameras.get_a_camera(cam_idx).extrinsic[0]
        R = E[:3, :3]
        t = E[:3, 3]
        xyz = (R @ xyz.T).T + t
        xyz = xyz.reshape(H, W, 3)

        # depth filter & valid mask
        M = self._get_mapany_mask(idx)[..., 0]  # (H, W)
        D = self._get_mapany_depth_along_ray(idx)[..., 0]  # (H, W)
        valid_M = D > 0
        valid_M[D < self.min_dist] = False
        valid_M[D > self.max_dist] = False
        valid_M[self._get_yolo_car(idx, self.cameras)] = False
        valid_M[self._get_DA_sky(idx, self.cameras)] = False
        valid_M = valid_M & M

        xyz[~valid_M] = np.nan

        return xyz


class MeshMixin:

    def _generate_deleted_mesh(self):

        func = py_utils.utils_open3d.create_mesh_from_point_cloud_poisson
        meshes = func(self.deleted_vox_center())
        return meshes

    def _generate_unchanged_nonground_meshes(self):

        # remove ground points
        xyz = self.unchanged_vox_center()
        nonground_masks = np.ones(len(xyz), dtype=bool)
        _, ground_inds = scene_utils.infer_ground_points_by_av2_log_id(
            self.scene_id,
            xyz,
            threshold=1.0,
            return_indices=True,
        )
        nonground_masks[ground_inds] = False
        xyz = xyz[nonground_masks]

        # cluster non-ground objects
        labels = py_utils.utils_open3d.labels_from_cluster_dbscan(
            xyz,
            eps=0.4,
            min_points=10,
        )

        # build mesh for each non-ground object
        meshes = {}
        uni_labels = np.unique(labels)
        prog = py_utils.utils.ProgressTimer()
        prog.tic(len(uni_labels))
        for L in uni_labels:

            # ignore noisy points
            if L == -1:
                prog.toc()
                continue

            M = labels == L

            # ignore small cluster
            if np.sum(M) < 30:
                prog.toc()
                continue

            func = py_utils.utils_open3d.create_mesh_from_point_cloud_poisson
            mesh = func(xyz[M])
            meshes[L] = mesh
            prog.toc()

        return meshes

    def _generate_unchanged_ground_mesh(self):

        # extract ground points
        xyz = self.unchanged_vox_center()
        ground_masks = np.zeros(len(xyz), dtype=bool)
        _, ground_inds = scene_utils.infer_ground_points_by_av2_log_id(
            self.scene_id,
            xyz,
            threshold=1.0,
            return_indices=True,
        )
        ground_masks[ground_inds] = True
        xyz = xyz[ground_masks]

        # create mesh by poission surface reconstruction
        func = py_utils.utils_open3d.create_mesh_from_point_cloud_poisson
        _, details = func(xyz, return_details=True)

        # remove vertices by z difference
        _tree = pptk.kdtree._build(xyz)
        _indices = pptk.kdtree._query(_tree, details["vertices"], k=1)
        _indices = np.hstack(_indices)
        _dists = np.abs(details["vertices"][:, 2] - xyz[_indices][:, 2])

        func = py_utils.utils_open3d._remove_mesh_vertices_by_masks
        mesh = func(details, _dists > 1.0)

        return mesh

    def _generate_added_mesh(self):
        raise NotImplementedError


class SceneMeta:

    @property
    def trajectory(self):

        xyz = self.cameras.get_a_camera(0).xyz
        d = xyz[1:] - xyz[:-1]
        d = np.sqrt(np.sum(d**2, axis=1))
        return np.sum(d)

    ###########
    # INDICES #
    ###########

    @property
    def valid_added_vggt_object_indices(self):

        if hasattr(self, "_valid_added_vggt_object_indices"):
            return self._valid_added_vggt_object_indices

        indices = []
        for i in range(len(self)):

            xyz = self.get_VGGT_xyz(i)
            valid = ~np.any(np.isnan(xyz), axis=-1)
            cd = self.get_missed_change_map(i)
            if np.any(cd & valid):
                indices.append(i)

        self._valid_added_vggt_object_indices = indices
        return self._valid_added_vggt_object_indices

    ################
    # OBJECT RATIO #
    ################

    @property
    def added_vggt_object_ratios(self):

        if hasattr(self, "_added_vggt_object_ratios"):
            return self._added_vggt_object_ratios

        ratios = {
            "full_img": [],
            "valid_img": [],
        }
        for i in self.valid_added_vggt_object_indices:
            H, W = self.get_figsize(i)
            xyz = self.get_VGGT_xyz(i)
            valid = ~np.any(np.isnan(xyz), axis=-1)
            cd = self.get_missed_change_map(i)

            cd_valid = cd & valid
            ratios["full_img"].append(1.0 * np.sum(cd_valid) / H / W)
            ratios["valid_img"].append(1.0 * np.sum(cd_valid) / np.sum(valid))

        self._added_vggt_object_ratios = ratios
        return self._added_vggt_object_ratios

    @property
    def max_added_ratios_per_frame(self):
        return np.max(self.added_vggt_object_ratios["full_img"])

    @property
    def max_added_ratios_per_valid_frame(self):
        return np.max(self.added_vggt_object_ratios["valid_img"])

    ###################
    # OBJECT DISTANCE #
    ###################

    @property
    def added_vggt_object_distances(self):

        if hasattr(self, "_added_vggt_object_distances"):
            return self._added_vggt_object_distances

        results = {
            "max": [],
            "min": [],
            "avg": [],
            "var": [],
        }

        for i in self.valid_added_vggt_object_indices:

            cd = self.get_change_map(i)
            xyz = self.get_VGGT_xyz(i)
            E = self.get_extrinsic(i)
            valid = ~np.any(np.isnan(xyz), axis=-1)

            xyz = xyz[cd & valid]

            pos = E[:3, 3]
            d = xyz - pos
            d = np.sqrt(np.sum(d * d, axis=-1))
            results["max"].append(np.max(d))
            results["min"].append(np.min(d))
            results["avg"].append(np.mean(d))
            results["var"].append(np.var(d))

        self._added_vggt_object_distances = results
        return self._added_vggt_object_distances

    @property
    def max_added_object_dist(self):
        return np.max(self.added_vggt_object_distances["max"])

    @property
    def min_added_object_dist(self):
        return np.min(self.added_vggt_object_distances["min"])

    @property
    def avg_added_object_dist(self):
        return np.mean(self.added_vggt_object_distances["avg"])

    @property
    def max_var_added_object_dist(self):
        return np.max(self.added_vggt_object_distances["var"])

    @property
    def min_var_added_object_dist(self):
        return np.min(self.added_vggt_object_distances["var"])

    ##########
    # RECALL #
    ##########

    @property
    def added_gt_object_recalls(self):

        results = {}

        vox = [np.empty((0, 3), np.float64)]
        for i in self.valid_added_vggt_object_indices:
            vox.append(self.get_deleted_vox_nearest_center(i))
        vox = np.concatenate(vox) // self.voxel_size

        vox = vox.astype(np.int32)
        vox = np.unique(vox, axis=0)

        gt_vox = self.deleted_vox_center // self.voxel_size

        func = evaluation.voxel_classification_metrics
        results["recall-0.5"] = func(vox, gt_vox, threshold=0.5)["recall"]
        results["recall-1.8"] = func(vox, gt_vox, threshold=1.8)["recall"]
        results["recall-3.5"] = func(vox, gt_vox, threshold=3.5)["recall"]

        return results

    @property
    def added_vggt_object_recalls(self):

        results = {}

        vox = [np.empty((0, 3), np.int64)]
        for i in self.valid_added_vggt_object_indices:
            xyz = self.get_VGGT_xyz(i)
            cd_map = self.get_change_map(i)

            valid = ~np.any(np.isnan(xyz), axis=-1)
            xyz = xyz[cd_map & valid]

            vg = voxel_grid.VoxelGrid(xyz, voxel_size=self.voxel_size)
            vox.append(vg.voxel_indices)

        vox = np.concatenate(vox)
        vox = vox.astype(np.int64)
        vox = np.unique(vox, axis=0)

        gt_vox = self.deleted_vox_center // self.voxel_size

        func = evaluation.voxel_classification_metrics
        results["recall-0.5"] = func(vox, gt_vox, threshold=0.5)["recall"]
        results["recall-1.8"] = func(vox, gt_vox, threshold=1.8)["recall"]
        results["recall-3.5"] = func(vox, gt_vox, threshold=3.5)["recall"]

        return results

    ############
    # ALTITUDE #
    ############

    @property
    def added_gt_object_altitude(self):

        altitudes = []

        for i in self.valid_added_vggt_object_indices:

            add_xyz = self.get_deleted_vox_nearest_center(i)
            if len(add_xyz) == 0:
                continue

            unc_xyz = self.get_unchanged_vox_nearest_center(i)
            gnd_z = argo2.get_ground_height_by_points(self.scene_id, unc_xyz)
            valid = ~np.isnan(gnd_z)

            if np.any(valid):
                gnd_z = np.mean(gnd_z[valid])
                alt = add_xyz[:, 2] - gnd_z
                max_alt = np.max(alt)
                altitudes.append(max_alt)

        if len(altitudes) > 0:
            return np.max(altitudes)
        return None

    ###########
    # VOLUMNS #
    ###########

    @property
    def added_gt_object_voxel_nums(self):

        results = {}

        vox = [np.empty((0, 3), np.float64)]
        for i in self.valid_added_vggt_object_indices:
            vox.append(self.get_deleted_vox_nearest_center(i))
        vox = np.concatenate(vox) // self.voxel_size

        vox = vox.astype(np.int32)
        vox = np.unique(vox, axis=0)

        gt_vox = self.deleted_vox_center // self.voxel_size

        func = evaluation.map_updating._voxel_confusion_matrix
        results["vox-0.5"] = func(vox, gt_vox, threshold=0.5)["tp"]
        results["vox-1.8"] = func(vox, gt_vox, threshold=1.8)["tp"]
        results["vox-3.5"] = func(vox, gt_vox, threshold=3.5)["tp"]

        return results

    @property
    def added_vggt_object_voxel_nums(self):

        results = {}

        vox = [np.empty((0, 3), np.int64)]
        for i in self.valid_added_vggt_object_indices:
            xyz = self.get_VGGT_xyz(i)
            cd_map = self.get_change_map(i)

            valid = ~np.any(np.isnan(xyz), axis=-1)
            xyz = xyz[cd_map & valid]

            vg = voxel_grid.VoxelGrid(xyz, voxel_size=self.voxel_size)
            vox.append(vg.voxel_indices)

        vox = np.concatenate(vox)
        vox = vox.astype(np.int64)
        vox = np.unique(vox, axis=0)

        gt_vox = self.deleted_vox_center // self.voxel_size

        func = evaluation.map_updating._voxel_confusion_matrix
        results["vox-0.5"] = func(vox, gt_vox, threshold=0.5)["tp"]
        results["vox-1.8"] = func(vox, gt_vox, threshold=1.8)["tp"]
        results["vox-3.5"] = func(vox, gt_vox, threshold=3.5)["tp"]

        return results
