import os
import pickle
import numpy as np
import py_utils.utils_img
import py_utils.utils_align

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

    def get_yolo_car(self, idx, target_cam):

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

    def get_DA_xyz(self, idx):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        cam = self.get_camera_name(cam_idx)
        info = self._cached_DA_info()[cam]

        img_seq = self.cameras.list_image_sequences()[cam_idx]
        xyz = py_utils.utils_img.depth_image_to_points(
            info["depths"][img_idx],
            img_seq.intrinsic,
            img_seq.extrinsic[img_idx],
            *img_seq.figsize,
        )
        xyz = xyz.reshape(*img_seq.figsize, 3)
        xyz[info["skies"][img_idx] > 0.5] = np.nan
        return xyz

    def get_DA_sky(self, idx, target_cam):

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
            sky = self.get_DA_sky(idx, vggt_cam)
            img_xyz[sky > 0.5] = np.nan

        # car filter
        if self.masked_out_car:
            vggt_cam = _hardcoded_camera_vggt(self.scene_id)
            car_mask = self.get_yolo_car(idx, vggt_cam)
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
            sky = self.get_DA_sky(idx, vggt_cam)
            img_xyz[sky > 0.5] = np.nan

        # car filter
        if masked_out_car:
            vggt_cam = _hardcoded_camera_mast3r(self.scene_id)
            car_mask = self.get_yolo_car(idx, vggt_cam)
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
            sky = self.get_DA_sky(idx, vggt_cam)
            img_xyz[sky > 0.5] = np.nan

        # car filter
        if masked_out_car:
            vggt_cam = _hardcoded_camera_dust3r(self.scene_id)
            car_mask = self.get_yolo_car(idx, vggt_cam)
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
            cd = self.get_change_map(i)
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
            cd = self.get_change_map(i)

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
