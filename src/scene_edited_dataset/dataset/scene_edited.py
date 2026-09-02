import numpy as np

import py_utils.utils
import py_utils.utils_img as utils_img

# Scene Point Edited Point Toolkit
import scene_point_etk.scene_db as scene_db
import scene_point_etk.argoverse2 as argo2
import scene_point_etk.scene_db.diff_scene as diff_scene
import scene_point_etk.utils as scene_utils


def _hardcoded_camera(scene_id):

    _CAMERAS = ["ring_front_left"]

    cam_seq = argo2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        img_seq = cam_seq.get_a_camera(cam)
        img_seq = img_seq.resize(392, 518)
        cam_seq.set_a_camera(img_seq)

        I = py_utils.utils.sample_from_trajectory(
            img_seq.xyz,
            img_seq.quaternion,
            delta_pos=1.5,
            delta_angle=np.deg2rad(2),
        )
        img_seq = img_seq[I]
        cam_seq.set_a_camera(img_seq)

    return cam_seq


class SingleScene:

    def __init__(self, scene_id, version=None, cameras=None):

        self.scene_id = scene_id
        self.version = version
        self.origin_scene = scene_db.OriginalScene(scene_id)

        edited_scene = None
        if version is not None:
            edited_scene = scene_db.EditedScene(scene_id, version)
        self.edited_scene = edited_scene

        if cameras is None:
            cameras = _hardcoded_camera(scene_id)
        self.cameras = cameras
        self._idx_to_img_idx = self._indexing(cameras)

    def __len__(self):

        img_seqs = self.cameras.list_image_sequences()
        return sum([len(i) for i in img_seqs])

    @staticmethod
    def _indexing(cameras):

        idx_to_img_idx = {}
        count = 0
        for cam_idx, img_seq in enumerate(cameras.list_image_sequences()):
            for img_idx in range(len(img_seq)):
                idx_to_img_idx[count] = (cam_idx, img_idx)
                count += 1
        return idx_to_img_idx

    @property
    def voxel_size(self):
        if self.edited_scene is None:
            return 0.2
        return self.edited_scene.scene_details.get("voxel_size", 0.2)

    #######################
    # LIDAR VOXELIZED XYZ #
    #######################

    @property
    def origin_xyz(self):
        return self.origin_scene.pcd_xyz

    @property
    def edited_xyz(self):
        if self.edited_scene is None:
            return self.origin_xyz
        return self.edited_scene.pcd_xyz

    @property
    def added_xyz(self):

        if self.edited_scene is None:
            return np.empty((0, 3), np.float64)

        pcds = np.concatenate(self.edited_scene.added_pcds)
        xyz = np.vstack([pcds["x"], pcds["y"], pcds["z"]]).T
        return xyz

    @property
    def deleted_xyz(self):

        if self.edited_scene is None:
            return np.empty((0, 3), np.float64)

        deleted_pcds = self.edited_scene.deleted_pcds
        if len(deleted_pcds) == 0:
            return np.empty((0, 3), np.float64)

        pcds = np.concatenate(self.edited_scene.deleted_pcds)
        xyz = np.vstack([pcds["x"], pcds["y"], pcds["z"]]).T
        return xyz

    @property
    def unchanged_xyz(self):

        if self.edited_scene is None:
            return self.origin_scene.pcd_xyz

        _, mask = diff_scene.get_deleted_pcd(
            self.origin_scene.scene_pcd,
            self.edited_scene.scene_details.get("delete", {}),
            return_mask=True,
        )
        unchanged_xyz = self.origin_scene.pcd_xyz[~mask]
        return unchanged_xyz

    ######################
    # LIDAR VOXEL CENTER #
    ######################

    @property
    def origin_vox_center(self):
        return self.origin_scene.pcd_center

    @property
    def edited_vox_center(self):
        if self.version is None:
            return self.origin_vox_center
        return self.edited_scene.pcd_center

    @property
    def added_vox_center(self):

        if self.edited_scene is None:
            return np.empty((0, 3), np.float64)

        added_pcds = self.edited_scene.added_pcds
        if len(added_pcds) == 0:
            return np.empty((0, 3), np.float64)

        pcds = np.concatenate(added_pcds)
        vox_center = pcds["center"]
        return vox_center

    @property
    def deleted_vox_center(self):

        if self.edited_scene is None:
            return np.empty((0, 3), np.float64)

        deleted_pcds = self.edited_scene.deleted_pcds
        if len(deleted_pcds) == 0:
            return np.empty((0, 3), np.float64)

        pcds = np.concatenate(deleted_pcds)
        vox_center = pcds["center"]
        return vox_center

    @property
    def unchanged_vox_center(self):

        if self.edited_scene is None:
            return self.origin_scene.pcd_center

        _, mask = diff_scene.get_deleted_pcd(
            self.origin_scene.scene_pcd,
            self.edited_scene.scene_details.get("delete", {}),
            return_mask=True,
        )
        unchanged_vox_center = self.origin_scene.pcd_center[~mask]
        return unchanged_vox_center

    ######################
    # LIDAR MISALLANEOUS #
    ######################

    @property
    def origin_lidar_sweeps(self):
        if hasattr(self, "_origin_lidar_sweeps"):
            return self._origin_lidar_sweeps

        from_sweeps = argo2.SweepSequence.from_sweeps

        _origin_lidar_sweeps = self.origin_scene.cleaned_lidar_sweeps
        _origin_lidar_sweeps = from_sweeps(_origin_lidar_sweeps)
        self._origin_lidar_sweeps = _origin_lidar_sweeps
        return self._origin_lidar_sweeps

    @property
    def origin_lidar_sweeps_xyz(self):
        if hasattr(self, "_origin_lidar_sweeps_xyz"):
            return self._origin_lidar_sweeps_xyz
        self._origin_lidar_sweeps_xyz = self.origin_lidar_sweeps.xyz
        return self._origin_lidar_sweeps_xyz

    @property
    def deleted_lidar_sweeps(self):
        if hasattr(self, "_deleted_lidar_sweeps"):
            return self._deleted_lidar_sweeps

        if self.version is None:
            orig_sweeps = self.origin_lidar_sweeps
            self._deleted_lidar_sweeps = orig_sweeps - orig_sweeps
            return self._deleted_lidar_sweeps

        from_sweeps = argo2.SweepSequence.from_sweeps

        _deleted_lidar_sweeps = self.edited_scene.deleted_lidar_sweeps
        _deleted_lidar_sweeps = from_sweeps(_deleted_lidar_sweeps)
        self._deleted_lidar_sweeps = _deleted_lidar_sweeps
        return self._deleted_lidar_sweeps

    @property
    def deleted_lidar_sweeps_xyz(self):
        if hasattr(self, "_deleted_lidar_sweeps_xyz"):
            return self._deleted_lidar_sweeps_xyz

        self._deleted_lidar_sweeps_xyz = self.deleted_lidar_sweeps.xyz
        return self._deleted_lidar_sweeps_xyz

    @property
    def edited_lidar_sweeps(self):
        if hasattr(self, "_edited_lidar_sweeps"):
            return self._edited_lidar_sweeps

        if self.version is None:
            return self.origin_lidar_sweeps

        sweeps = self.origin_lidar_sweeps - self.deleted_lidar_sweeps
        self._edited_lidar_sweeps = sweeps
        return self._edited_lidar_sweeps

    @property
    def edited_lidar_sweeps_xyz(self):
        if hasattr(self, "_edited_lidar_sweeps_xyz"):
            return self._edited_lidar_sweeps_xyz

        self._edited_lidar_sweeps_xyz = self.edited_lidar_sweeps.xyz
        return self._edited_lidar_sweeps_xyz

    ##########
    # CAMERA #
    ##########

    def get_camera_name(self, idx):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        return self.cameras.list_cameras()[cam_idx]

    def get_RGB_img(self, idx):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        img = self.cameras.get_a_camera(cam_idx).get_an_image(img_idx)
        img = img / 255.0
        return img

    def get_intrinsic(self, idx):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        K = self.cameras.get_a_camera(cam_idx).intrinsic
        return K

    def get_extrinsic(self, idx):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        E = self.cameras.get_a_camera(cam_idx).extrinsic[img_idx]
        return E

    def get_figsize(self, idx):

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        H, W = self.cameras.get_a_camera(cam_idx).figsize
        return H, W

    def _get_missing_change_map(self, idx):

        if self.version is None:
            H, W = self.get_figsize(idx)
            return np.zeros((H, W), dtype=bool)

        cam_idx, img_idx = self._idx_to_img_idx[idx]
        img_seq = self.cameras.get_a_camera(cam_idx)

        raw_sweeps = self.origin_scene.raw_lidar_sweeps
        raw_sweeps = argo2.SweepSequence.from_sweeps(raw_sweeps)
        raw_sweeps = raw_sweeps.align_timestamps(img_seq.timestamps[img_idx])
        assert len(raw_sweeps) == 1

        origin_pcd_xyz = self.origin_xyz
        scene_index_map = img_seq.get_a_point_index_map(
            img_idx, origin_pcd_xyz
        )
        scene_depth_map = img_seq.get_a_depth_map(img_idx, origin_pcd_xyz)
        lidar_depth_map = img_seq.get_a_depth_map(
            img_idx,
            raw_sweeps.xyz,
            invalid_value=np.nan,
        )

        cd_mask = np.zeros_like(scene_index_map, dtype=bool)
        for indices in self.edited_scene.deleted_indices:
            mask_pre = np.isin(scene_index_map, indices)
            if not np.any(mask_pre):
                continue
            mask_filtered = scene_utils.filter_visible(
                scene_depth_map,
                lidar_depth_map,
                FOV_mask=mask_pre,
                neighborhood_size=7,
                depth_threshold=0.1,
                num_valid_points=3,
            )
            mask = utils_img.fill_sparse_boolean_by_convex_hull(mask_filtered)
            cd_mask |= mask > 0

        return cd_mask

    def _get_outdated_change_map(self, idx):

        H, W = self.get_figsize(idx)
        K = self.get_intrinsic(idx)
        E = self.get_extrinsic(idx)

        if self.version is None:
            return np.zeros((H, W), dtype=bool)

        cd_mask = np.zeros((H, W), dtype=bool)
        for added_pcd in self.edited_scene.added_pcds:
            if len(added_pcd) == 0:
                continue

            xyz = np.vstack([added_pcd["x"], added_pcd["y"], added_pcd["z"]]).T
            I_M = utils_img.points_to_index_map(xyz, K, E, H, W)
            I_M = I_M >= 0
            mask = utils_img.fill_sparse_boolean_by_convex_hull(I_M)
            cd_mask |= mask > 0

        return cd_mask
