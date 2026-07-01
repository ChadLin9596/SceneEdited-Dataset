import numpy as np
import scipy.stats.qmc
import py_utils.utils as utils
import scene_point_etk.utils as scene_utils
import scene_point_etk.patch_db as patch_db


def _get_FOV_from_poses(xyz, poses, max_distance=10.0):

    FOV_M = np.zeros(len(xyz), dtype=bool)

    # one pose
    if len(poses.shape) == 1:
        poses = poses.reshape(-1, 3)

    for p in poses:
        D = np.linalg.norm(xyz - p, axis=1)
        M = D <= max_distance
        FOV_M = FOV_M | M

    return FOV_M


def _get_anchors_from_ground_points(ground_points, area_per_point=3.0):

    v_min = np.min(ground_points, axis=0)[:2]
    v_max = np.max(ground_points, axis=0)[:2]
    area = np.prod(v_max - v_min)
    n_anchors = max(1, int(area / area_per_point))

    # Poisson disk sampling
    radius = np.sqrt(1.0 / (n_anchors + 1) / np.pi)
    engine = scipy.stats.qmc.PoissonDisk(2, radius=radius * 2)
    samples = engine.random(n_anchors)
    samples = samples * (v_max - v_min) + v_min

    # Find closest ground points to sampled anchors (avoid duplicates)
    anchor_indices_set = set()
    anchor_points = []
    for sample in samples:
        d = np.linalg.norm(ground_points[:, :2] - sample, axis=1)
        closest_idx = np.argmin(d)
        if closest_idx in anchor_indices_set:
            continue
        anchor_indices_set.add(closest_idx)
        anchor_points.append(ground_points[closest_idx])
    anchor_points = np.array(anchor_points)
    return anchor_points


def random_retrieve_objects(
    voxels,
    voxel_size,
    camera_pos,
    # infer_ground_points_by_av2_log_id
    scene_id,
    ground_threshold=0.5,
    # FOV
    max_distance=15.0,
    area_per_point=3.0,
    num_patches_max=5,
    return_details=False,
):

    empty_result = np.empty((0, 3), dtype=voxels.dtype)

    _, ground_I = scene_utils.infer_ground_points_by_av2_log_id(
        scene_id,
        voxels * voxel_size + voxel_size / 2.0,
        threshold=ground_threshold,
        return_indices=True,
    )

    ground_voxels = voxels[ground_I]
    ground_points_world = ground_voxels * voxel_size + voxel_size / 2.0
    FOV = _get_FOV_from_poses(
        ground_points_world,
        camera_pos,
        max_distance=max_distance,
    )

    if not np.any(FOV):
        if return_details:
            return empty_result, {}
        return empty_result

    ground_points_world = ground_points_world[FOV]
    anchor_points = _get_anchors_from_ground_points(
        ground_points_world,
        area_per_point=area_per_point,
    )

    if len(anchor_points) == 0:
        if return_details:
            return empty_result, {}
        return empty_result

    num_patches = min(num_patches_max, len(anchor_points))
    anchor_indices = np.random.choice(
        len(anchor_points),
        size=num_patches,
        replace=False,
    )

    details = {}
    insertion_points = []

    patch_keys = patch_db.list_valid_patch_keys()
    for idx in anchor_indices:

        anchor_xyz = anchor_points[idx]
        yaw = np.random.uniform(-np.pi, np.pi)

        i = np.random.randint(0, len(patch_keys))
        patch_key = patch_keys[i]
        patch = patch_db.get_patch_from_key(patch_key).copy()

        # Extract xyz from patch
        patch_xyz = np.vstack([patch["x"], patch["y"], patch["z"]]).T

        # Align lowest point to anchor and apply rotation
        lowest_idx = np.argmin(patch_xyz[:, 2])
        patch_center = patch_xyz[lowest_idx]
        pos_diff = anchor_xyz - patch_center

        # Create rotation matrix from yaw angle (roll=0, pitch=0, yaw=yaw)
        yaw_R = utils.euler_to_R(np.r_[0, 0, yaw])
        patch_xyz_world = patch_xyz @ yaw_R.T + pos_diff
        insertion_points.append(patch_xyz_world)
        details[idx] = (anchor_xyz, yaw, patch_key)

    insertion_points = np.concatenate(insertion_points)
    insertion_voxels = insertion_points // voxel_size
    insertion_voxels = insertion_voxels.astype(np.int32)
    insertion_voxels = np.unique(insertion_voxels, axis=0)

    if return_details:
        return insertion_voxels, details
    return insertion_voxels
