from .random_deletion import random_grow_non_ground_clusters
from .random_insertion import random_retrieve_objects


def _apply_shift(vox, vox_feat, shift=[0, 0, 0]):
    vox = vox.copy()
    vox[:, :3] += shift
    return vox, vox_feat


def _apply_rotation(vox, k, center=None):
    """Rotate integer voxel indices k*90° CCW around z-axis.

    center: (cx, cy) ints to rotate around. If None, uses vox's own xy centroid.
    Pass a shared center when rotating multiple modalities together.
    """
    k = k % 4
    if k == 0:
        return vox

    vox = vox.copy()
    if center is None:
        cx = (int(vox[:, 0].min()) + int(vox[:, 0].max())) // 2
        cy = (int(vox[:, 1].min()) + int(vox[:, 1].max())) // 2
    else:
        cx, cy = int(center[0]), int(center[1])
    x = vox[:, 0] - cx
    y = vox[:, 1] - cy
    for _ in range(k):
        x, y = -y, x
    vox[:, 0] = x + cx
    vox[:, 1] = y + cy
    return vox
