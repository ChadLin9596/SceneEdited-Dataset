import torch
import numpy as np
import py_utils.utils
import scene_point_etk.argoverse2 as argoverse2

# from . import depth_any_v3         # depth any thing v3
# import scene_edited_vggt           # vggt
# import scene_edited_dust3r         # dust3r
# import scene_edited_mast3r         # mast3r
# import ultralytics                 # yolo


def _prepare_chunk_indices(iterable_objs, chunk_size=5, min_chunk_size=2):

    # chunkify
    indices = np.arange(0, len(iterable_objs), chunk_size)
    indices = np.r_[indices, len(iterable_objs)]

    chunksize = np.diff(indices)
    valid = chunksize >= min_chunk_size
    valid = np.r_[valid, True]  # the last index is preserved
    valid[0] = True  # the first index is preserved

    # drop indices to combine too small chunks
    indices = indices[valid]

    return indices


#############################
# HARDCODED CAMERA SEQUENCE #
#############################

_CAMERAS = ["ring_front_left"]


def _hardcoded_camera_DA3(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how depth anything resize/crop original image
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


def _hardcoded_camera_vggt(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how VGGT resize/crop original image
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


def _hardcoded_camera_dust3r(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how DUST3R resize/crop original image
        img_seq = cam_seq.get_a_camera(cam)
        img_seq = img_seq.resize(388, 512)
        img_seq = img_seq.center_crop(384, 512)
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


def _hardcoded_camera_mast3r(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how MAST3R resize/crop original image
        img_seq = cam_seq.get_a_camera(cam)
        img_seq = img_seq.resize(388, 512)
        img_seq = img_seq.center_crop(384, 512)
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


def _hardcoded_camera_yolo26(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how VGGT resize/crop original image
        img_seq = cam_seq.get_a_camera(cam)
        img_seq = img_seq.resize(484, 640)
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


##########
# GETTER #
##########


def _get_depth_from_DA3(scene_id):

    from . import depth_any_v3

    results = {}

    camera_seq = _hardcoded_camera_DA3(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        rgb_images = [img_seq.get_an_image(i) for i in range(len(img_seq))]
        depths = depth_any_v3.inference_depth(rgb_images)
        results[img_seq.camera] = depths

    depth_any_v3.clear_model()
    return results


def _get_sky_from_DA3(scene_id):

    from . import depth_any_v3

    results = {}

    camera_seq = _hardcoded_camera_DA3(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        rgb_images = [img_seq.get_an_image(i) for i in range(len(img_seq))]
        skies = depth_any_v3.inference_sky(rgb_images)
        results[img_seq.camera] = skies

    depth_any_v3.clear_model()
    return results


def _get_info_from_vggt(scene_id):

    import scene_edited_vggt

    results = {}

    camera_seq = _hardcoded_camera_vggt(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        indices = _prepare_chunk_indices(img_seq)

        rs = {
            "dense_pts3d": [],
            "dense_confs": [],
            "dense_depthmaps": [],
            "dense_depth_confs": [],
            "intrinsics": [],
            "extrinsics": [],
        }
        H, W = img_seq.figsize
        for start, end in zip(indices[:-1], indices[1:]):
            rgb_images = [img_seq.get_an_image(i) for i in range(start, end)]
            rgb_images = [img[..., :3] / 255.0 for img in rgb_images]
            rgb_images = np.stack(rgb_images, axis=0)
            rgb_images = torch.from_numpy(rgb_images).permute(0, 3, 1, 2)
            rgb_images = rgb_images.cuda().float()

            N = len(rgb_images)
            info = scene_edited_vggt.get_reconstruction_from_images(rgb_images)

            # fmt: off
            rs["dense_pts3d"].append(info["dense_pts3d"].reshape(N, H, W, 3))
            rs["dense_confs"].append(info["dense_confs"].reshape(N, H, W))
            rs["dense_depthmaps"].append(info["dense_depthmaps"].reshape(N, H, W))
            rs["dense_depth_confs"].append(info["dense_depth_confs"].reshape(N, H, W))
            rs["intrinsics"].append(info["intrinsics"].reshape(N, 3, 3))
            rs["extrinsics"].append(info["extrinsics"].reshape(N, 4, 4))
            # fmt: on

        rs = {k: np.concatenate(v, axis=0) for k, v in rs.items()}
        results[img_seq.camera] = rs

    scene_edited_vggt._clear_model()
    return results


def _get_info_from_mast3r(scene_id):

    import scene_edited_mast3r

    results = {}

    camera_seq = _hardcoded_camera_mast3r(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        indices = _prepare_chunk_indices(img_seq)

        rs = {
            "dense_pts3d": [],
            "dense_confs": [],
        }
        _files = img_seq._files
        H, W = img_seq.figsize
        for start, end in zip(indices[:-1], indices[1:]):

            image_files = [_files[i] for i in range(start, end)]
            info = scene_edited_mast3r.get_reconstruction_from_image_files(
                image_files
            )
            N = len(image_files)
            rs["dense_pts3d"].append(info["dense_pts3d"].reshape(N, H, W, 3))
            rs["dense_confs"].append(info["dense_confs"].reshape(N, H, W))

        rs = {k: np.concatenate(v, axis=0) for k, v in rs.items()}
        results[img_seq.camera] = rs

    scene_edited_mast3r._clear_model()
    return results


def _get_info_from_dust3r(scene_id):

    import scene_edited_dust3r

    results = {}

    camera_seq = _hardcoded_camera_dust3r(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        indices = _prepare_chunk_indices(img_seq)

        rs = {
            "dense_pts3d": [],
            "dense_confs": [],
        }
        _files = img_seq._files
        H, W = img_seq.figsize
        for start, end in zip(indices[:-1], indices[1:]):

            image_files = [_files[i] for i in range(start, end)]
            info = scene_edited_dust3r.get_reconstruction_from_image_files(
                image_files
            )
            N = len(image_files)
            rs["dense_pts3d"].append(info["dense_pts3d"].reshape(N, H, W, 3))
            rs["dense_confs"].append(info["dense_confs"].reshape(N, H, W))

        rs = {k: np.concatenate(v, axis=0) for k, v in rs.items()}
        results[img_seq.camera] = rs

    scene_edited_dust3r._clear_model()
    return results


def _get_info_from_yolo26(scene_id):

    import ultralytics

    target_classes = [
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "train",
        "truck",
    ]

    yolo_model = ultralytics.YOLO("yolo26n-seg.pt")

    results = {}

    camera_seq = _hardcoded_camera_yolo26(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        N = len(img_seq)
        H, W = img_seq.figsize

        rgb_images = [img_seq.get_an_image(i) for i in range(N)]
        outputs = yolo_model.predict(rgb_images)

        img_mask_seq = []
        for n, output in enumerate(outputs):

            img_mask = np.zeros((H, W), dtype=bool)
            # iterate detected objects
            for i, cls_id in enumerate(output.boxes.cls.tolist()):
                class_name = output.names[int(cls_id)]
                if class_name not in target_classes:
                    continue

                mask = output.masks.data[i]

                # precompute results, assume H is 484, and mask.shape[0] = 512
                mask = mask[14:-14].cpu().numpy()
                assert mask.shape == img_mask.shape

                img_mask = img_mask | (mask > 0)

            img_mask_seq.append(img_mask)
        img_mask_seq = np.stack(img_mask_seq)  # (N, H, W)

        results[img_seq.camera] = img_mask_seq
    return results


def _get_semantic_info_from_yolo26(scene_id):

    import ultralytics

    chunk_size = 10

    yolo_model = ultralytics.YOLO("yolo26x-sem.pt")

    results = {}

    camera_seq = _hardcoded_camera_yolo26(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        N = len(img_seq)
        I = np.r_[np.arange(0, N, chunk_size), N]
        I = np.unique(I)

        semantic_seq = []
        for s, e in zip(I[:-1], I[1:]):

            inds = np.arange(s, e)
            imgs = [img_seq.get_an_image(i) for i in inds]
            outs = yolo_model.predict(imgs, verbose=False)
            semantic_seq.extend([o.semantic_mask.numpy().data for o in outs])
            del outs
        semantic_seq = np.stack(semantic_seq)
        results[img_seq.camera] = semantic_seq

    return results


def _get_info_from_mapanything(scene_id):

    import mapanything.models

    _key = "facebook/map-anything"
    map_any_model = mapanything.models.MapAnything.from_pretrained(_key)
    map_any_model = map_any_model.to("cuda")

    # copied from UniCeption.models.encoders.image_normalizations.py
    _dinov2_mean = np.r_[0.4850, 0.4560, 0.4060]
    _dinov2_std = np.r_[0.2290, 0.2240, 0.2250]

    results = {}

    camera_seq = _hardcoded_camera_vggt(scene_id)

    for img_seq in camera_seq.list_image_sequences():

        _views = []
        for i in range(len(img_seq)):

            # equivalent to mapanything.utils.image.preprocess_inputs
            img = img_seq.get_an_image(i) / 255.0
            img = (img - _dinov2_mean) / _dinov2_std
            img = np.transpose(img, [2, 0, 1])  # (3, H, W)
            img = img[None, ...]  # (1, 3, H, W)
            img = torch.from_numpy(img).float()

            K = img_seq.intrinsic
            E = img_seq.extrinsic[i]
            K = torch.from_numpy(K).float().cuda().unsqueeze(0)
            E = torch.from_numpy(E).float().cuda().unsqueeze(0)

            _view = {
                "img": img.to("cuda"),
                "data_norm_type": ["dinov2"],
                "intrinsics": K.to("cuda"),
                "camera_poses": E.to("cuda"),
                "is_metric_scale": torch.tensor([True], device="cuda"),
            }
            _views.append(_view)

        # GEOMETRY OUTPUTS:
        # pts3d:           3D points in world coordinates
        # pts3d_cam:       skip it (duplicated role of pts3d)
        # depth_z:         Z-depth in camera frame
        # depth_along_ray: depth along ray in camera frame

        # CAMERA OUTPUTS
        # ray_directions: Ray directions in camera frame
        # intrinsics:     Recovered pinhole camera intrinsics
        # camera_poses:   cam2world poses in world frame
        # cam_trans:      skip it (duplicated role of camera_poses)
        # cam_quats:      skip it (duplicated role of camera_poses)

        # QUALITY AND MASKING
        # conf:                      Per-pixel confidence scores
        # mask:                      Combined validity mask
        # non_ambiguous_mask:        Non-ambiguous regions
        # non_ambiguous_mask_logits: Mask logits

        # SCALING
        # metric_scaling_factor: Applied metric scaling

        # ORIGINAL INPUT
        # img_no_norm: skip it (no needed)
        _preds = map_any_model.infer(
            _views,
            memory_efficient_inference=True,
            minibatch_size=None,
            use_amp=True,
            amp_dtype="bf16",
            apply_mask=True,
            mask_edges=True,
            apply_confidence_mask=False,
            confidence_percentile=10,
            use_multiview_confidence=False,
            ignore_calibration_inputs=False,
            ignore_depth_inputs=False,
            ignore_pose_inputs=False,
            ignore_depth_scale_inputs=False,
            ignore_pose_scale_inputs=False,
        )

        _rs = {
            "pts3d": [],
            "depth_z": [],
            "depth_along_ray": [],
            "ray_directions": [],
            "intrinsics": [],
            "camera_poses": [],
            "conf": [],
            "mask": [],
            "non_ambiguous_mask": [],
            "non_ambiguous_mask_logits": [],
            "metric_scaling_factor": [],
        }

        # fmt: off
        for pred in _preds:
            _rs["pts3d"].append(pred["pts3d"].cpu().numpy())
            _rs["depth_z"].append(pred["depth_z"].cpu().numpy())
            _rs["depth_along_ray"].append(pred["depth_along_ray"].cpu().numpy())
            _rs["ray_directions"].append(pred["ray_directions"].cpu().numpy())
            _rs["intrinsics"].append(pred["intrinsics"].cpu().numpy())
            _rs["camera_poses"].append(pred["camera_poses"].cpu().numpy())
            _rs["conf"].append(pred["conf"].cpu().numpy())
            _rs["mask"].append(pred["mask"].cpu().numpy())
            _rs["non_ambiguous_mask"].append(pred["non_ambiguous_mask"].cpu().numpy())
            _rs["non_ambiguous_mask_logits"].append(pred["non_ambiguous_mask_logits"].cpu().numpy())
            _rs["metric_scaling_factor"].append(pred["metric_scaling_factor"].cpu().numpy())
        # fmt: on

        _rs = {k: np.concatenate(v, axis=0) for k, v in _rs.items()}
        results[img_seq.camera] = _rs

        del _views, _preds
        torch.cuda.empty_cache()

    del map_any_model
    torch.cuda.empty_cache()
    return results
