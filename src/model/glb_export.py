from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from jaxtyping import Float
from scipy.spatial.transform import Rotation
from torch import Tensor

SH_C0 = 0.28209479177387814


def _sh_dc_to_rgb(harmonics: Float[Tensor, "gaussian 3 d_sh"]) -> np.ndarray:
    """Convert SH DC coefficients to uint8 RGB colors."""
    rgb = (SH_C0 * harmonics[..., 0] + 0.5).clamp(0.0, 1.0)
    return (rgb.detach().cpu().numpy() * 255.0).astype(np.uint8)


def export_glb(
    means: Float[Tensor, "gaussian 3"],
    harmonics: Float[Tensor, "gaussian 3 d_sh"],
    opacities: Float[Tensor, "gaussian"],
    cams2world: Float[Tensor, "camera 4 4"],
    path: Path,
    images: Optional[Float[Tensor, "image 3 height width"]] = None,
    focals: Optional[Sequence[float]] = None,
    opacity_threshold: float = 0.005,
    cam_size: Optional[float] = None,
    max_points: int = 500_000,
) -> Path:
    """Export Gaussian means (as a colored point cloud) and camera frustums to a .glb.

    Args:
        means: Gaussian centers in world coordinates.
        harmonics: Per-Gaussian SH coefficients; only DC is used for coloring.
        opacities: Per-Gaussian opacities used for pruning.
        cams2world: Camera-to-world extrinsics (OpenCV convention, same as this repo).
        path: Output .glb path.
        images: Optional RGB images in [0, 1] for textured camera planes (context views).
        focals: Optional focal lengths in pixels (one per camera). Falls back to ~1.1 * min(H, W).
        opacity_threshold: Drop Gaussians below this opacity.
        cam_size: Camera frustum scale. If None, scales with point-cloud extent.
        max_points: Randomly subsample Gaussians above this count for lighter files.
    """
    try:
        import trimesh
    except ImportError as e:
        raise ImportError("export_glb requires trimesh: pip install trimesh") from e

    from ..visualization.dust3r_viz import CAM_COLORS, OPENGL, add_scene_cam

    mask = opacities >= opacity_threshold
    means = means[mask]
    harmonics = harmonics[mask]
    opacities = opacities[mask]

    if means.shape[0] > max_points:
        idx = torch.randperm(means.shape[0], device=means.device)[:max_points]
        means = means[idx]
        harmonics = harmonics[idx]

    pts = means.detach().cpu().numpy()
    cols = _sh_dc_to_rgb(harmonics)
    valid = np.isfinite(pts).all(axis=1)
    pts, cols = pts[valid], cols[valid]

    cams2world_np = cams2world.detach().cpu().numpy()
    imgs_np = None
    if images is not None:
        imgs_np = (images.detach().clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
        imgs_np = imgs_np.transpose(0, 2, 3, 1)  # VHWC

    if cam_size is None:
        if pts.shape[0] > 0:
            extent = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
            cam_size = max(float(extent) * 0.05, 1e-3)
        else:
            cam_size = 0.05

    scene = trimesh.Scene()
    if pts.shape[0] > 0:
        scene.add_geometry(trimesh.PointCloud(pts, colors=cols))

    for i, pose_c2w in enumerate(cams2world_np):
        edge_color = CAM_COLORS[i % len(CAM_COLORS)]
        image = imgs_np[i] if imgs_np is not None and i < len(imgs_np) else None
        focal = None
        if focals is not None and i < len(focals):
            focal = float(focals[i])
        elif image is not None:
            focal = min(image.shape[0], image.shape[1]) * 1.1
        add_scene_cam(
            scene,
            pose_c2w,
            edge_color,
            image,
            focal=focal,
            imsize=None if image is None else image.shape[1::-1],
            screen_width=cam_size,
        )

    # Align scene so the first camera looks along +Z in a viewer-friendly way.
    rot = np.eye(4)
    rot[:3, :3] = Rotation.from_euler("y", np.deg2rad(180)).as_matrix()
    scene.apply_transform(np.linalg.inv(cams2world_np[0] @ OPENGL @ rot))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(file_obj=str(path))
    return path
