from einops import rearrange, repeat
import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from .projection import project


def _is_in_bounds(
    xy: Float[Tensor, "*batch 2"],
    epsilon: float = 1e-6,
) -> Tensor:
    return (xy >= -epsilon).all(dim=-1) & (xy <= 1 + epsilon).all(dim=-1)


def neighbor_warp_dim(max_context_views: int, include_self: bool = False) -> tuple[int, int]:
    """Return (rgb_dim, valid_dim) used per pixel after padding to max views."""
    if include_self:
        return max_context_views * 3, max_context_views
    return (max_context_views - 1) * 3, max(0, max_context_views - 1)


def warp_neighbor_colors(
    extrinsics_c2w: Float[Tensor, "batch view 4 4"],
    intrinsics: Float[Tensor, "batch view 3 3"],
    pts3d: Float[Tensor, "batch v_src n 3"],
    image_colors: Float[Tensor, "batch view 3 h w"],
    include_self: bool = False,
) -> tuple[Tensor, Tensor]:
    """Reproject per-view 3D points into other context views and sample RGB.

    Each source pixel uses the 3D point from its own view only. Returns zero-filled
    colors and zero validity where projection is out of frame or behind the camera.

    Args:
        extrinsics_c2w: Camera-to-world matrices, normalized like the encoder pose.
        intrinsics: Normalized intrinsics matching ``project`` / depth unprojection.
        pts3d: 3D points with shape [B, V, N, 3], one point per source-view pixel.
        image_colors: Context images in [0, 1], shape [B, V, 3, H, W].
        include_self: If True, keep all V target views. Otherwise drop self reprojection.

    Returns:
        warped_rgb: [B, V, N, V*3] or [B, V, N, (V-1)*3]
        warp_valid: [B, V, N, V] or [B, V, N, V-1], float mask in {0, 1}
    """
    b, v, _, _, _ = image_colors.shape
    v_src, n = pts3d.shape[1:3]
    if v_src != v:
        raise ValueError(f"pts3d views ({v_src}) must match image_colors views ({v})")

    if v == 0:
        raise ValueError("warp_neighbor_colors requires at least one context view")

    pts = pts3d[:, :, :, None, :].expand(-1, -1, -1, v, -1)
    ext = extrinsics_c2w[:, None, None, :, :, :].expand(b, v_src, n, -1, -1, -1)
    intri = intrinsics[:, None, None, :, :, :].expand(b, v_src, n, -1, -1, -1)

    pts_flat = rearrange(pts, "b vs n vt c -> (b vs n vt) c")
    ext_flat = rearrange(ext, "b vs n vt i j -> (b vs n vt) i j")
    int_flat = rearrange(intri, "b vs n vt i j -> (b vs n vt) i j")

    uv, in_front = project(pts_flat, ext_flat, int_flat)
    uv = rearrange(uv, "(b vs n vt) xy -> b vs n vt xy", b=b, vs=v_src, n=n, vt=v)
    in_front = rearrange(in_front, "(b vs n vt) -> b vs n vt", b=b, vs=v_src, n=n, vt=v)
    valid = in_front & _is_in_bounds(uv)

    grid = uv * 2.0 - 1.0
    warped = []
    for v_tgt in range(v):
        grid_t = rearrange(grid[:, :, :, v_tgt, :], "b vs n xy -> (b vs) n 1 xy")
        img_t = repeat(image_colors[:, v_tgt], "b c h w -> (b vs) c h w", vs=v_src)
        sampled = F.grid_sample(
            img_t,
            grid_t,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        warped.append(
            rearrange(sampled, "(b vs) c n 1 -> b vs n c", b=b, vs=v_src)
        )

    warped = torch.stack(warped, dim=3)
    warped = warped * valid[..., None].to(warped.dtype)

    if include_self:
        warped_rgb = rearrange(warped, "b vs n vt c -> b vs n (vt c)")
        warp_valid = valid.to(image_colors.dtype)
        return warped_rgb, warp_valid

    if v == 1:
        warped_rgb = warped.new_zeros(b, v_src, n, 0)
        warp_valid = valid.new_zeros(b, v_src, n, 0)
        return warped_rgb, warp_valid.to(image_colors.dtype)

    warped_rgb_list = []
    valid_list = []
    for vs_idx in range(v):
        keep = [j for j in range(v) if j != vs_idx]
        warped_rgb_list.append(
            rearrange(warped[:, vs_idx, :, keep, :], "b n vo c -> b n (vo c)")
        )
        valid_list.append(valid[:, vs_idx, :, keep].to(image_colors.dtype))

    warped_rgb = torch.stack(warped_rgb_list, dim=1)
    warp_valid = torch.stack(valid_list, dim=1)
    return warped_rgb, warp_valid
