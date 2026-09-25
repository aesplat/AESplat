from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn

from ...dataset.shims.normalize_shim import apply_normalize_shim
from ...dataset.types import BatchedExample, DataShim
from ...geometry.multi_view_warp import neighbor_warp_dim, warp_neighbor_colors
from ...geometry.projection import sample_image_grid
from ..types import Gaussians
from .backbone import BackboneCfg, get_backbone
from .common.gaussian_adapter import GaussianAdapter, GaussianAdapterCfg, UnifiedGaussianAdapter
from .encoder import Encoder
from .visualization.encoder_visualizer_epipolar_cfg import EncoderVisualizerEpipolarCfg

from .backbone.vggt.heads.dpt_gs_head import DPTGSHead
from .backbone.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from .backbone.vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map_batch
from ...misc.intrinsics_utils import normalize_intrinsics

# 0th-order real SH constant used by 3D Gaussian Splatting.
SH_C0 = 0.28209479177387814


def rgb_to_sh_dc(rgb: Float[Tensor, "*batch 3"]) -> Float[Tensor, "*batch 3"]:
    """Map RGB in [0, 1] to 3DGS DC SH coefficients."""
    return (rgb - 0.5) / SH_C0


def compute_gvsre_input(
    extrinsics_c2w: Float[Tensor, "batch view 4 4"],
    pts3d: Float[Tensor, "batch view gaussian 3"],
    eps: float = 1e-6,
) -> Float[Tensor, "batch view gaussian view_ray"]:
    """Build Gaussian-to-Views Spatial Relation Embedding (GVSRE) input features.

    For Gaussian (v, n) at world point X, stack [dir_c, log_dist_c] for all cameras c.
    This gives the spatial relation of one Gaussian to every context view.
    """
    cam_centers = extrinsics_c2w[:, :, :3, 3]
    vec = cam_centers[:, :, None, None, :] - pts3d[:, None, :, :, :]
    dist = vec.norm(dim=-1, keepdim=True).clamp_min(eps)
    dir_vec = vec / dist
    log_dist = torch.log(dist)
    return rearrange(
        torch.cat([dir_vec, log_dist], dim=-1),
        "b vc vs n c -> b vs n (vc c)",
    )


def compute_wcm(
    extrinsics: Float[Tensor, "batch view 4 4"],
    intrinsics: Float[Tensor, "batch view 3 3"],
    gaussian_means: Float[Tensor, "batch view gaussian 3"],
    image_colors: Float[Tensor, "batch view 3 height width"],
    max_context_views: int,
    include_self: bool = False,
) -> tuple[
    Float[Tensor, "batch view gaussian wcm_rgb"],
    Float[Tensor, "batch view gaussian wcm_valid"],
]:
    """Warped Color Map (WCM): neighbor-view colors reprojected onto each Gaussian.

    Pads RGB / validity channels to ``max_context_views`` so the VDAM MLP has a
    fixed input width under variable context counts.
    """
    wcm_rgb, wcm_valid = warp_neighbor_colors(
        extrinsics,
        intrinsics,
        gaussian_means,
        image_colors,
        include_self=include_self,
    )
    wcm_rgb_dim, wcm_valid_dim = neighbor_warp_dim(
        max_context_views,
        include_self=include_self,
    )
    v = extrinsics.shape[1]
    if v < max_context_views:
        wcm_rgb = torch.cat(
            [
                wcm_rgb,
                wcm_rgb.new_zeros(*wcm_rgb.shape[:-1], wcm_rgb_dim - wcm_rgb.shape[-1]),
            ],
            dim=-1,
        )
        wcm_valid = torch.cat(
            [
                wcm_valid,
                wcm_valid.new_zeros(
                    *wcm_valid.shape[:-1], wcm_valid_dim - wcm_valid.shape[-1]
                ),
            ],
            dim=-1,
        )
    return wcm_rgb, wcm_valid


def viam(
    rgb: Float[Tensor, "*batch 3"],
    color_dim: int,
    d_sh: int,
) -> Float[Tensor, "*batch color_dim"]:
    """View-Independent Appearance Embedding (VIAM): 0-order SH from pixel RGB."""
    sh = rgb.new_zeros(*rgb.shape[:-1], color_dim)
    sh[..., 0 :: d_sh] = rgb_to_sh_dc(rgb)
    return sh


class GVSRE(nn.Sequential):
    """Gaussian-to-Views Spatial Relation Embedding: direction and log-distance to every context camera."""

    def __init__(self, max_context_views: int, hidden_dim: int) -> None:
        ray_dim = max_context_views * 4
        super().__init__(
            nn.Linear(ray_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )


class VDAM(nn.Module):
    """View-Dependent Appearance Embedding.

    Predicts higher-order SH from GVSRE, context features, pixel colors, and WCM.
    DC (0-order) terms always come from VIAM; only residual higher-order bands are learned.
    """

    def __init__(
        self,
        context_dim: int,
        hidden_dim: int,
        color_dim: int,
        max_context_views: int = 2,
    ) -> None:
        super().__init__()
        self.color_dim = color_dim
        self.d_sh = color_dim // 3
        self.max_context_views = max_context_views

        wcm_rgb_dim, wcm_valid_dim = neighbor_warp_dim(
            max_context_views, include_self=False
        )
        mlp_in_dim = hidden_dim + context_dim + 3 + wcm_rgb_dim + wcm_valid_dim

        self.gvsre = GVSRE(max_context_views, hidden_dim)
        self.input_norm = nn.LayerNorm(mlp_in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        rest_dim = color_dim - 3
        self.rest_head = nn.Linear(hidden_dim, rest_dim)
        nn.init.zeros_(self.rest_head.weight)
        nn.init.zeros_(self.rest_head.bias)

        rest_mask = torch.ones(color_dim, dtype=torch.bool)
        rest_mask[0 :: self.d_sh] = False
        self.register_buffer("rest_mask", rest_mask, persistent=False)

    def _apply_sh_delta(
        self,
        sh: Float[Tensor, "*batch color_dim"],
        sh_delta: Float[Tensor, "*batch delta_dim"],
    ) -> Float[Tensor, "*batch color_dim"]:
        out = sh.clone()
        out[..., self.rest_mask] = out[..., self.rest_mask] + sh_delta
        return out

    def forward(
        self,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        context_features: Float[Tensor, "batch view channel height width"],
        gaussian_means: Float[Tensor, "batch view gaussian 3"],
        image_colors: Float[Tensor, "batch view 3 height width"],
        eps: float = 1e-8,
    ) -> Float[Tensor, "batch view gaussian color_dim"]:
        _, v, _, height, width = context_features.shape
        num_gaussians = gaussian_means.shape[2]
        if num_gaussians != height * width:
            raise ValueError(
                f"context features ({height}x{width}) and gaussian count ({num_gaussians}) must match"
            )
        if v > self.max_context_views:
            raise ValueError(
                f"got {v} context views but max_context_views={self.max_context_views}"
            )

        gvsre_input = compute_gvsre_input(extrinsics, gaussian_means, eps=eps)
        if v < self.max_context_views:
            pad = gvsre_input.new_zeros(
                *gvsre_input.shape[:-1], (self.max_context_views - v) * 4
            )
            gvsre_input = torch.cat([gvsre_input, pad], dim=-1)
        gvsre_emb = self.gvsre(gvsre_input)

        wcm_rgb, wcm_valid = compute_wcm(
            extrinsics,
            intrinsics,
            gaussian_means,
            image_colors,
            max_context_views=self.max_context_views,
            include_self=False,
        )

        context_feat = rearrange(context_features, "b v c h w -> b v (h w) c")
        pixel_colors = rearrange(image_colors, "b v c h w -> b v (h w) c")

        color_input = self.input_norm(
            torch.cat(
                [gvsre_emb, context_feat, pixel_colors, wcm_rgb, wcm_valid], dim=-1
            )
        )
        sh_delta = self.rest_head(self.mlp(color_input))

        sh = viam(pixel_colors, self.color_dim, self.d_sh)
        return self._apply_sh_delta(sh, sh_delta)


@dataclass
class OpacityMappingCfg:
    initial: float
    final: float
    warm_up: int


@dataclass
class EncoderAESplatCfg:
    name: Literal["aesplat"]
    backbone: BackboneCfg
    visualizer: EncoderVisualizerEpipolarCfg
    gaussian_adapter: GaussianAdapterCfg
    apply_bounds_shim: bool
    opacity_mapping: OpacityMappingCfg
    gaussians_per_pixel: int
    num_surfaces: int
    gs_params_head_type: str
    pretrained_weights: str = ""
    input_mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    input_std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    pose_free: bool = True
    pose_make_baseline_1: bool = True
    pose_make_relative: bool = True

    estimating_focal: bool = False
    estimating_pose: bool = True

    equal_fxfy: bool = True
    equal_view_intrinsics: bool = True

    near_plane: float = 1.0
    far_plane: float = 100.0

    appearance_hidden_dim: int = 256
    context_feature_dim: int = 128
    appearance_max_context_views: int = 2


class EncoderAESplat(Encoder[EncoderAESplatCfg]):
    backbone: nn.Module
    gaussian_adapter: GaussianAdapter

    def __init__(self, cfg: EncoderAESplatCfg) -> None:
        super().__init__(cfg)

        self.backbone = get_backbone(cfg.backbone, 3)

        self.pose_free = cfg.pose_free
        if self.pose_free:
            self.gaussian_adapter = UnifiedGaussianAdapter(cfg.gaussian_adapter)
        else:
            self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)

        self.patch_size = 14
        self.geometry_gs_dim = 1 + 7  # opacity + scale(3) + rotation(4)
        self.color_dim = 3 * self.gaussian_adapter.d_sh

        self.embed_dim = 1024
        self.set_gs_params_head(cfg, cfg.gs_params_head_type)

        self.vdam = VDAM(
            context_dim=cfg.context_feature_dim,
            hidden_dim=cfg.appearance_hidden_dim,
            color_dim=self.color_dim,
            max_context_views=cfg.appearance_max_context_views,
        )

    def set_gs_params_head(self, cfg, head_type):
        if head_type == 'linear':
            self.gaussian_param_head = nn.Sequential(
                nn.ReLU(),
                nn.Linear(
                    self.embed_dim,
                    cfg.num_surfaces * self.patch_size ** 2 * self.geometry_gs_dim,
                ),
            )
            raise NotImplementedError(
                "VDAM requires context features from a DPT head"
            )
        elif 'dpt' in head_type:
            self.gaussian_param_head = DPTGSHead(
                dim_in=2 * self.embed_dim,
                output_dim=self.geometry_gs_dim * cfg.num_surfaces,
            )
        else:
            raise NotImplementedError(f"unexpected {head_type=}")

    def map_pdf_to_opacity(
        self,
        pdf: Float[Tensor, " *batch"],
        global_step: int,
    ) -> Float[Tensor, " *batch"]:
        # https://www.desmos.com/calculator/opvwti3ba9
        cfg = self.cfg.opacity_mapping
        x = cfg.initial + min(global_step / cfg.warm_up, 1) * (cfg.final - cfg.initial)
        exponent = 2**x
        return 0.5 * (1 - (1 - pdf) ** exponent + pdf ** (1 / exponent))

    def forward(
        self,
        context: dict,
        global_step: int = 0,
        visualization_dump: Optional[dict] = None,
        target: Optional[dict] = None,
    ):
        device = context["image"].device
        b, v_cxt, _, h, w = context["image"].shape

        if target is not None:
            v_tgt = target["image"].shape[1]
            context_target = dict()
            context_target["image"] = torch.cat([context["image"], target["image"]], dim=1)
            context_target["intrinsics"] = torch.cat([context["intrinsics"], target["intrinsics"]], dim=1)
            aggregated_tokens_list, ps_idx = self.backbone(context_target, target_num_views=v_tgt)
        else:
            v_tgt = 0
            aggregated_tokens_list, ps_idx = self.backbone(context, target_num_views=0)

        if self.cfg.estimating_pose or self.cfg.estimating_focal:
            
            pose_enc = self.backbone.model.camera_head(
                aggregated_tokens_list,
                num_iterations=self.backbone.cfg.num_iterations
            )
            pose_enc = pose_enc[-1]
            extri, intri = pose_encoding_to_extri_intri(
                pose_enc, context["image"].shape[-2:],
                equal_fxfy=self.cfg.equal_fxfy,
                equal_view_intrinsics=self.cfg.equal_view_intrinsics
            )
            extri = self.process_pose(extri, v_cxt)
            intri = normalize_intrinsics(intri, w, h)

            if self.cfg.estimating_pose:
                pred_extrinsics = extri

            if self.cfg.estimating_focal:
                pred_intrinsics = intri

        context_aggregated_tokens_list = []
        for aggregated_tokens in aggregated_tokens_list:
            context_aggregated_tokens_list.append(aggregated_tokens[:, :v_cxt].contiguous())

        # Predict Depth Maps
        depth_map, depth_conf = self.backbone.model.depth_head(context_aggregated_tokens_list, context["image"], ps_idx)
        if self.backbone.cfg.depth_activation == 'sigmoid':
            depth_map = (1 - depth_map) * self.cfg.near_plane + depth_map * self.cfg.far_plane

        depths_per_view = depth_map.squeeze(-1)

        context_extrinsics = pred_extrinsics[:, :v_cxt] if self.cfg.estimating_pose else context["extrinsics"]
        context_intrinsics = pred_intrinsics[:, :v_cxt] if self.cfg.estimating_focal else context["intrinsics"]

        point_map_from_depth = unproject_depth_map_to_point_map_batch(
            rearrange(depth_map, "b v ... -> (b v) ..."),
            rearrange(context_extrinsics, "b v ... -> (b v) ..."),
            rearrange(context_intrinsics, "b v ... -> (b v) ..."),
        )
        depth_to_pts_all = rearrange(point_map_from_depth, "(b v) ... -> b v ...", b=b, v=v_cxt)
        depth_to_pts_all = rearrange(depth_to_pts_all, "b v h w xyz -> b v (h w) xyz")

        # Predict gaussian geometry (opacity, scale, rotation) and context features.
        gs_map, context_features = self.gaussian_param_head(
            context_aggregated_tokens_list,
            context["image"],
            ps_idx,
            return_context_features=True,
        )
        gaussians = rearrange(gs_map, "b v h w c -> b v (h w) c")
        gaussians = rearrange(gaussians, "... (srf c) -> ... srf c", srf=self.cfg.num_surfaces)
        densities = gaussians[..., 0].sigmoid().unsqueeze(-1)
        geometry_params = gaussians[..., 1:]

        
        # VDAM predicts higher-order SH; VIAM (0-order SH from RGB) is applied inside.
        colors = self.vdam(context_extrinsics, context_intrinsics, context_features, depth_to_pts_all, context["image"])
        colors = colors.unsqueeze(-2).expand(-1, -1, -1, self.cfg.num_surfaces, -1)
        raw_gaussians = torch.cat([geometry_params, colors], dim=-1)

        depth_to_pts_all = depth_to_pts_all.unsqueeze(-2)

        if self.pose_free:
            gaussians = self.gaussian_adapter.forward(
                depth_to_pts_all.unsqueeze(-2),
                self.map_pdf_to_opacity(densities, global_step),
                rearrange(raw_gaussians, "b v r srf c -> b v r srf () c"),
            )
        else:
            xy_ray, _ = sample_image_grid((h, w), device)
            xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy")
            xy_ray = xy_ray[None, None, ...].expand(b, v_cxt, -1, -1, -1)

            gaussians = self.gaussian_adapter.forward(
                rearrange(context_extrinsics, "b v i j -> b v () () () i j"),
                rearrange(context_intrinsics, "b v i j -> b v () () () i j"),
                rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
                rearrange(depths_per_view, "b v h w -> b v (h w) () ()").contiguous(),
                self.map_pdf_to_opacity(densities, global_step),
                rearrange(raw_gaussians, "b v r srf c -> b v r srf () c"),
                (h, w),
            )

        # Dump visualizations if needed.
        if visualization_dump is not None:
            visualization_dump["depth"] = depths_per_view
            visualization_dump["scales"] = rearrange(
                gaussians.scales, "b v r srf spp xyz -> b (v r srf spp) xyz"
            )
            visualization_dump["rotations"] = rearrange(
                gaussians.rotations, "b v r srf spp xyzw -> b (v r srf spp) xyzw"
            )
            visualization_dump["means"] = rearrange(
                gaussians.means, "b v (h w) srf spp xyz -> b v h w (srf spp) xyz", h=h, w=w
            ) # (b, v, h, w, 1, 3)
            visualization_dump['opacities'] = rearrange(
                gaussians.opacities, "b v (h w) srf s -> b v h w srf s", h=h, w=w
            ) # (b, v, h, w, 1, 1)

        encoder_output = dict()

        encoder_output["gaussians"] = Gaussians(
            rearrange(gaussians.means, "b v r srf spp xyz -> b (v r srf spp) xyz"),
            rearrange(gaussians.covariances, "b v r srf spp i j -> b (v r srf spp) i j"),
            rearrange(gaussians.rotations, "b v r srf spp i  -> b (v r srf spp) i "),
            rearrange(gaussians.scales, "b v r srf spp i  -> b (v r srf spp) i "),
            rearrange(gaussians.harmonics, "b v r srf spp c d_sh -> b (v r srf spp) c d_sh"),
            rearrange(gaussians.opacities, "b v r srf spp -> b (v r srf spp)"),
        )

        if self.cfg.estimating_pose:
            encoder_output['extrinsics'] = dict()
            encoder_output['extrinsics']['c'] = pred_extrinsics[:, :v_cxt]
            if target is not None:
                encoder_output['extrinsics']['cwt'] = pred_extrinsics

        if self.cfg.estimating_focal:
            encoder_output['intrinsics'] = dict()
            encoder_output['intrinsics']['c'] = pred_intrinsics[:, :v_cxt]
            if target is not None:
                encoder_output['intrinsics']['cwt'] = pred_intrinsics

        return encoder_output

    def process_pose(self, poses, context_views):
        b, v = poses.shape[:2]

        poses = closed_form_inverse_se3(rearrange(poses, "b v ... -> (b v) ...")) # world to cam -> cam to world 
        poses = rearrange(poses, "(b v) ... -> b v ...", b=b, v=v)

        if self.cfg.pose_make_baseline_1:
            a = poses[:, 0, :3, 3]  # [b, 3]
            b = poses[:, context_views - 1, :3, 3]  #  [b, 3]

            scale = (a - b).norm(dim=1, keepdim=True)  # [b, 1]

            poses[:, :, :3, 3] /= scale.unsqueeze(-1)

        if self.cfg.pose_make_relative:
            base_context_pose = poses[:,0] # [b, 4, 4]
            inv_base_context_pose = torch.inverse(base_context_pose)
            poses = inv_base_context_pose[:, None, :, :] @ poses # [b,1,4,4] @ [b,v,4,4]

        return poses
        

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_normalize_shim(
                batch,
                self.cfg.input_mean,
                self.cfg.input_std,
            )
            return batch

        return data_shim
