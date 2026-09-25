from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable, Any, Dict

import moviepy.editor as mpy
import torch
import wandb
from einops import pack, rearrange, repeat
from jaxtyping import Float
from lightning.pytorch import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from tabulate import tabulate
from torch import Tensor, nn, optim
import json
import numpy as np
import cv2
import os
import time

from ..dataset.data_module import get_data_shim
from ..dataset.types import BatchedExample
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import get_cfg
from ..loss import Loss
from ..loss.loss_point import Regr3D
from ..misc.benchmarker import Benchmarker
from ..misc.image_io import prep_image, save_image
from ..misc.LocalLogger import LOG_PATH, LocalLogger
from ..misc.nn_module_tools import convert_to_buffer
from .glb_export import export_glb
from ..misc.step_tracker import StepTracker
from ..misc.utils import vis_depth_map, confidence_map, get_overlap_tag
from ..visualization.annotation import add_label
from ..visualization.camera_trajectory.interpolation import (
    interpolate_extrinsics,
    interpolate_intrinsics,
)
from ..visualization.camera_trajectory.wobble import (
    generate_wobble,
    generate_wobble_transformation,
)
from ..visualization.color_map import apply_color_map_to_image
from ..visualization.layout import add_border, hcat, vcat
from ..visualization.validation_in_3d import render_cameras, render_projections,render_cameras_es
from .decoder.decoder import Decoder, DepthRenderingMode
from .encoder import Encoder
from .encoder.visualization.encoder_visualizer import EncoderVisualizer
from ..misc.intrinsics_utils import estimate_intrinsics
from ..evaluation.metrics import compute_pose_error, compute_pose_error_for_batch

@dataclass
class OptimizerCfg:
    lr: float
    warm_up_steps: int
    backbone_lr_multiplier: float
    min_lr_multiplier: float
    appearance_lr_multiplier: float = 3.0


@dataclass
class TestCfg:
    output_path: Path
    align_pose: bool
    pose_align_steps: int
    opt_lr: float
    compute_scores: bool
    save_image: bool
    save_video: bool
    save_compare: bool
    save_glb: bool = False
    save_depth: bool = False


@dataclass
class TrainCfg:
    depth_mode: DepthRenderingMode | None
    extended_visualization: bool
    print_log_every_n_steps: int
    distiller: str
    distill_max_steps: int
    training_context: bool
    freeze_pretrained: bool 
    freeze_backbone: bool
    freeze_pose_head: bool 
    freeze_aggregator: bool
    freeze_intrinsics_head: bool

    random_drop_context_views: bool = False
    random_drop_target_views: bool = False

    pretrain_camera_head: bool = False

def dropout_context_views(v_cxt):
    assert v_cxt >= 2, "Need at least 2 context views to preserve left and right"

    # Always keep the first and last view
    left_idx = 0
    right_idx = v_cxt - 1
    if v_cxt > 2:
        # Indices between left and right (exclusive)
        middle_indices = torch.arange(1, v_cxt - 1)
        # Randomly decide how many to keep (can be zero)
        num_keep = torch.randint(low=0, high=len(middle_indices) + 1, size=()).item()
        kept_middle = middle_indices[torch.randperm(len(middle_indices))[:num_keep]]
        selected_indices = torch.cat([torch.tensor([left_idx]), kept_middle, torch.tensor([right_idx])])
        selected_indices, _ = torch.sort(selected_indices)
    else:
        selected_indices = torch.tensor([left_idx, right_idx])  # Only 2 views
    return selected_indices

def dropout_target_views(v, num_keep=None):
    # keep at lease one view for gaussians
    all_indices = torch.arange(0, v)
    if num_keep is None:
        num_keep = torch.randint(low=1, high=v+1, size=()).item()
    kept_indices = all_indices[torch.randperm(len(all_indices))[:num_keep]]
    kept_indices, _ = torch.sort(kept_indices)
    return kept_indices



@runtime_checkable
class TrajectoryFn(Protocol):
    def __call__(
        self,
        t: Float[Tensor, " t"],
    ) -> tuple[
        Float[Tensor, "batch view 4 4"],  # extrinsics
        Float[Tensor, "batch view 3 3"],  # intrinsics
    ]:
        pass


class ModelWrapper(LightningModule):
    logger: Optional[WandbLogger]
    encoder: nn.Module
    encoder_visualizer: Optional[EncoderVisualizer]
    decoder: Decoder
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    step_tracker: StepTracker | None

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        encoder: Encoder,
        encoder_visualizer: Optional[EncoderVisualizer],
        decoder: Decoder,
        losses: list[Loss],
        step_tracker: StepTracker | None,
        distiller: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker

        # Set up the model.
        self.encoder = encoder
        self.encoder_visualizer = encoder_visualizer
        self.decoder = decoder
        self.data_shim = get_data_shim(self.encoder)
        self.losses = nn.ModuleList(losses)

        self.distiller = distiller
        self.distiller_loss = None
        if self.distiller is not None:
            convert_to_buffer(self.distiller, persistent=False)
            self.distiller_loss = Regr3D()

        # This is used for testing.
        self.benchmarker = Benchmarker()

        self.test_step_outputs = {}

        # Metric tracking state (used in print_preview_metrics and on_test_end)
        self.running_metrics = None
        self.running_metric_steps = 0
        self.all_metrics = {}
        self.running_metrics_sub = None
        self.running_metric_steps_sub = {}
        self.all_metrics_sub = {}

        
        # self.freeze_params(freeze_keywords=['backbone.model.aggregator.patch_embed'])

        # if train_cfg.freeze_backbone: 
        #     self.freeze_params(freeze_keywords=['backbone.model.aggregator.patch_embed'])

        # if train_cfg.freeze_pretrained: 
        #     self.freeze_params(unfreeze_keywords=["gaussian_param_head", "pose_head", "intrinsic_encoder"])

        # if self.train_cfg.freeze_pose_head:
        #     self.freeze_params(freeze_keywords=['pose_head'])

        

        self.ckpt_path = None

    def training_step(self, batch, batch_idx):
        # combine batch from different dataloaders
        if isinstance(batch, list):
            batch_combined = None
            for batch_per_dl in batch:
                if batch_combined is None:
                    batch_combined = batch_per_dl
                else:
                    for k in batch_combined.keys():
                        if isinstance(batch_combined[k], list):
                            batch_combined[k] += batch_per_dl[k]
                        elif isinstance(batch_combined[k], dict):
                            for kk in batch_combined[k].keys():
                                batch_combined[k][kk] = torch.cat([batch_combined[k][kk], batch_per_dl[k][kk]], dim=0)
                        else:
                            raise NotImplementedError
            batch = batch_combined

        if self.train_cfg.random_drop_context_views:
            v_cxt = batch["context"]["image"].shape[1]
            selected_indices = dropout_context_views(v_cxt)
            for key in ["image", "intrinsics", "extrinsics", "index", "near", "far"]:
                batch["context"][key] = batch["context"][key][:, selected_indices]

        if self.train_cfg.random_drop_target_views:
            v_tgt = batch["target"]["image"].shape[1]
            selected_indices = dropout_target_views(v_tgt)
            for key in batch["target"].keys():
                batch["target"][key] = batch["target"][key][:, selected_indices]

        b, v_tgt, _, h, w = batch["target"]["image"].shape
        v_cxt = batch["context"]["image"].shape[1]


        # Run the model.
        visualization_dump = {}
        encoder_output = self.encoder(batch["context"], self.global_step, visualization_dump=visualization_dump, target=batch["target"] if self.encoder.cfg.estimating_pose else None)


        if self.encoder.cfg.estimating_pose:
            pred_extrinsics, pred_extrinsics_cwt = encoder_output['extrinsics']['c'], encoder_output['extrinsics']['cwt'] 
            target_extrinsics = pred_extrinsics_cwt[:, v_cxt:]
            context_extrinsics = pred_extrinsics_cwt[:, :v_cxt]
        else:
            target_extrinsics = batch["target"]["extrinsics"]
            context_extrinsics = batch["context"]["extrinsics"]


        if self.encoder.cfg.estimating_focal:
            pred_intrinsics_cwt = encoder_output['intrinsics']['cwt']
            target_intrinsics = pred_intrinsics_cwt[:, v_cxt:]
            context_intrinsics = pred_intrinsics_cwt[:, :v_cxt]
            # print("estimate focal fx", target_intrinsics[0,0,0,0]*w, "gt focal", batch["target"]["intrinsics"][0,0,0,0]*w)
        else:
            target_intrinsics = batch["target"]["intrinsics"]
            context_intrinsics = batch["context"]["intrinsics"]

        total_loss = 0

        gaussians = encoder_output["gaussians"]
        # Determine decoder inputs
        extrinsics = target_extrinsics if not self.train_cfg.training_context else torch.cat([context_extrinsics, target_extrinsics], dim=1)
        intrinsics = target_intrinsics if not self.train_cfg.training_context else torch.cat([context_intrinsics, target_intrinsics], dim=1)
        near = batch["target"]["near"] if not self.train_cfg.training_context else torch.cat([batch["context"]["near"], batch["target"]["near"]], dim=1)
        far = batch["target"]["far"] if not self.train_cfg.training_context else torch.cat([batch["context"]["far"], batch["target"]["far"]], dim=1)
        target_gt = batch["target"]["image"] if not self.train_cfg.training_context else torch.cat([batch["context"]["image"], batch["target"]["image"]], dim=1)

        # Run decoder
        output = self.decoder.forward(
            gaussians,
            extrinsics,
            intrinsics,
            near,
            far,
            (h, w),
            depth_mode=self.train_cfg.depth_mode,
        )

        # Compute PSNR
        psnr = compute_psnr(
            rearrange(target_gt, "b v c h w -> (b v) c h w"),
            rearrange(output.color, "b v c h w -> (b v) c h w"),
            )
        self.log(f"train/psnr", psnr.mean())

            
        # Compute and log loss.
        for loss_fn in self.losses:
            if loss_fn.name in ['mse', 'lpips']:
                loss = loss_fn.forward(output.color, target_gt, gaussians, self.global_step)
                self.log(f"loss/{loss_fn.name}", loss)
                total_loss += loss



        self.log("loss/total", total_loss)

        if self.encoder.cfg.estimating_pose:
            context_rot_error, context_transl_error = compute_pose_error_for_batch(pred_extrinsics_cwt[:,v_cxt-1], batch["context"]["extrinsics"][:,v_cxt-1])
            target_rot_error, target_transl_error = compute_pose_error_for_batch(pred_extrinsics_cwt[:,v_cxt:], batch["target"]["extrinsics"])

            self.log(f"train/context_angular_error", context_rot_error)
            self.log(f"train/context_transl_error", context_transl_error)
            self.log(f"train/target_angular_error", target_rot_error)
            self.log(f"train/target_transl_error", target_transl_error)

        

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        ):
            print(
                f"Epoch {self.current_epoch}; "
                f"train step {self.global_step}; "
                f"scene = {[x[:20] for x in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"target = {batch['target']['index'].tolist()}; "
                f"loss = {total_loss:.6f}; "
                 f"psnr = {psnr.mean().item():.6f}; "
            )
        self.log("info/global_step", self.global_step)  # hack for ckpt monitor

        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        return total_loss
        
        

    def test_step(self, batch, batch_idx):
        v_cxt = batch["context"]["image"].shape[1]
        b, v_tgt, _, h, w = batch["target"]["image"].shape
        assert b == 1

        if batch_idx % 100 == 0:
            print(f"Test step {batch_idx:0>6}.")


        visualization_dump = {}

        depth_pred = None
        if self.encoder.cfg.estimating_pose:
            # Render Gaussians.
            extrinsics_list = []
            rgb_list = []
            depth_list = []
            for target_view in range(v_tgt):
                # test one by one
                target_data = {
                    "image": batch["target"]["image"][:, target_view:target_view + 1],
                    "intrinsics": batch["target"]["intrinsics"][:, target_view:target_view + 1],
                    "near": batch["target"]["near"][:, target_view:target_view + 1],
                    "far": batch["target"]["far"][:, target_view:target_view + 1],
                }

                with self.benchmarker.time("encoder"):
                    encoder_output = self.encoder(batch["context"], self.global_step, visualization_dump=visualization_dump, target=target_data)
                    
                pred_extrinsics_cwt = encoder_output['extrinsics']['cwt'] 
                gaussians = encoder_output["gaussians"]

                if self.encoder.cfg.estimating_focal: 
                    pred_intrinsics_cwt = encoder_output['intrinsics']['cwt'] 
                    target_intrinsics = pred_intrinsics_cwt[:, v_cxt:]
                    # print("estimate focal", target_intrinsics[0,0,0,0]*w, "gt focal", batch["target"]["intrinsics"][0,target_view,0,0]*w)
                else:
                    target_intrinsics = target_data["intrinsics"]


                if self.test_cfg.align_pose:
                    output, updated_extrinsics = self.test_step_align(target_data, gaussians, target_intrinsics, initial_extrinsics=pred_extrinsics_cwt[:, v_cxt:])

                else:
                    with self.benchmarker.time("decoder", num_calls=1):
                        output = self.decoder.forward(
                            gaussians,
                            pred_extrinsics_cwt[:, v_cxt:],
                            target_intrinsics,
                            batch["target"]["near"][:,target_view:target_view+1],
                            batch["target"]["far"][:,target_view:target_view+1],
                            (h, w),
                        )

                extrinsics_list.append(pred_extrinsics_cwt[:, v_cxt:])    
                rgb_list.append(output.color)
                if output.depth is not None:
                    depth_list.append(output.depth)


            target_extrinsics =  torch.cat(extrinsics_list, dim=1) # (b, v, 4, 4)
            rgb_pred =  torch.cat(rgb_list, dim=1)[0] # (v, 3, h, w)
            if depth_list:
                depth_pred = torch.cat(depth_list, dim=1)[0]  # (v, h, w)


        else:
            # Render Gaussians.
            with self.benchmarker.time("encoder"):
                encoder_output = self.encoder(batch["context"], self.global_step, visualization_dump=visualization_dump)
                

            target_extrinsics = batch["target"]["extrinsics"]

            if self.encoder.cfg.estimating_focal: 
                pred_intrinsics_cwt = encoder_output['intrinsics']['cwt'] 
                target_intrinsics = pred_intrinsics_cwt[:, v_cxt:]
                # print("estimate focal", target_intrinsics[0,0,0,0]*w, "gt focal", batch["target"]["intrinsics"][0,0,0,0]*w)
            else:
                target_intrinsics = batch["target"]["intrinsics"]

            gaussians = encoder_output['gaussians']

            # align the target pose
            if self.test_cfg.align_pose:
                output, updated_extrinsics = self.test_step_align(batch["target"], gaussians, target_intrinsics)
            else:
                with self.benchmarker.time("decoder", num_calls=v_tgt):
                    output = self.decoder.forward(
                        gaussians,
                        target_extrinsics,
                        target_intrinsics,
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                    )
            rgb_pred = output.color[0] # (v, 3, h, w)
            if output.depth is not None:
                depth_pred = output.depth[0]  # (v, h, w)



        (scene,) = batch["scene"]
        rgb_gt = batch["target"]["image"][0]
        
        # compute scores
        if self.test_cfg.compute_scores:
            overlap = batch["context"]["overlap"][0]
            overlap_tag = get_overlap_tag(overlap)

            all_metrics = {}

            all_metrics.update({
                f"lpips": compute_lpips(rgb_gt, rgb_pred).mean(),
                f"ssim": compute_ssim(rgb_gt, rgb_pred).mean(),
                f"psnr": compute_psnr(rgb_gt, rgb_pred).mean(),
            })

            if self.encoder.cfg.estimating_pose:
                target_rot_error, target_transl_error = compute_pose_error_for_batch(target_extrinsics, batch["target"]["extrinsics"])
                context_rot_error, context_transl_error = compute_pose_error_for_batch(pred_extrinsics_cwt[:,v_cxt-1], batch["context"]["extrinsics"][:,v_cxt-1])
                target_pose_error = torch.max(target_rot_error, target_transl_error)
                context_pose_error = torch.max(context_rot_error, context_transl_error)
                all_metrics.update({
                    f"tgt_e_R": target_rot_error,
                    f"tgt_e_t": target_transl_error,
                    f"tgt_e_pose": target_pose_error,
                    f"cxt_e_R": context_rot_error,
                    f"cxt_e_t": context_transl_error,
                    f"cxt_e_pose": context_pose_error,
                })
            

            if scene not in self.test_step_outputs:
                self.test_step_outputs[scene] = [overlap_tag]
                self.test_step_outputs[scene] += [all_metrics[f'psnr'].item(), all_metrics[f'ssim'].item(),  all_metrics[f'lpips'].item()]

            methods = ['ours']

            # Lightning summary table: image metrics only (pose kept for preview / AUC).
            self.log_dict({k: all_metrics[k] for k in ("psnr", "ssim", "lpips")})
            self.print_preview_metrics(all_metrics, methods, overlap_tag=overlap_tag)

        # Save images.
        name = get_cfg()["wandb"]["name"]
        path = self.test_cfg.output_path / name

        if self.test_cfg.save_image:
            for index, pred in zip(batch["target"]["index"][0], rgb_pred):
                save_image(pred, path / scene / f"color/{index:0>6}.png")

        if self.test_cfg.save_depth and depth_pred is not None:
            depth_vis = vis_depth_map(depth_pred)
            for index, depth, depth_raw in zip(
                batch["target"]["index"][0], depth_vis, depth_pred
            ):
                save_image(depth, path / scene / f"depth/{index:0>6}.png")
                # Raw metric depth for Abs Rel / τ evaluation (PNG is only visualization).
                np.save(
                    path / scene / f"depth/{index:0>6}.npy",
                    depth_raw.detach().cpu().float().numpy(),
                )

        if self.test_cfg.save_video:
            frame_str = "_".join([str(x.item()) for x in batch["context"]["index"][0]])
            video_dir = path / scene / "video" / frame_str
            self.render_video_interpolation(batch, save_dir=video_dir)
            if self.train_cfg.extended_visualization:
                self.render_video_wobble(batch, save_dir=video_dir)
                self.render_video_interpolation_exaggerated(batch, save_dir=video_dir)

        if self.test_cfg.save_glb:
            frame_str = "_".join([str(x.item()) for x in batch["context"]["index"][0]])
            if self.encoder.cfg.estimating_pose:
                # Context poses from the last encoder call; append predicted target poses.
                context_c2w = pred_extrinsics_cwt[0, :v_cxt]
                cams2world = torch.cat([context_c2w, target_extrinsics[0]], dim=0)
            else:
                cams2world = batch["context"]["extrinsics"][0]

            context_images = batch["context"]["image"][0]
            focals = (batch["context"]["intrinsics"][0, :, 0, 0] * w).detach().cpu().tolist()
            if self.encoder.cfg.estimating_pose:
                # Pad focals for target cameras (no textured planes for targets).
                focals = focals + [focals[-1]] * v_tgt

            export_glb(
                gaussians.means[0],
                gaussians.harmonics[0],
                gaussians.opacities[0],
                cams2world,
                path / scene / "glb" / f"{frame_str}.glb",
                images=context_images,
                focals=focals,
            )

        if self.test_cfg.save_compare:
            # Construct comparison image.
            context_img = batch["context"]["image"][0]
            comparison = [
                add_label(vcat(*context_img), "Context"),
                add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
                add_label(vcat(*rgb_pred), "Target (Prediction)")
            ]
            save_image(add_border(hcat(*comparison)), path / f"{scene}.png")


    def test_step_align(self, target, gaussians, intrinsics, initial_extrinsics=None):
        self.encoder.eval()
        # freeze all parameters
        for param in self.encoder.parameters():
            param.requires_grad = False

        b, v, _, h, w = target["image"].shape
        device = target["image"].device
        with torch.set_grad_enabled(True):
            if initial_extrinsics is not None:
                extrinsics = nn.Parameter(initial_extrinsics)
            else:
                extrinsics = nn.Parameter(target["extrinsics"])

            opt_params = []
            opt_params.append(
                {
                    "params": [extrinsics],
                    "lr": self.test_cfg.opt_lr,
                }
            )

            pose_optimizer = torch.optim.Adam(opt_params)

            with self.benchmarker.time("optimize"):
                for i in range(self.test_cfg.pose_align_steps):
                    pose_optimizer.zero_grad()

                    output = self.decoder.forward(
                        gaussians,
                        extrinsics,
                        intrinsics,
                        target["near"],
                        target["far"],
                        (h, w)
                    )

                    # Compute and log loss.
                    total_loss = 0
                    for loss_fn in self.losses:
                        if loss_fn.name in ["mse", "lpips"]:
                            loss = loss_fn.forward(output.color, target["image"], gaussians, self.global_step)
                            total_loss = total_loss + loss

                    total_loss.backward()

                    if (i == 0) or (i % 50 == 0) or (i == self.test_cfg.pose_align_steps - 1):
                        print(i, total_loss.item())

                    pose_optimizer.step()

        return output, extrinsics

    

    def on_test_end(self) -> None:
        name = get_cfg()["wandb"]["name"]
        self.benchmarker.dump(self.test_cfg.output_path / name / "benchmark.json")
        self.benchmarker.dump_memory(
            self.test_cfg.output_path / name / "peak_memory.json"
        )


        if self.ckpt_path is not None:
            with open(self.test_cfg.output_path / name  / "test_ckpt_path.txt", "w") as f:
                f.write(f"{self.ckpt_path}\n")

        with (self.test_cfg.output_path / name  / f"scores_all.json").open("w") as f:
            json.dump(self.test_step_outputs, f, indent=2)

        def convert_tensors_to_values(metrics_dict):
            return {k: convert_tensors_to_values(v) if isinstance(v, dict) else v.item() for k, v in metrics_dict.items()}

        running_metrics = convert_tensors_to_values(self.running_metrics)
        with (self.test_cfg.output_path / name  / f"scores_all_avg.json").open("w") as f:
            json.dump(running_metrics, f, indent=2)

        running_metrics_sub = convert_tensors_to_values(self.running_metrics_sub)
        with (self.test_cfg.output_path / name  / f"scores_sub_avg.json").open("w") as f:
            json.dump(running_metrics_sub, f, indent=2)


    @rank_zero_only
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
         # Render Gaussians.
        if self.train_cfg.random_drop_context_views:
            v_cxt = batch["context"]["image"].shape[1]
            selected_indices = dropout_context_views(v_cxt)
            # Apply selection to all context elements
            for key in ["image", "intrinsics", "extrinsics", "index", "near", "far"]:
                batch["context"][key] = batch["context"][key][:, selected_indices]

        
        if self.train_cfg.random_drop_target_views:
            v_tgt = batch["target"]["image"].shape[1]
            selected_indices = dropout_target_views(v_tgt)
            # Apply selection to all target elements
            for key in batch["target"].keys():
                batch["target"][key] = batch["target"][key][:, selected_indices]


        if self.global_rank == 0:
            print(
                f"validation step {self.global_step}; "
                f"scene = {batch['scene']}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"target = {batch['target']['index'].tolist()}"
            )

        v_cxt = batch["context"]["image"].shape[1]
        b, v_tgt, _, h, w = batch["target"]["image"].shape
        assert b == 1

        visualization_dump = {}
        encoder_output = self.encoder(batch["context"], self.global_step, visualization_dump=visualization_dump, target=batch["target"] if self.encoder.cfg.estimating_pose else None)

        if self.encoder.cfg.estimating_pose:
            pred_extrinsics, pred_extrinsics_cwt = encoder_output['extrinsics']['c'], encoder_output['extrinsics']['cwt'] 
            target_extrinsics = pred_extrinsics_cwt[:, v_cxt:]
            context_extrinsics = pred_extrinsics_cwt[:, :v_cxt]
        else:
            target_extrinsics = batch["target"]["extrinsics"]
            context_extrinsics = batch["context"]["extrinsics"]
            
        
        if self.encoder.cfg.estimating_focal:
            if "intrinsics" in encoder_output:
                pred_intrinsics_cwt = encoder_output['intrinsics']['cwt']
                target_intrinsics = pred_intrinsics_cwt[:, v_cxt:]
                context_intrinsics = pred_intrinsics_cwt[:, :v_cxt]
            else:
                intrinsics = estimate_intrinsics(visualization_dump['means'].squeeze(-2), h, w)
                target_intrinsics = intrinsics.unsqueeze(1).repeat(1, v_tgt, 1, 1)
                context_intrinsics = intrinsics.unsqueeze(1).repeat(1, v_cxt, 1, 1)
        else:
            target_intrinsics = batch["target"]["intrinsics"]
            context_intrinsics = batch["context"]["intrinsics"]


        gaussians = encoder_output['gaussians']

        # Render context + target views for validation visualization
        extrinsics = torch.cat([context_extrinsics, target_extrinsics], dim=1)
        intrinsics = torch.cat([context_intrinsics, target_intrinsics], dim=1)
        near = torch.cat([batch["context"]["near"], batch["target"]["near"]], dim=1)
        far = torch.cat([batch["context"]["far"], batch["target"]["far"]], dim=1)
        target_gt = torch.cat([batch["context"]["image"], batch["target"]["image"]], dim=1)

        # Run decoder
        output = self.decoder.forward(
            gaussians,
            extrinsics,
            intrinsics,
            near,
            far,
            (h, w),
            depth_mode=self.train_cfg.depth_mode,
        )

        # Compute validation metrics.
        rgb_gt = target_gt[0]
        rgb_pred = output.color[0]
        depth_pred = vis_depth_map(output.depth[0])

        # Target view metrics
        psnr = compute_psnr(rgb_gt[v_cxt:], rgb_pred[v_cxt:]).mean()
        self.log(f"val/psnr", psnr)
        lpips = compute_lpips(rgb_gt[v_cxt:], rgb_pred[v_cxt:]).mean()
        self.log(f"val/lpips", lpips)
        ssim_val = compute_ssim(rgb_gt[v_cxt:], rgb_pred[v_cxt:]).mean()
        self.log(f"val/ssim", ssim_val)

        # Context view metrics
        psnr = compute_psnr(rgb_gt[:v_cxt], rgb_pred[:v_cxt]).mean()
        self.log(f"val/context/psnr", psnr)
        lpips = compute_lpips(rgb_gt[:v_cxt], rgb_pred[:v_cxt]).mean()
        self.log(f"val/context/lpips", lpips)
        ssim_val = compute_ssim(rgb_gt[:v_cxt], rgb_pred[:v_cxt]).mean()
        self.log(f"val/context/ssim", ssim_val)

        # Construct comparison image.
        context_img = batch["context"]["image"][0]
        context_img_depth = vis_depth_map(visualization_dump["depth"][0]) # (v, h, w)

        d = visualization_dump["depth"][0]
        print("context depth:", d.min(), d.max(), d.mean(), (d > 0).float().mean())

        
        comparison = hcat(
            add_label(vcat(*context_img), "Context"),
            add_label(vcat(*context_img_depth), "Context Depth"),
            add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
            add_label(vcat(*rgb_pred), f"Prediction"),
            add_label(vcat(*depth_pred), f"Depth")
        )

        

        if self.encoder.cfg.estimating_pose:
            context_rot_error, context_transl_error = compute_pose_error_for_batch(pred_extrinsics_cwt[:,v_cxt-1], batch["context"]["extrinsics"][:,v_cxt-1])
            target_rot_error, target_transl_error = compute_pose_error_for_batch(pred_extrinsics_cwt[:,v_cxt:], batch["target"]["extrinsics"])

            self.log(f"val/context_angular_error", context_rot_error)
            self.log(f"val/context_transl_error", context_transl_error)
            self.log(f"val/target_angular_error", target_rot_error)
            self.log(f"val/target_transl_error", target_transl_error)


        self.logger.log_image(
            "comparison",
            [prep_image(add_border(comparison))],
            step=self.global_step,
            caption=batch["scene"],
        )

       
        # Run video validation step.
        self.render_video_interpolation(batch)

        
        if self.train_cfg.extended_visualization:
            self.render_video_wobble(batch)
            self.render_video_interpolation_exaggerated(batch)


    @rank_zero_only
    def render_video_wobble(
        self, batch: BatchedExample, save_dir: Path | None = None
    ) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t, context_extrinsics, context_intrinsics):
            origin_a = context_extrinsics[:, 0, :3, 3]
            origin_b = context_extrinsics[:, -1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            extrinsics = generate_wobble(
                context_extrinsics[:, 0],
                delta * 0.25,
                t,
            )
            intrinsics = repeat(
                context_intrinsics[:, 0],
                "b i j -> b v i j",
                v=t.shape[0],
            )
            return extrinsics, intrinsics

        save_path = save_dir / "wobble.mp4" if save_dir is not None else None
        return self.render_video_generic(
            batch, trajectory_fn, "wobble", num_frames=60, save_path=save_path
        )

   
    
    @rank_zero_only
    def render_video_interpolation(
        self, batch: BatchedExample, save_dir: Path | None = None
    ) -> None:
        def trajectory_fn(t, context_extrinsics, context_intrinsics):
            extrinsics = interpolate_extrinsics(
                context_extrinsics[0, 0],
                context_extrinsics[0, -1],
                t,
            )
            intrinsics = interpolate_intrinsics(
                context_intrinsics[0, 0],
                context_intrinsics[0, -1],
                t,
            )

            return extrinsics[None], intrinsics[None]

        save_path = save_dir / "rgb.mp4" if save_dir is not None else None
        return self.render_video_generic(
            batch, trajectory_fn, "rgb", num_frames=30, fps=10, save_path=save_path
        )

    @rank_zero_only
    def render_video_interpolation_exaggerated(
        self, batch: BatchedExample, save_dir: Path | None = None
    ) -> None:
        def trajectory_fn(t, context_extrinsics, context_intrinsics):
            origin_a = context_extrinsics[:, 0, :3, 3]
            origin_b = context_extrinsics[:, -1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            tf = generate_wobble_transformation(
                delta * 0.5,
                t,
                5,
                scale_radius_with_t=False,
            )
            extrinsics = interpolate_extrinsics(
                context_extrinsics[0, 0],
                context_extrinsics[0, -1],
                t * 5 - 2,
            )
            intrinsics = interpolate_intrinsics(
                context_intrinsics[0, 0],
                context_intrinsics[0, -1],
                t * 5 - 2,
            )
            return extrinsics @ tf, intrinsics[None]

        save_path = (
            save_dir / "interpolation_exagerrated.mp4" if save_dir is not None else None
        )
        return self.render_video_generic(
            batch,
            trajectory_fn,
            "interpolation_exagerrated",
            num_frames=300,
            smooth=False,
            loop_reverse=False,
            save_path=save_path,
        )

    @rank_zero_only
    def render_video_generic(
        self,
        batch: BatchedExample,
        trajectory_fn: TrajectoryFn,
        name: str,
        num_frames: int = 30,
        smooth: bool = True,
        loop_reverse: bool = True,
        save_path: Path | None = None,
        fps: int = 30,
    ) -> None:
        # Render probabilistic estimate of scene.

        _, _, _, h, w = batch["context"]["image"].shape
        _, v_cxt, _, _ = batch["context"]["extrinsics"].shape

       
        visualization_dump = {}
        encoder_output = self.encoder(batch["context"], self.global_step, visualization_dump=visualization_dump, target=None)
        gaussians = encoder_output['gaussians']

        if self.encoder.cfg.estimating_pose:
            pred_extrinsics = encoder_output['extrinsics']['c']
            context_extrinsics = pred_extrinsics[:, :v_cxt]
        else:
            context_extrinsics = batch["context"]["extrinsics"]

        if self.encoder.cfg.estimating_focal:
            pred_intrinsics_cwt = encoder_output['intrinsics']['c']
            context_intrinsics = pred_intrinsics_cwt[:, :v_cxt]
        else:
            context_intrinsics = batch["context"]["intrinsics"]


        t = torch.linspace(0, 1, num_frames, dtype=torch.float32, device=self.device)
        if smooth:
            t = (torch.cos(torch.pi * (t + 1)) + 1) / 2

        extrinsics, intrinsics = trajectory_fn(t, context_extrinsics, context_intrinsics)

    

        # TODO: Interpolate near and far planes?
        near = repeat(batch["context"]["near"][:, 0], "b -> b v", v=num_frames)
        far = repeat(batch["context"]["far"][:, 0], "b -> b v", v=num_frames)


        output = self.decoder.forward(
            gaussians, extrinsics, intrinsics, near, far, (h, w), "depth"
        )

        rgb_frames = output.color[0]
        depth_frames = vis_depth_map(output.depth[0])

        def _encode_video(frames: Tensor) -> np.ndarray:
            video = (frames.clip(min=0, max=1) * 255).type(torch.uint8).cpu().numpy()
            if loop_reverse:
                video = pack([video, video[::-1][1:-1]], "* c h w")[0]
            return video

        rgb_video = _encode_video(rgb_frames)
        depth_video = _encode_video(depth_frames)

        if save_path is not None:
            self._write_mp4(rgb_video, save_path, fps=fps)
            depth_path = (
                save_path.parent / "depth.mp4"
                if save_path.stem == "rgb"
                else save_path.with_name(f"{save_path.stem}_depth.mp4")
            )
            self._write_mp4(depth_video, depth_path, fps=fps)
            return

        # Write mp4 ourselves: wandb.Video + newer moviepy can pass fps=None and crash.
        rgb_path = self._write_temp_mp4(rgb_video, fps=fps)
        depth_path = self._write_temp_mp4(depth_video, fps=fps)
        visualizations = {
            f"video/{name}": wandb.Video(rgb_path, fps=fps, format="mp4"),
            f"video/{name}_depth": wandb.Video(depth_path, fps=fps, format="mp4"),
        }

        # Since the PyTorch Lightning doesn't support video logging, log to wandb directly.
        try:
            wandb.log(visualizations)
        except Exception:
            assert isinstance(self.logger, LocalLogger)
            for key, value in visualizations.items():
                dir = LOG_PATH / key
                dir.mkdir(exist_ok=True, parents=True)
                dest = dir / f"{self.global_step:0>6}.mp4"
                if hasattr(value, "_path") and value._path is not None:
                    import shutil
                    shutil.copy(value._path, dest)
                else:
                    tensor = value._prepare_video(value.data)
                    clip = mpy.ImageSequenceClip(list(tensor), fps=30)
                    clip.write_videofile(str(dest), fps=30, logger=None)

    @staticmethod
    def _write_mp4(video_tchw: np.ndarray, path: Path | str, fps: int = 30) -> str:
        """Encode (T, C, H, W) uint8 video to mp4 via OpenCV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        frames = np.transpose(video_tchw, (0, 2, 3, 1))  # T H W C
        _, h, w, c = frames.shape
        assert c == 3
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (w, h),
        )
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        return str(path)

    @staticmethod
    def _write_temp_mp4(video_tchw: np.ndarray, fps: int = 30) -> str:
        """Encode (T, C, H, W) uint8 video to a temporary mp4 via OpenCV."""
        import tempfile

        fd, path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        ModelWrapper._write_mp4(video_tchw, path, fps=fps)
        return path

    def print_preview_metrics(self, metrics: dict[str, float | Tensor], methods: list[str] | None = None, overlap_tag: str | None = None) -> None:
        if self.running_metrics is None:
            self.running_metrics = metrics
            self.running_metric_steps = 1
            self.all_metrics = {k: [v.cpu().item()] for k, v in metrics.items()}
        else:
            s = self.running_metric_steps
            self.running_metrics = {
                k: ((s * v) + metrics[k]) / (s + 1)
                for k, v in self.running_metrics.items()
            }
            self.running_metric_steps += 1

            for k, v in metrics.items():
                self.all_metrics[k].append(v.cpu().item())

        if overlap_tag is not None:
            if self.running_metrics_sub is None:
                self.running_metrics_sub = {overlap_tag: metrics}
                self.running_metric_steps_sub = {overlap_tag: 1}
                self.all_metrics_sub = {overlap_tag: {k: [v.cpu().item()] for k, v in metrics.items()}}
            elif overlap_tag not in self.running_metrics_sub:
                self.running_metrics_sub[overlap_tag] = metrics
                self.running_metric_steps_sub[overlap_tag] = 1
                self.all_metrics_sub[overlap_tag] = {k: [v.cpu().item()] for k, v in metrics.items()}
            else:
                s = self.running_metric_steps_sub[overlap_tag]
                self.running_metrics_sub[overlap_tag] = {k: ((s * v) + metrics[k]) / (s + 1)
                                                         for k, v in self.running_metrics_sub[overlap_tag].items()}
                self.running_metric_steps_sub[overlap_tag] += 1

                for k, v in metrics.items():
                    self.all_metrics_sub[overlap_tag][k].append(v.cpu().item())

      
        metric_list = list(metrics.keys())

        def print_metrics(running_metric, methods=None):
            table = []
            if methods is None:
                methods = ['ours']

            for method in methods:
                row = [
                    f"{running_metric[f'{metric}']:.3f}"
                    for metric in metric_list
                ]
                table.append((method, *row))

            headers = ["Method"] + metric_list
            table = tabulate(table, headers)
            print(table)

        print("All Pairs:")
        print_metrics(self.running_metrics, methods)
        if overlap_tag is not None:
            for k, v in self.running_metrics_sub.items():
                print(f"Overlap: {k}")
                print_metrics(v, methods)

    
       
    def freeze_params(self, freeze_keywords=None, unfreeze_keywords=None):
        freeze_keywords = freeze_keywords or []
        unfreeze_keywords = unfreeze_keywords or []

        for name, param in self.named_parameters():
            if unfreeze_keywords:
                if any(kw in name for kw in unfreeze_keywords):
                    param.requires_grad = True
                    print(f"Unfreezing: {name}")
                else:
                    param.requires_grad = False
            elif freeze_keywords:
                if any(kw in name for kw in freeze_keywords):
                    param.requires_grad = False
                    print(f"Freezing: {name}")

    def configure_optimizers(self):
        new_params, new_param_names = [], []
        appearance_params, appearance_param_names = [], []
        pretrained_params, pretrained_param_names = [], []

        # VGGT uses backbone.cfg.pretrained; Croco/nas3r-m uses encoder.cfg.pretrained_weights.
        backbone_pretrained = bool(
            getattr(self.encoder.backbone.cfg, "pretrained", False)
        )
        encoder_pretrained = bool(
            getattr(self.encoder.cfg, "pretrained_weights", "")
        )
        use_pretrained_grouping = backbone_pretrained or encoder_pretrained

        if not use_pretrained_grouping:
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                new_params.append(param)
                new_param_names.append(name)
        else:
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue

                if "vdam" in name or "appearance_embedding" in name:
                    appearance_params.append(param)
                    appearance_param_names.append(name)
                # Heads that are always treated as new
                elif any(
                    x in name
                    for x in [
                        "gaussian_param_head",
                        "intrinsic_encoder",
                        "pose_head",
                    ]
                ):
                    new_params.append(param)
                    new_param_names.append(name)
                    # print(name)

                # Camera head logic
                elif "camera_head" in name:
                    if self.train_cfg.pretrain_camera_head:
                        pretrained_params.append(param)
                        pretrained_param_names.append(name)
                    else:
                        new_params.append(param)
                        new_param_names.append(name)
                else:
                    pretrained_params.append(param)
                    pretrained_param_names.append(name)

        param_dicts = [
            {
                "params": appearance_params,
                "lr": self.optimizer_cfg.lr * self.optimizer_cfg.appearance_lr_multiplier,
            },
            {
                "params": new_params,
                "lr": self.optimizer_cfg.lr,
             },
            {
                "params": pretrained_params,
                "lr": self.optimizer_cfg.lr * self.optimizer_cfg.backbone_lr_multiplier,
            },
        ]
        param_dicts = [group for group in param_dicts if group["params"]]
        optimizer = torch.optim.AdamW(param_dicts, lr=self.optimizer_cfg.lr, weight_decay=0.05, betas=(0.9, 0.95))
        warm_up_steps = self.optimizer_cfg.warm_up_steps
        warm_up = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            1 / warm_up_steps,
            1,
            total_iters=warm_up_steps,
        )


        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=get_cfg()["trainer"]["max_steps"], eta_min=self.optimizer_cfg.lr * self.optimizer_cfg.min_lr_multiplier)
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warm_up, lr_scheduler], milestones=[warm_up_steps])

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure, **kwargs):
        # Perform the backward pass
        optimizer_closure()

        nan_detected = False
        large_detected = False
        
        max_grad_norm = 20 if 'vggt' in self.encoder.backbone.cfg.name else 5   # Define the maximum norm threshold
        max_grad_value = 0  

        # Check for NaN gradients
        for name, param in self.named_parameters():

            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    self.log("nan_gradient_detected", True, on_step=True, on_epoch=False)
                    print(f"Skipping update due to NaN gradient")
                    nan_detected = True
                    break

                param_max_grad = param.grad.abs().max().item()
                if param_max_grad > max_grad_value:
                    max_grad_value = param_max_grad

                if param.grad.abs().max() > max_grad_norm:  
                    self.log(f"large_gradient_detected in {name}", param.grad.abs().max().item(), on_step=True, on_epoch=False)
                    print(f"large gradient in {name}")
                    large_detected = True
                    break
        
        self.log("max_gradient", max_grad_value, on_step=True, on_epoch=False)

        if nan_detected or large_detected:
            optimizer.zero_grad()  # Clear gradients if skipping the step
        else:
            # Clip gradients to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.parameters(), 0.5)
            optimizer.step()
            optimizer.zero_grad()

