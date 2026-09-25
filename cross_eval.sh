# CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=aesplat/random/re10k mode=test wandb.name=color-random-40 \
#     dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
#     dataset.re10k.view_sampler.index_path=assets/evaluation_index_re10k.json \
#     checkpointing.load=/media/lzy/Datasets/checkpoints/epoch_60-step_400000.ckpt \
#     test.save_image=false test.align_pose=false

# python -m src.main +experiment=aesplat/pretrained/acid mode=test wandb.name=acid \
#   dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
#   dataset.re10k.view_sampler.index_path=assets/evaluation_index_acid.json \
#   checkpointing.load=outputs/re10k/checkpoints/epoch_60-step_400000.ckpt \
#   test.save_image=false test.align_pose=false

# python -m src.main +experiment=aesplat/pretrained/dtu mode=test wandb.name=dtu \
#   dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
#   dataset.re10k.view_sampler.index_path=assets/evaluation_index_dtu.json \
#   checkpointing.load=outputs0/re10k/checkpoints/epoch_60-step_400000.ckpt \
#   test.save_image=false test.align_pose=false

# python -m src.main +experiment=aesplat/pretrained/scannetpp mode=test wandb.name=scannetpp \
#   dataset/view_sampler@dataset.scannetpp.view_sampler=evaluation \
#   dataset.scannetpp.view_sampler.index_path=assets/evaluation_index_scannetpp.json \
#   checkpointing.load=outputs0/re10k/checkpoints/epoch_60-step_400000.ckpt \
#   test.save_image=true test.align_pose=false

# python -m src.main +experiment=aesplat/pretrained/dl3dv mode=test wandb.name=dl3dv \
#   dataset/view_sampler@dataset.dl3dv.view_sampler=evaluation \
#   dataset.dl3dv.view_sampler.index_path=assets/evaluation_index_dl3dv.json \
#   checkpointing.load=outputs0/re10k/checkpoints/epoch_60-step_400000.ckpt \
#   test.save_image=true test.align_pose=false

# python -m src.main +experiment=aesplat/pretrained/acid mode=test wandb.name=acid \
#   dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
#   dataset.re10k.view_sampler.index_path=assets/evaluation_index_acid.json \
#   checkpointing.load=outputs0/re10k/checkpoints/epoch_60-step_400000.ckpt \
#   test.save_image=true test.align_pose=false

# python -m src.main +experiment=aesplat/pretrained/re10k mode=test wandb.name=re10k \
#   dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
#   dataset.re10k.view_sampler.index_path=assets/evaluation_index_re10k.json \
#   checkpointing.load=outputs0/re10k/checkpoints/epoch_60-step_400000.ckpt \
#   test.save_image=false test.align_pose=false

python -m src.main +experiment=aesplat/pretrained/dl3dv mode=test wandb.name=dl3dv \
  dataset/view_sampler@dataset.dl3dv.view_sampler=evaluation \
  dataset.dl3dv.view_sampler.index_path=assets/evaluation_index_dl3dv.json \
  checkpointing.load=outputs0/re10k/checkpoints/epoch_60-step_400000.ckpt \
  test.save_image=true test.align_pose=false