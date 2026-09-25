# CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=aesplat/pretrained/re10k \
#     wandb.mode=online wandb.name=re10k \
#     hydra.run.dir=outputs/re10k \
#     data_loader.train.batch_size=10


CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=aesplat/pretrained/re10k mode=test wandb.name=re10k \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=assets/evaluation_index_re10k.json \
    checkpointing.load=/media/lzy/Datasets/test/AESplat/checkpoints/AESplat_RE10K.ckpt \
    test.save_image=false test.save_video=false test.save_glb=false test.align_pose=false train.extended_visualization=false

# CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=aesplat/pretrained/acid mode=test wandb.name=acid \
#     dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
#     dataset.re10k.view_sampler.index_path=assets/evaluation_index_acid.json \
#     checkpointing.load=/media/lzy/Datasets/test/AESplat/checkpoints/AESplat_ACID.ckpt \
#     test.save_image=false test.save_video=false test.save_glb=false test.align_pose=false train.extended_visualization=false



