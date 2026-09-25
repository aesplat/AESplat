from typing import Optional

from .encoder import Encoder
from .visualization.encoder_visualizer import EncoderVisualizer
from .encoder_aesplat import EncoderAESplatCfg, EncoderAESplat
from .encoder_nas3rm import EncoderNAS3RM, EncoderNAS3RMCfg
from .encoder_nas3r_mv import EncoderNAS3RMV, EncoderNAS3RMVCfg

ENCODERS = {
    "aesplat": (EncoderAESplat, None),
    "nas3r-m": (EncoderNAS3RM, None),
    "nas3r-mv": (EncoderNAS3RMV, None),
}

EncoderCfg = EncoderAESplatCfg | EncoderNAS3RMCfg | EncoderNAS3RMVCfg


def get_encoder(cfg: EncoderCfg) -> tuple[Encoder, Optional[EncoderVisualizer]]:
    encoder, visualizer = ENCODERS[cfg.name]
    encoder = encoder(cfg)
    if visualizer is not None:
        visualizer = visualizer(cfg.visualizer, encoder)
    return encoder, visualizer
