"""A very small randomly-initialised RT-DETR, so the whole training pipeline can be tested offline."""

from transformers import RTDetrConfig, RTDetrForObjectDetection, RTDetrResNetConfig


def tiny_config(num_labels: int = 80) -> RTDetrConfig:
    backbone = RTDetrResNetConfig(
        embedding_size=16,
        hidden_sizes=[16, 32, 64, 128],
        depths=[1, 1, 1, 1],
        layer_type="basic",
        out_features=["stage2", "stage3", "stage4"],
    )
    return RTDetrConfig(
        backbone_config=backbone,
        use_timm_backbone=False,
        use_pretrained_backbone=False,
        encoder_in_channels=[32, 64, 128],
        feat_strides=[8, 16, 32],
        encoder_hidden_dim=32,
        encoder_layers=1,
        encoder_ffn_dim=64,
        encoder_attention_heads=2,
        d_model=32,
        decoder_in_channels=[32, 32, 32],
        decoder_layers=2,
        decoder_ffn_dim=64,
        decoder_attention_heads=2,
        decoder_n_points=2,
        num_queries=20,
        num_labels=num_labels,
        num_denoising=0,
        anchor_image_size=None,
    )


def make_tiny(num_labels: int = 80) -> RTDetrForObjectDetection:
    return RTDetrForObjectDetection(tiny_config(num_labels))
