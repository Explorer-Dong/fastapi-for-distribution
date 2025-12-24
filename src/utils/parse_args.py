import argparse


def parse_args() -> argparse.Namespace:
    """parse args

    Returns:
        argparse.Namespace: configurable args
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--t2v_ckpt_dir",
        type=str,
        default="/data/models/text-or-image-to-video-models/Wan2.2-T2V-A14B",
    )
    parser.add_argument(
        "--t2v_lora_dir",
        type=str,
        default="/data/models/text-or-image-to-video-models/Wan2.2-Lightning/Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0",
    )
    parser.add_argument(
        "--i2v_ckpt_dir",
        type=str,
        default="/data/models/text-or-image-to-video-models/Wan2.2-I2V-A14B",
    )
    parser.add_argument(
        "--i2v_lora_dir",
        type=str,
        default="/data/models/text-or-image-to-video-models/Wan2.2-Lightning/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1",
    )
    parser.add_argument(
        "--save_dir", type=str, default="/codespace/text-or-image-to-video-model/generate_results"
    )
    parser.add_argument("--use_sp", action="store_true")
    parser.add_argument("--t5_fsdp", action="store_true")
    parser.add_argument("--dit_fsdp", action="store_true")
    parser.add_argument("--t5_cpu", action="store_true")
    parser.add_argument("--convert_model_dtype", action="store_true", help="Works without FSDP.")
    parser.add_argument("--sample_steps", type=int, default=4)
    return parser.parse_args()
