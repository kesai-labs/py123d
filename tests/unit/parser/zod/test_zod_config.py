import hydra
import pytest
from hydra import compose, initialize_config_module


def _compose(*overrides):
    with initialize_config_module(config_module="py123d.script.config.conversion", version_base=None):
        return compose(config_name="default_conversion", overrides=list(overrides))


@pytest.mark.parametrize(
    "dataset, version, splits",
    [
        ("zod", "full", ["zod_train", "zod_val"]),
        ("zod-mini", "mini", ["zod_train", "zod_val"]),
        ("zod-sequences", "full", ["zod-sequences_train", "zod-sequences_val"]),
        ("zod-sequences-mini", "mini", ["zod-sequences_train", "zod-sequences_val"]),
        ("zod-drives", "full", ["zod-drives_train", "zod-drives_val"]),
        ("zod-drives-mini", "mini", ["zod-drives_train", "zod-drives_val"]),
    ],
)
def test_the_zod_configs_select_the_subset_version_and_the_kedec_codec(dataset, version, splits):
    cfg = _compose(f"dataset={dataset}", "codec=kedec", "dataset_paths.zod_data_root=/data/zod")
    parser = cfg.dataset.parser
    assert parser._target_ == "py123d.parser.zod.zod_parser.ZodParser"
    assert parser.version == version and list(parser.splits) == splits and parser.zod_data_root == "/data/zod"
    assert parser.camera_anonymization == "blur" and not parser.include_scans_after_keyframe
    lwc = hydra.utils.instantiate(cfg.dataset.log_writer_config)
    assert lwc.lidar_store_option == "binary" and lwc.lidar_codec == "kedec"
    assert lwc.radar_codec == "kedec" and lwc.camera_store_option == "av1"
    assert not lwc.infer_ego_dynamics and not lwc.infer_box_dynamics
    assert cfg.dataset.log_writer.sync_config.reference_column == "lidar.lidar_merged.timestamp_us"

    plain = _compose(f"dataset={dataset}")
    plain_lwc = plain.dataset.log_writer_config
    # Without a codec: raw scans by path, the original JPEGs inline (the annotation maps are written in memory).
    assert plain_lwc.lidar_store_option == "path" and plain_lwc.camera_store_option == "jpeg_binary"
