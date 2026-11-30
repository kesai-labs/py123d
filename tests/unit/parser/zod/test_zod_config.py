import hydra
from hydra import compose, initialize_config_module


def _compose(*overrides):
    with initialize_config_module(config_module="py123d.script.config.conversion", version_base=None):
        return compose(config_name="default_conversion", overrides=list(overrides))


def test_the_zod_configs_select_the_version_and_the_kedec_codec():
    cfg = _compose("dataset=zod-mini", "codec=kedec", "dataset_paths.zod_data_root=/data/zod")
    assert cfg.dataset.parser._target_ == "py123d.parser.zod.zod_parser.ZodParser"
    assert cfg.dataset.parser.version == "mini" and cfg.dataset.parser.zod_data_root == "/data/zod"
    assert list(cfg.dataset.parser.splits) == ["zod_train", "zod_val"]
    assert not cfg.dataset.parser.include_scans_after_keyframe
    lwc = hydra.utils.instantiate(cfg.dataset.log_writer_config)
    assert lwc.lidar_store_option == "binary" and lwc.lidar_codec == "kedec"
    assert not lwc.infer_ego_dynamics and not lwc.infer_box_dynamics
    assert cfg.dataset.log_writer.sync_config.reference_column == "lidar.lidar_merged.timestamp_us"

    full = _compose("dataset=zod")
    assert full.dataset.parser.version == "full" and full.dataset.log_writer_config.lidar_store_option == "path"
