"""Export 123D logs as NCore V4 sequences (the input of NuRec and AlpaSim).

Example::

    py123d-export-ncore log_dir=/data/123D/logs/physical-ai-av_val/00622e45-2222-4e42-8eea-133319c9bd38 \\
        output_dir=/data/ncore config.start_s=5 config.duration_s=10 config.cameras=[ftcam_f0,ftcam_l0,ftcam_r0] \\
        config.lidars=[lidar_top] config.lidar_compensated_to=point_time

See :mod:`py123d.exporter.ncore.ncore_exporter` and docs/notes/ncore_export.rst.
"""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from py123d.exporter.ncore.ncore_exporter import export_log_to_ncore
from py123d.script.builders.logging_builder import build_logger

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/export_ncore"
CONFIG_NAME = "default_export_ncore"


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """Export one 123D log (or a time window of it) as an NCore V4 sequence."""
    build_logger(cfg)
    sequence_json = export_log_to_ncore(Path(cfg.log_dir), Path(cfg.output_dir), hydra.utils.instantiate(cfg.config))
    logger.info(f"NCore sequence: {sequence_json}")


if __name__ == "__main__":
    main()
