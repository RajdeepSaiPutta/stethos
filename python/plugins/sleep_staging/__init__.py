"""Sleep staging plugin (package entry point)."""

from plugins.sleep_staging.model import (
    NUM_STAGES,
    STAGE_INDEX,
    STAGE_NAMES,
    SleepStagingModel,
)

__all__ = ["SleepStagingModel", "STAGE_NAMES", "STAGE_INDEX", "NUM_STAGES"]
