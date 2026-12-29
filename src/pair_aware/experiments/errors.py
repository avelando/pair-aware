EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_GPU = 3
EXIT_STALE = 4
EXIT_SIGNAL = 128


class CampaignError(Exception):
    exit_code = EXIT_USAGE


class ConfigError(CampaignError):
    pass


class PreflightError(CampaignError):
    pass


class GpuError(CampaignError):
    exit_code = EXIT_GPU


class StaleRunError(CampaignError):
    exit_code = EXIT_STALE
