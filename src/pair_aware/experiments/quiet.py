from huggingface_hub.utils import disable_progress_bars
from transformers.utils import logging


def quiet_libraries() -> None:
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    disable_progress_bars()
