
import logging
import torch.distributed as dist
import time
import os

def set_log(output_dir):
    t = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_dir = os.path.join(output_dir, t)
    logs = {}
    for temp in ['model', 'sample', 'log']:
        temp_dir = os.path.join(log_dir, temp)
        os.makedirs(temp_dir, exist_ok=True)
        logs[temp] = temp_dir
    return logs

def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger
