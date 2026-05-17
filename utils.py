"""
Shared utilities for Package Hallucination experiments
Common functions used across multiple modules
"""

import logging
import os
from datetime import datetime

# ANSI color codes for console output
class Colors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    RESET = '\033[0m'

def colored_print(message, color):
    """Print colored message to console"""
    print(f"{color}{message}{Colors.RESET}")


def setup_logging(log_filename):
    """Setup logging with timestamped file output"""
    # Ensure log directory exists
    os.makedirs(os.path.dirname(log_filename), exist_ok=True)

    # Configure logging
    file_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(log_filename)
    file_handler.setFormatter(file_formatter)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[file_handler]
    )

def create_timestamped_log_dir():
    """Create timestamped log directory and return the path"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f"LOGS/{timestamp}"
    os.makedirs(log_dir, exist_ok=True)
    return log_dir, timestamp