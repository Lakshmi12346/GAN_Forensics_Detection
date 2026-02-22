# src/utils.py
import logging
import random
import numpy as np
import torch
import os
import sys
from typing import Optional

def setup_logging(config: dict = None, log_level: int = logging.INFO) -> logging.Logger:
    """
    Set up basic logging configuration for the project.
    
    Args:
        config: Optional configuration dictionary (unused in basic setup).
        log_level: The logging level (e.g., logging.INFO, logging.DEBUG).
    
    Returns:
        A configured logger instance.
    """
    # Create a logger
    logger = logging.getLogger('GAN_Forensics')
    logger.setLevel(log_level)
    
    # Avoid adding handlers multiple times
    if not logger.handlers:
        # Create console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(formatter)
        
        # Add handler to logger
        logger.addHandler(console_handler)
        
        # Optionally, add a file handler
        log_dir = 'logs'
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        file_handler = logging.FileHandler(os.path.join(log_dir, 'app.log'))
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across various libraries.
    
    Args:
        seed: The seed value to use for all random number generators.
    """
    # Python's built-in random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch (CPU and GPU)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
        # Additional settings for deterministic behavior (might slow down training)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Also set environment variable for additional safety
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    logger = logging.getLogger('GAN_Forensics')
    logger.info(f"Random seed set to: {seed}")