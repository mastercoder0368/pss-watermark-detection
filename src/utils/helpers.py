"""
Helper utilities for PSS Watermark Detection.

Provides common functions for:
- Reproducibility (seed setting)
- Logging configuration
- Configuration file handling
- Results I/O
- Device management
- Timing and profiling
"""

import logging
import os
import random
import time
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from functools import wraps
from contextlib import contextmanager

import numpy as np
import yaml

logger = logging.getLogger(__name__)


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Sets seeds for:
    - Python's random module
    - NumPy
    - PyTorch (if available)
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    
    logger.debug(f"Set random seed to {seed}")


# =============================================================================
# Logging
# =============================================================================

def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    format_str: Optional[str] = None
) -> None:
    """
    Configure logging for the project.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to log file (optional)
        format_str: Custom format string (optional)
    """
    if format_str is None:
        format_str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Convert string level to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    
    # Configure root logger
    handlers = [logging.StreamHandler()]
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=numeric_level,
        format=format_str,
        handlers=handlers,
        force=True
    )
    
    logger.info(f"Logging configured: level={level}, file={log_file}")


# =============================================================================
# Configuration
# =============================================================================

def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {config_path}")
    return config


def save_config(config: Dict[str, Any], output_path: Union[str, Path]) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        output_path: Output file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Saved config to {output_path}")


# =============================================================================
# Results I/O
# =============================================================================

def save_results(
    results: Union[Dict, List],
    output_path: Union[str, Path],
    format: str = "auto"
) -> None:
    """
    Save results to file.
    
    Supports JSON, YAML, and NumPy formats.
    
    Args:
        results: Results to save
        output_path: Output file path
        format: Output format (auto, json, yaml, npy)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Auto-detect format from extension
    if format == "auto":
        suffix = output_path.suffix.lower()
        format_map = {
            ".json": "json",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".npy": "npy",
            ".npz": "npz",
        }
        format = format_map.get(suffix, "json")
    
    # Convert numpy types for serialization
    def convert_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(v) for v in obj]
        return obj
    
    if format == "json":
        with open(output_path, "w") as f:
            json.dump(convert_types(results), f, indent=2)
    elif format == "yaml":
        with open(output_path, "w") as f:
            yaml.dump(convert_types(results), f, default_flow_style=False)
    elif format == "npy":
        np.save(output_path, results)
    elif format == "npz":
        np.savez(output_path, **results)
    else:
        raise ValueError(f"Unknown format: {format}")
    
    logger.info(f"Saved results to {output_path}")


def load_results(
    input_path: Union[str, Path],
    format: str = "auto"
) -> Union[Dict, List, np.ndarray]:
    """
    Load results from file.
    
    Args:
        input_path: Input file path
        format: File format (auto, json, yaml, npy, npz)
        
    Returns:
        Loaded results
    """
    input_path = Path(input_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Results file not found: {input_path}")
    
    # Auto-detect format
    if format == "auto":
        suffix = input_path.suffix.lower()
        format_map = {
            ".json": "json",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".npy": "npy",
            ".npz": "npz",
        }
        format = format_map.get(suffix, "json")
    
    if format == "json":
        with open(input_path, "r") as f:
            return json.load(f)
    elif format == "yaml":
        with open(input_path, "r") as f:
            return yaml.safe_load(f)
    elif format == "npy":
        return np.load(input_path, allow_pickle=True)
    elif format == "npz":
        return dict(np.load(input_path, allow_pickle=True))
    else:
        raise ValueError(f"Unknown format: {format}")


# =============================================================================
# Device Management
# =============================================================================

def get_device(prefer_gpu: bool = True) -> str:
    """
    Get available compute device.
    
    Args:
        prefer_gpu: Whether to prefer GPU if available
        
    Returns:
        Device string ('cuda' or 'cpu')
    """
    if prefer_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
    return "cpu"


def get_gpu_memory() -> Optional[Dict[str, float]]:
    """
    Get GPU memory usage.
    
    Returns:
        Dict with total, used, free memory in GB, or None if no GPU
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        allocated = torch.cuda.memory_allocated(0) / 1e9
        cached = torch.cuda.memory_reserved(0) / 1e9
        
        return {
            "total_gb": total,
            "allocated_gb": allocated,
            "cached_gb": cached,
            "free_gb": total - cached,
        }
    except ImportError:
        return None


# =============================================================================
# Timing and Profiling
# =============================================================================

@contextmanager
def timer(name: str = "Operation", log: bool = True):
    """
    Context manager for timing code blocks.
    
    Args:
        name: Name of the operation
        log: Whether to log the timing
        
    Yields:
        Dict with timing info (populated after context exits)
        
    Example:
        >>> with timer("Training") as t:
        ...     model.fit(X, y)
        >>> print(f"Took {t['elapsed']:.2f} seconds")
    """
    result = {}
    start = time.time()
    
    try:
        yield result
    finally:
        elapsed = time.time() - start
        result["elapsed"] = elapsed
        result["name"] = name
        
        if log:
            logger.info(f"{name} took {elapsed:.2f} seconds")


def timed(func):
    """
    Decorator for timing function execution.
    
    Example:
        >>> @timed
        ... def slow_function():
        ...     time.sleep(1)
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"{func.__name__} took {elapsed:.2f} seconds")
        return result
    return wrapper


# =============================================================================
# File System
# =============================================================================

def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if necessary.
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# =============================================================================
# Dictionary Utilities
# =============================================================================

def flatten_dict(
    d: Dict[str, Any],
    parent_key: str = "",
    sep: str = "."
) -> Dict[str, Any]:
    """
    Flatten a nested dictionary.
    
    Args:
        d: Dictionary to flatten
        parent_key: Prefix for keys
        sep: Separator between levels
        
    Returns:
        Flattened dictionary
        
    Example:
        >>> flatten_dict({"a": {"b": 1, "c": 2}})
        {'a.b': 1, 'a.c': 2}
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def unflatten_dict(
    d: Dict[str, Any],
    sep: str = "."
) -> Dict[str, Any]:
    """
    Unflatten a flattened dictionary.
    
    Args:
        d: Flattened dictionary
        sep: Separator between levels
        
    Returns:
        Nested dictionary
        
    Example:
        >>> unflatten_dict({'a.b': 1, 'a.c': 2})
        {'a': {'b': 1, 'c': 2}}
    """
    result = {}
    for key, value in d.items():
        parts = key.split(sep)
        current = result
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        current[parts[-1]] = value
    return result