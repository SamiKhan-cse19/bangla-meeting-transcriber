"""
Input/Output utilities for file handling.
"""
import json
import pickle
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


def load_json(filepath: str) -> Dict:
    """
    Load JSON file.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Parsed JSON as dictionary
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Any, filepath: str, indent: int = 2):
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        filepath: Path to output file
        indent: Indentation level
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    
    logger.info(f"Saved JSON to {filepath}")


def load_yaml(filepath: str) -> Dict:
    """
    Load YAML file.
    
    Args:
        filepath: Path to YAML file
        
    Returns:
        Parsed YAML as dictionary
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_yaml(data: Dict, filepath: str):
    """
    Save data to YAML file.
    
    Args:
        data: Data to save
        filepath: Path to output file
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False)
    
    logger.info(f"Saved YAML to {filepath}")


def load_pickle(filepath: str) -> Any:
    """
    Load pickled object.
    
    Args:
        filepath: Path to pickle file
        
    Returns:
        Unpickled object
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def save_pickle(data: Any, filepath: str):
    """
    Save object to pickle file.
    
    Args:
        data: Object to pickle
        filepath: Path to output file
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    
    logger.info(f"Saved pickle to {filepath}")


def load_text(filepath: str) -> str:
    """
    Load text file.
    
    Args:
        filepath: Path to text file
        
    Returns:
        File contents as string
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()


def save_text(text: str, filepath: str):
    """
    Save text to file.
    
    Args:
        text: Text to save
        filepath: Path to output file
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(text)
    
    logger.info(f"Saved text to {filepath}")


def ensure_directory(dirpath: str) -> Path:
    """
    Ensure directory exists, create if not.
    
    Args:
        dirpath: Directory path
        
    Returns:
        Path object
    """
    path = Path(dirpath)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_files(directory: str, pattern: str = "*") -> List[Path]:
    """
    List files in directory matching pattern.
    
    Args:
        directory: Directory to search
        pattern: Glob pattern (e.g., "*.mp3")
        
    Returns:
        List of Path objects
    """
    path = Path(directory)
    if not path.exists():
        return []
    
    return sorted(path.glob(pattern))


def get_file_size(filepath: str) -> int:
    """
    Get file size in bytes.
    
    Args:
        filepath: Path to file
        
    Returns:
        File size in bytes
    """
    return Path(filepath).stat().st_size


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable form.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted string like "1.5 MB"
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def safe_filename(name: str) -> str:
    """
    Convert string to safe filename.
    
    Args:
        name: Original name
        
    Returns:
        Safe filename
    """
    # Remove invalid characters
    safe = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_'))
    # Replace spaces with underscores
    safe = safe.replace(' ', '_')
    # Remove consecutive underscores
    while '__' in safe:
        safe = safe.replace('__', '_')
    return safe.strip('_')


def backup_file(filepath: str, backup_dir: Optional[str] = None) -> Path:
    """
    Create backup of file.
    
    Args:
        filepath: File to backup
        backup_dir: Directory for backup (default: same dir with .bak)
        
    Returns:
        Path to backup file
    """
    source = Path(filepath)
    
    if not source.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    if backup_dir:
        backup_path = Path(backup_dir) / source.name
        backup_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        backup_path = source.with_suffix(source.suffix + '.bak')
    
    import shutil
    shutil.copy2(source, backup_path)
    
    logger.info(f"Created backup: {backup_path}")
    return backup_path


def merge_configs(*configs: Dict) -> Dict:
    """
    Merge multiple configuration dictionaries.
    Later configs override earlier ones.
    
    Args:
        *configs: Configuration dictionaries to merge
        
    Returns:
        Merged configuration
    """
    result = {}
    
    for config in configs:
        for key, value in config.items():
            if isinstance(value, dict) and key in result and isinstance(result[key], dict):
                # Recursively merge nested dicts
                result[key] = merge_configs(result[key], value)
            else:
                result[key] = value
    
    return result


def read_lines(filepath: str, strip: bool = True) -> List[str]:
    """
    Read file as list of lines.
    
    Args:
        filepath: Path to file
        strip: Whether to strip whitespace
        
    Returns:
        List of lines
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    if strip:
        lines = [line.strip() for line in lines]
    
    return lines


def write_lines(lines: List[str], filepath: str):
    """
    Write list of lines to file.
    
    Args:
        lines: Lines to write
        filepath: Path to output file
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line + '\n')
    
    logger.info(f"Wrote {len(lines)} lines to {filepath}")
