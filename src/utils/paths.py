"""
Path utilities for the project
Uses pyprojroot - the standard library used by data scientists for project root detection

This is the professional approach used in data science teams:
- pyprojroot is specifically designed for this purpose
- Used by major data science projects and teams
- More reliable than manual path traversal
"""
from pathlib import Path
from typing import Optional

try:
    import pyprojroot
    PYPROJROOT_AVAILABLE = True
except ImportError:
    PYPROJROOT_AVAILABLE = False
    import warnings
    warnings.warn(
        "pyprojroot not installed. Install it with: pip install pyprojroot\n"
        "Falling back to manual root detection.",
        UserWarning
    )


def get_project_root() -> Path:
    """
    Get project root using pyprojroot (standard in data science)
    
    This is what data scientists senior use - pyprojroot is the industry standard
    for finding project roots in data science projects.
    
    Returns:
        Path to project root
    """
    if PYPROJROOT_AVAILABLE:
        # Use pyprojroot - the professional standard
        return Path(pyprojroot.here())
    else:
        # Fallback: manual detection (same logic as before)
        return _find_project_root_manual()


def _find_project_root_manual(start_path: Optional[Path] = None, marker: str = 'requirements.txt') -> Path:
    """
    Fallback manual project root detection
    Only used if pyprojroot is not available
    """
    if start_path is None:
        start_path = Path.cwd()
    
    current = Path(start_path).resolve()
    
    # Look for marker file going up the directory tree
    for parent in [current] + list(current.parents):
        marker_path = parent / marker
        if marker_path.exists() and marker_path.is_file():
            return parent
    
    # Fallback: if we're in src/, go up one level
    if current.name == 'src' and current.parent.exists():
        return current.parent
    
    # Last resort: current working directory
    return Path.cwd()


def get_data_path(filename: str = 'CABA_INTERPOLATED.csv') -> Path:
    """
    Get path to data file
    
    Args:
        filename: Name of data file
        
    Returns:
        Path to data file
    """
    return get_project_root() / 'data' / filename


def get_results_path(model_name: str = '', filename: str = '') -> Path:
    """
    Get path to results directory or file
    
    Args:
        model_name: Name of model subdirectory (e.g., 'lstm', 'prophet')
        filename: Name of result file (optional)
        
    Returns:
        Path to results directory or file
    """
    root = get_project_root() / 'results'
    if model_name:
        root = root / model_name
    if filename:
        return root / filename
    return root


def get_saved_models_path(model_name: str = '', filename: str = '') -> Path:
    """
    Get path to saved models directory or file
    
    Args:
        model_name: Name of model subdirectory (optional)
        filename: Name of model file (optional)
        
    Returns:
        Path to saved models directory or file
    """
    root = get_project_root() / 'saved_models'
    if model_name:
        root = root / model_name
    if filename:
        return root / filename
    return root

