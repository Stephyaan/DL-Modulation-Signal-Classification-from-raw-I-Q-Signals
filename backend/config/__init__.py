"""
Unified configuration for modulation classification pipeline.

This package contains centralized configuration for:
- Label mappings (LABEL_TO_IDX, IDX_TO_LABEL)
- Preprocessing parameters (window size, normalization, etc.)

All training and inference code should import from these modules
to ensure consistency across the pipeline.
"""

from .label_config import (
    MODULATION_CLASSES,
    NUM_CLASSES,
    LABEL_TO_IDX,
    IDX_TO_LABEL,
    get_label_to_idx,
    get_idx_to_label,
    get_class_names,
    verify_mappings
)

from .preprocessing_config import (
    TARGET_LENGTH,
    WINDOW_OVERLAP,
    NORMALIZATION_METHOD,
    DATA_TYPE,
    CHANNEL_ORDER,
    INPUT_SHAPE,
    get_preprocessing_config,
    verify_preprocessing_config
)

__all__ = [
    'MODULATION_CLASSES',
    'NUM_CLASSES',
    'LABEL_TO_IDX',
    'IDX_TO_LABEL',
    'get_label_to_idx',
    'get_idx_to_label',
    'get_class_names',
    'verify_mappings',
    'TARGET_LENGTH',
    'WINDOW_OVERLAP',
    'NORMALIZATION_METHOD',
    'DATA_TYPE',
    'CHANNEL_ORDER',
    'INPUT_SHAPE',
    'get_preprocessing_config',
    'verify_preprocessing_config'
]
