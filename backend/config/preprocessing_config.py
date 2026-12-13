"""
Unified preprocessing configuration.
Ensures identical preprocessing during training and inference.

This is the SINGLE SOURCE OF TRUTH for all preprocessing parameters.
"""

# Window size for signal processing (samples)
TARGET_LENGTH = 128

# Overlap ratio between consecutive windows (0.0 to 1.0)
WINDOW_OVERLAP = 0.5

# Normalization method: 'max_abs' or 'std'
NORMALIZATION_METHOD = 'max_abs'

# Data type for processed signals
DATA_TYPE = 'float32'

# Channel ordering for CNN input: 'channels_first' or 'channels_last'
# channels_first: (batch, 2, length) - IQ as channels
# channels_last: (batch, length, 2) - IQ as features
CHANNEL_ORDER = 'channels_first'

# Expected input shape for CNN
INPUT_SHAPE = (2, TARGET_LENGTH)  # (channels, length)


def get_preprocessing_config():
    """Get all preprocessing parameters as a dictionary."""
    return {
        'target_length': TARGET_LENGTH,
        'window_overlap': WINDOW_OVERLAP,
        'normalization_method': NORMALIZATION_METHOD,
        'data_type': DATA_TYPE,
        'channel_order': CHANNEL_ORDER,
        'input_shape': INPUT_SHAPE
    }


def verify_preprocessing_config():
    """Verify preprocessing configuration is valid."""
    errors = []
    
    # Validate window parameters
    if TARGET_LENGTH <= 0:
        errors.append(f"TARGET_LENGTH must be > 0, got {TARGET_LENGTH}")
    
    if not (0.0 <= WINDOW_OVERLAP < 1.0):
        errors.append(f"WINDOW_OVERLAP must be in [0, 1), got {WINDOW_OVERLAP}")
    
    # Validate normalization
    if NORMALIZATION_METHOD not in ['max_abs', 'std']:
        errors.append(f"NORMALIZATION_METHOD must be 'max_abs' or 'std', got {NORMALIZATION_METHOD}")
    
    # Validate data type
    if DATA_TYPE not in ['float32', 'float64']:
        errors.append(f"DATA_TYPE must be 'float32' or 'float64', got {DATA_TYPE}")
    
    # Validate channel order
    if CHANNEL_ORDER not in ['channels_first', 'channels_last']:
        errors.append(f"CHANNEL_ORDER must be 'channels_first' or 'channels_last', got {CHANNEL_ORDER}")
    
    # Verify INPUT_SHAPE matches configuration
    if CHANNEL_ORDER == 'channels_first':
        expected_shape = (2, TARGET_LENGTH)  # (I-channel, Q-channel, length)
    else:
        expected_shape = (TARGET_LENGTH, 2)  # (length, I-channel, Q-channel)
    
    if INPUT_SHAPE != expected_shape:
        errors.append(f"INPUT_SHAPE mismatch: expected {expected_shape}, got {INPUT_SHAPE}")
    
    if errors:
        print("[ERROR] Preprocessing configuration verification FAILED:")
        for error in errors:
            print(f"  - {error}")
        return False
    else:
        print("[SUCCESS] Preprocessing configuration verification PASSED")
        print(f"  - Target length: {TARGET_LENGTH} samples")
        print(f"  - Window overlap: {WINDOW_OVERLAP * 100:.0f}%")
        print(f"  - Normalization: {NORMALIZATION_METHOD}")
        print(f"  - Data type: {DATA_TYPE}")
        print(f"  - Channel order: {CHANNEL_ORDER}")
        print(f"  - Input shape: {INPUT_SHAPE}")
        return True


if __name__ == "__main__":
    print("Preprocessing Configuration Summary:")
    config = get_preprocessing_config()
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()
    verify_preprocessing_config()
