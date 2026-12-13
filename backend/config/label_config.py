"""
Unified label mapping configuration.
Ensures consistent label-to-index and index-to-label mappings across training and inference.

This is the SINGLE SOURCE OF TRUTH for all modulation class labels.
Both train.py and main.py must use this module.
"""

# Standard RadioML 11 modulation classes in alphabetical order (matching dataset)
MODULATION_CLASSES = [
    '8PSK',
    'AM-DSB',
    'AM-SSB',
    'BPSK',
    'CPFSK',
    'GFSK',
    'PAM4',
    'QAM16',
    'QAM64',
    'QPSK',
    'WBFM'
]

NUM_CLASSES = len(MODULATION_CLASSES)

# Create label-to-index mapping (modulation name -> class index)
LABEL_TO_IDX = {label: idx for idx, label in enumerate(MODULATION_CLASSES)}

# Create index-to-label mapping (class index -> modulation name)
IDX_TO_LABEL = {idx: label for label, idx in LABEL_TO_IDX.items()}


def get_label_to_idx():
    """Get label to index mapping."""
    return LABEL_TO_IDX.copy()


def get_idx_to_label():
    """Get index to label mapping."""
    return IDX_TO_LABEL.copy()


def get_class_names():
    """Get list of class names in order."""
    return MODULATION_CLASSES.copy()


def verify_mappings():
    """Verify that label mappings are exact inverses."""
    errors = []
    
    # Check that every label maps to a unique index
    indices = list(LABEL_TO_IDX.values())
    if len(indices) != len(set(indices)):
        errors.append("LABEL_TO_IDX contains duplicate indices")
    
    # Check that every index maps to a unique label
    labels = list(IDX_TO_LABEL.values())
    if len(labels) != len(set(labels)):
        errors.append("IDX_TO_LABEL contains duplicate labels")
    
    # Check they are exact inverses
    for label, idx in LABEL_TO_IDX.items():
        if IDX_TO_LABEL.get(idx) != label:
            errors.append(f"Mapping mismatch: {label} <-> {idx}")
    
    for idx, label in IDX_TO_LABEL.items():
        if LABEL_TO_IDX.get(label) != idx:
            errors.append(f"Mapping mismatch: {idx} <-> {label}")
    
    # Check all indices are present
    expected_indices = set(range(NUM_CLASSES))
    actual_indices = set(IDX_TO_LABEL.keys())
    if expected_indices != actual_indices:
        errors.append(f"Missing indices: {expected_indices - actual_indices}")
    
    if errors:
        print("[ERROR] Label mapping verification FAILED:")
        for error in errors:
            print(f"  - {error}")
        return False
    else:
        print("[SUCCESS] Label mapping verification PASSED")
        print(f"  - {NUM_CLASSES} classes verified")
        print(f"  - Mappings are exact inverses")
        return True


if __name__ == "__main__":
    print("Label Configuration Summary:")
    print(f"Number of classes: {NUM_CLASSES}")
    print("\nLabel to Index mapping:")
    for label, idx in sorted(LABEL_TO_IDX.items(), key=lambda x: x[1]):
        print(f"  {idx}: {label}")
    print("\nIndex to Label mapping:")
    for idx in range(NUM_CLASSES):
        print(f"  {idx}: {IDX_TO_LABEL[idx]}")
    print()
    verify_mappings()
