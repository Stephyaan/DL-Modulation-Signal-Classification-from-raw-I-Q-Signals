"""
Unified 4-Class label mapping configuration.
Ensures consistent label-to-index and index-to-label mappings across
training and evaluation for the 4-class modulation classifier.

The 4 classes are:
  0: BPSK
  1: QPSK
  2: 8PSK
  3: 16QAM

Note on RadioML dataset naming:
In the RadioML 2016.10A pickle dictionary, 16QAM is stored under key 'QAM16'.
The RADIOML_KEY_MAP provides transparent translation between canonical names
and dataset keys.
"""

from typing import Dict, List, Optional

# Canonical 4-class list
MODULATION_CLASSES_4CLASS: List[str] = [
    'BPSK',
    'QPSK',
    '8PSK',
    '16QAM'
]

NUM_CLASSES_4CLASS: int = len(MODULATION_CLASSES_4CLASS)

# Canonical label-to-index mapping
LABEL_TO_IDX_4CLASS: Dict[str, int] = {
    label: idx for idx, label in enumerate(MODULATION_CLASSES_4CLASS)
}

# Canonical index-to-label mapping
IDX_TO_LABEL_4CLASS: Dict[int, str] = {
    idx: label for label, idx in LABEL_TO_IDX_4CLASS.items()
}

# Mapping from canonical class names to RadioML dataset dictionary keys
RADIOML_KEY_MAP: Dict[str, str] = {
    'BPSK': 'BPSK',
    'QPSK': 'QPSK',
    '8PSK': '8PSK',
    '16QAM': 'QAM16'
}

# Reverse mapping from RadioML dataset keys to canonical class names
RADIOML_REVERSE_MAP: Dict[str, str] = {
    'BPSK': 'BPSK',
    'QPSK': 'QPSK',
    '8PSK': '8PSK',
    'QAM16': '16QAM'
}


def get_label_to_idx_4class() -> Dict[str, int]:
    """Get label to index mapping."""
    return LABEL_TO_IDX_4CLASS.copy()


def get_idx_to_label_4class() -> Dict[int, str]:
    """Get index to label mapping."""
    return IDX_TO_LABEL_4CLASS.copy()


def get_class_names_4class() -> List[str]:
    """Get list of 4 class names in order."""
    return MODULATION_CLASSES_4CLASS.copy()


def to_radioml_key(class_name: str) -> str:
    """Map canonical modulation name to RadioML dataset dictionary key."""
    return RADIOML_KEY_MAP.get(class_name, class_name)


def from_radioml_key(radioml_key: str) -> Optional[str]:
    """Map RadioML dataset key back to canonical modulation name."""
    return RADIOML_REVERSE_MAP.get(radioml_key, radioml_key)


def verify_mappings_4class() -> bool:
    """Verify that 4-class label mappings are exact inverses and unambiguous."""
    errors = []

    # Check unique indices
    indices = list(LABEL_TO_IDX_4CLASS.values())
    if len(indices) != len(set(indices)):
        errors.append("LABEL_TO_IDX_4CLASS contains duplicate indices")

    # Check unique labels
    labels = list(IDX_TO_LABEL_4CLASS.values())
    if len(labels) != len(set(labels)):
        errors.append("IDX_TO_LABEL_4CLASS contains duplicate labels")

    # Check invertibility
    for label, idx in LABEL_TO_IDX_4CLASS.items():
        if IDX_TO_LABEL_4CLASS.get(idx) != label:
            errors.append(f"Mapping mismatch: {label} <-> {idx}")

    for idx, label in IDX_TO_LABEL_4CLASS.items():
        if LABEL_TO_IDX_4CLASS.get(label) != idx:
            errors.append(f"Mapping mismatch: {idx} <-> {label}")

    expected_indices = set(range(NUM_CLASSES_4CLASS))
    actual_indices = set(IDX_TO_LABEL_4CLASS.keys())
    if expected_indices != actual_indices:
        errors.append(f"Missing indices: {expected_indices - actual_indices}")

    if errors:
        print("[ERROR] 4-class label mapping verification FAILED:")
        for err in errors:
            print(f"  - {err}")
        return False

    print("[SUCCESS] 4-class label mapping verification PASSED")
    print(f"  - Classes ({NUM_CLASSES_4CLASS}): {MODULATION_CLASSES_4CLASS}")
    for idx, name in IDX_TO_LABEL_4CLASS.items():
        print(f"    Index {idx} -> {name} (RadioML dataset key: '{to_radioml_key(name)}')")
    return True


if __name__ == "__main__":
    verify_mappings_4class()
