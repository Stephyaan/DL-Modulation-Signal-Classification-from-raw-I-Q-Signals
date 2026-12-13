"""
RadioML dataset loader for real modulation signal classification.
Loads RadioML 2016.10A dataset with BPSK and QPSK signals at various SNRs.
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Tuple, List, Optional
import urllib.request
import zipfile
import os


class RadioMLLoader:
    """Load and preprocess RadioML 2016.10A dataset."""
    
    # RadioML 2016.10A dataset info
    DATASET_URL = "https://www.deepsig.io/datasets"
    DATASET_FILE = "RML2016.10a_dict.pkl"
    DATASET_DIR = Path(__file__).parent.parent / "data" / "radioml"
    
    # Available modulation classes in RadioML
    ALL_CLASSES = [
        'BPSK', 'QPSK', '8PSK', 'BFSK', 'CPFSK',
        'PAM4', '16QAM', '64QAM', 'GFSK', 'AM-SSB-SC', 'AM-DSB-WC'
    ]
    
    def __init__(self, classes: Optional[List[str]] = None):
        """
        Initialize RadioML loader.
        
        Args:
            classes: List of modulation classes to load (default: BPSK and QPSK)
        """
        self.classes = classes if classes else ['BPSK', 'QPSK']
        self.dataset_dir = self.DATASET_DIR
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.data = None
        self.snrs = None
    
    def download_dataset(self) -> bool:
        """
        Download RadioML dataset if not already present.
        
        Returns:
            True if dataset is available, False otherwise
        """
        dataset_path = self.dataset_dir / self.DATASET_FILE
        
        if dataset_path.exists():
            print(f"[INFO] Dataset already exists at {dataset_path}")
            return True
        
        print(f"[INFO] RadioML dataset not found. Manual download required.")
        print(f"[INFO] Please download from: https://www.deepsig.io/datasets")
        print(f"[INFO] Extract to: {self.dataset_dir}")
        print(f"[INFO] File should be named: {self.DATASET_FILE}")
        
        return False
    
    def load_dataset(self) -> bool:
        """
        Load RadioML dataset from pickle file.
        
        Returns:
            True if successful, False otherwise
        """
        dataset_path = self.dataset_dir / self.DATASET_FILE
        
        if not dataset_path.exists():
            print(f"[ERROR] Dataset not found at {dataset_path}")
            print(f"[INFO] Download dataset from: https://www.deepsig.io/datasets")
            return False
        
        try:
            print(f"[INFO] Loading RadioML dataset from {dataset_path}...")
            with open(dataset_path, 'rb') as f:
                self.data = pickle.load(f, encoding='latin1')
            
            print(f"[INFO] Dataset loaded successfully")
            print(f"[INFO] Total samples: {len(self.data)}")
            
            # Extract SNRs
            self.snrs = sorted(list(set([snr for mod, snr in self.data.keys()])))
            print(f"[INFO] Available SNRs: {self.snrs}")
            
            return True
        
        except Exception as e:
            print(f"[ERROR] Failed to load dataset: {str(e)}")
            return False
    
    def get_dataset_info(self) -> dict:
        """
        Get information about the loaded dataset.
        
        Returns:
            Dictionary with dataset statistics
        """
        if self.data is None:
            return {"error": "Dataset not loaded"}
        
        class_counts = {}
        for mod, snr in self.data.keys():
            if mod not in class_counts:
                class_counts[mod] = 0
            class_counts[mod] += len(self.data[(mod, snr)])
        
        return {
            "total_samples": sum(len(v) for v in self.data.values()),
            "modulations": sorted(list(self.data.keys())),
            "class_counts": class_counts,
            "snrs": self.snrs
        }
    
    def extract_signals(
        self,
        classes: Optional[List[str]] = None,
        snr_range: Optional[Tuple[float, float]] = None,
        max_samples_per_class: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Extract signals for specific classes and SNR range.
        
        Args:
            classes: Modulation classes to extract (default: self.classes)
            snr_range: SNR range tuple (min, max) or None for all
            max_samples_per_class: Maximum samples per class (None for all)
        
        Returns:
            Tuple of (X, y, class_names)
        """
        if self.data is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")
        
        classes = classes or self.classes
        X_list = []
        y_list = []
        
        for class_idx, mod_class in enumerate(classes):
            samples_collected = 0
            
            for snr in self.snrs:
                # Apply SNR filter
                if snr_range and (snr < snr_range[0] or snr > snr_range[1]):
                    continue
                
                key = (mod_class, snr)
                if key not in self.data:
                    continue
                
                signals = self.data[key]
                
                for signal in signals:
                    if max_samples_per_class and samples_collected >= max_samples_per_class:
                        break
                    
                    # RadioML stores signals as (2, N) - convert to (N, 2)
                    iq_sample = signal.T  # Transpose to (N, 2)
                    X_list.append(iq_sample)
                    y_list.append(class_idx)
                    samples_collected += 1
                
                if max_samples_per_class and samples_collected >= max_samples_per_class:
                    break
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        print(f"[INFO] Extracted {len(X)} samples from {len(classes)} classes")
        
        return X, y, classes
    
    def get_train_val_test_split(
        self,
        classes: Optional[List[str]] = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """
        Get train/val/test split of RadioML data.
        
        Args:
            classes: Modulation classes
            train_ratio: Training ratio
            val_ratio: Validation ratio
            test_ratio: Test ratio
            random_seed: Random seed for reproducibility
        
        Returns:
            Tuple of ((X_train, y_train), (X_val, y_val), (X_test, y_test))
        """
        np.random.seed(random_seed)
        
        X, y, _ = self.extract_signals(classes=classes)
        
        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        # Split
        train_size = int(len(X) * train_ratio)
        val_size = int(len(X) * val_ratio)
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        
        X_val = X[train_size:train_size + val_size]
        y_val = y[train_size:train_size + val_size]
        
        X_test = X[train_size + val_size:]
        y_test = y[train_size + val_size:]
        
        print(f"[INFO] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def create_synthetic_radioml_dataset(num_samples_per_class: int = 100) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Create a synthetic RadioML-like dataset using ModulationGenerator.
    
    This is a fallback if RadioML dataset is not available.
    
    Args:
        num_samples_per_class: Samples per class
    
    Returns:
        Tuple of (X, y, class_names)
    """
    from data.generator import ModulationGenerator
    
    print("[INFO] Creating synthetic RadioML-like dataset...")
    generator = ModulationGenerator()
    
    X, y, classes = generator.generate_dataset(
        num_samples_per_class=num_samples_per_class,
        snr_range=(-20, 30)
    )
    
    print(f"[INFO] Synthetic dataset created: {X.shape}, {y.shape}")
    
    return X, y, classes
