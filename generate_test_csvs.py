"""
Test CSV signal generator for modulation classification.
Generates genuine IQ test files for modulation classes with ~5000 samples each.
Saves CSV files with 'I,Q' headers.
"""

import sys
import numpy as np
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent / "backend"))
from data.generator import ModulationGenerator
from config.label_config import MODULATION_CLASSES


def generate_all_test_csvs(num_samples: int = 5000, seed: int = 42):
    """
    Generate clean IQ CSV files for modulation testing.
    
    Each file contains:
    I,Q
    <i_val>,<q_val>
    ...
    Approximately 5000 samples per file.
    """
    generator = ModulationGenerator(seed=seed)
    
    # Destination directories
    root_dir = Path(__file__).parent
    public_dir = root_dir / "frontend" / "public" / "test_samples"
    backend_samples_dir = root_dir / "backend" / "test_samples"
    
    public_dir.mkdir(parents=True, exist_ok=True)
    backend_samples_dir.mkdir(parents=True, exist_ok=True)
    
    # Mapping of modulation name to filename prefix
    file_map = {
        '8PSK': '8psk_test.csv',
        'AM-DSB': 'am_dsb_test.csv',
        'AM-SSB': 'am_ssb_test.csv',
        'BPSK': 'bpsk_test.csv',
        'CPFSK': 'cpfsk_test.csv',
        'GFSK': 'gfsk_test.csv',
        'PAM4': 'pam4_test.csv',
        'QAM16': 'qam16_test.csv',
        'QAM64': 'qam64_test.csv',
        'QPSK': 'qpsk_test.csv',
        'WBFM': 'wbfm_test.csv'
    }
    
    generated_files = []
    
    print(f"[INFO] Generating test CSV files ({num_samples} samples each)...")
    for mod_name, filename in file_map.items():
        # Generate genuine IQ samples with slight realistic AWGN (SNR ~ 15dB)
        iq_data = generator.generate_signal(mod_name, num_samples=num_samples, snr_db=15.0)
        
        # Format as CSV with I,Q header
        # Save to root directory
        root_path = root_dir / filename
        np.savetxt(
            root_path,
            iq_data,
            delimiter=',',
            header='I,Q',
            comments='',
            fmt='%.6f'
        )
        
        # Save to frontend public directory for web access / download
        pub_path = public_dir / filename
        np.savetxt(
            pub_path,
            iq_data,
            delimiter=',',
            header='I,Q',
            comments='',
            fmt='%.6f'
        )
        
        generated_files.append((mod_name, str(root_path), iq_data.shape))
        print(f"  [OK] Generated {filename:18s} ({iq_data.shape[0]} samples) -> {mod_name}")
    
    print(f"\n[SUCCESS] All {len(generated_files)} modulation test CSV files generated successfully!")
    return generated_files


if __name__ == '__main__':
    generate_all_test_csvs(num_samples=5000)
