"""
Generate synthetic training data for modulation classification.
Creates IQ samples for different modulation types at various SNRs.
"""

import numpy as np
import scipy.signal as signal
from typing import Tuple, List, Optional
from pathlib import Path
import sys

# Ensure backend config can be imported
sys.path.insert(0, str(Path(__file__).parent.parent))
try:
    from config.label_config import MODULATION_CLASSES
except ImportError:
    MODULATION_CLASSES = [
        '8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK',
        'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM'
    ]


class ModulationGenerator:
    """Generate synthetic modulation signals for training and testing."""
    
    # Unified 11 modulation classes
    CLASSES = MODULATION_CLASSES
    
    def __init__(self, seed: int = None):
        """Initialize generator with random seed (uses current seed if None)."""
        # Note: If seed is None, uses the currently set seed from set_seed()
        if seed is not None:
            np.random.seed(seed)
    
    @staticmethod
    def add_awgn(signal: np.ndarray, snr_db: float) -> np.ndarray:
        """
        Add Additive White Gaussian Noise (AWGN) to signal.
        
        Args:
            signal: Complex signal
            snr_db: Signal-to-noise ratio in dB
        
        Returns:
            Noisy signal
        """
        signal_power = np.mean(np.abs(signal) ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.sqrt(noise_power / 2) * (
            np.random.normal(0, 1, signal.shape) + 
            1j * np.random.normal(0, 1, signal.shape)
        )
        return signal + noise
    
    def bpsk(self, num_samples: int = 128, snr_db: float = 0) -> np.ndarray:
        """Generate BPSK (Binary Phase Shift Keying) signal."""
        bits = np.random.randint(0, 2, num_samples)
        signal = 2 * bits - 1  # Convert to ±1
        signal = signal + 1j * np.zeros_like(signal)
        
        if snr_db is not None:
            signal = self.add_awgn(signal, snr_db)
        
        return np.column_stack([np.real(signal), np.imag(signal)])
    
    def qpsk(self, num_samples: int = 128, snr_db: float = 0) -> np.ndarray:
        """Generate QPSK (Quadrature Phase Shift Keying) signal."""
        bits = np.random.randint(0, 2, num_samples * 2)
        i_bits = 2 * bits[:num_samples] - 1
        q_bits = 2 * bits[num_samples:] - 1
        signal = (i_bits + 1j * q_bits) / np.sqrt(2)
        
        if snr_db is not None:
            signal = self.add_awgn(signal, snr_db)
        
        return np.column_stack([np.real(signal), np.imag(signal)])
    
    def psk8(self, num_samples: int = 128, snr_db: float = 0) -> np.ndarray:
        """Generate 8-PSK signal."""
        symbols = np.random.randint(0, 8, num_samples)
        phases = 2 * np.pi * symbols / 8
        signal = np.exp(1j * phases)
        
        if snr_db is not None:
            signal = self.add_awgn(signal, snr_db)
        
        return np.column_stack([np.real(signal), np.imag(signal)])
    
    def bfsk(self, num_samples: int = 128, snr_db: float = 0, f1: float = 0.1, f2: float = 0.2) -> np.ndarray:
        """Generate BFSK (Binary Frequency Shift Keying) signal."""
        bits = np.random.randint(0, 2, num_samples)
        t = np.arange(num_samples) / num_samples
        frequencies = np.where(bits == 0, f1, f2)
        signal = np.exp(2j * np.pi * frequencies * t)
        
        if snr_db is not None:
            signal = self.add_awgn(signal, snr_db)
        
        return np.column_stack([np.real(signal), np.imag(signal)])
    
    def cpfsk(self, num_samples: int = 128, snr_db: float = 0) -> np.ndarray:
        """Generate CPFSK (Continuous Phase FSK) signal."""
        bits = np.random.randint(0, 2, num_samples)
        phase = np.cumsum(bits) * np.pi / num_samples
        signal = np.exp(1j * phase)
        
        if snr_db is not None:
            signal = self.add_awgn(signal, snr_db)
        
        return np.column_stack([np.real(signal), np.imag(signal)])
    
    def pam4(self, num_samples: int = 128, snr_db: float = 0) -> np.ndarray:
        """Generate PAM4 (4-level Pulse Amplitude Modulation) signal."""
        symbols = np.random.randint(0, 4, num_samples)
        signal = (2 * symbols - 3) / np.sqrt(10) + 1j * np.zeros(num_samples)
        
        if snr_db is not None:
            signal = self.add_awgn(signal, snr_db)
        
        return np.column_stack([np.real(signal), np.imag(signal)])
    
    def qam16(self, num_samples: int = 128, snr_db: float = 0) -> np.ndarray:
        """Generate 16-QAM signal."""
        symbols = np.random.randint(0, 16, num_samples)
        i_symbols = ((symbols % 4) - 1.5) / np.sqrt(10)
        q_symbols = ((symbols // 4) - 1.5) / np.sqrt(10)
        signal = i_symbols + 1j * q_symbols
        
        if snr_db is not None:
            signal = self.add_awgn(signal, snr_db)
        
        return np.column_stack([np.real(signal), np.imag(signal)])
    
    def qam64(self, num_samples: int = 128, snr_db: float = 0) -> np.ndarray:
        """Generate 64-QAM signal."""
        symbols = np.random.randint(0, 64, num_samples)
        i_symbols = ((symbols % 8) - 3.5) / np.sqrt(42)
        q_symbols = ((symbols // 8) - 3.5) / np.sqrt(42)
        signal = i_symbols + 1j * q_symbols
        
        if snr_db is not None:
            signal = self.add_awgn(signal, snr_db)
        
        return np.column_stack([np.real(signal), np.imag(signal)])
    
    def gfsk(self, num_samples: int = 128, snr_db: float = 0) -> np.ndarray:
        """Generate GFSK (Gaussian Frequency Shift Keying) signal."""
        bits = np.random.randint(0, 2, num_samples)
        # Gaussian filtered FSK
        t = np.arange(num_samples)
        h = np.exp(-0.5 * ((t - num_samples/2) / (num_samples/8)) ** 2)
        phase = np.cumsum(bits) * np.pi * h
        signal = np.exp(1j * phase)
        
        if snr_db is not None:
            signal = self.add_awgn(signal, snr_db)
        
        return np.column_stack([np.real(signal), np.imag(signal)])
    
    def am_dsb(self, num_samples: int = 128, snr_db: Optional[float] = 0) -> np.ndarray:
        """
        Generate AM-DSB (Amplitude Modulation - Double Sideband) signal.
        Modulates a carrier with a bandlimited message signal, preserving both sidebands.
        """
        t = np.arange(num_samples) / num_samples
        # Bandlimited message signal: sum of harmonic tones
        m = (0.5 * np.cos(2 * np.pi * 5 * t) + 
             0.3 * np.cos(2 * np.pi * 12 * t + 0.5) + 
             0.2 * np.sin(2 * np.pi * 20 * t))
        # Carrier frequency
        fc = 25.0
        # Transmit with carrier: (1 + m(t)) * exp(j * 2 * pi * fc * t)
        signal_complex = (1.0 + 0.8 * m) * np.exp(2j * np.pi * fc * t)
        
        if snr_db is not None:
            signal_complex = self.add_awgn(signal_complex, snr_db)
        
        return np.column_stack([np.real(signal_complex), np.imag(signal_complex)])
    
    # Backward-compatible alias
    am_dsb_wc = am_dsb

    def am_ssb(self, num_samples: int = 128, snr_db: Optional[float] = 0) -> np.ndarray:
        """
        Generate AM-SSB (Single-Sideband Amplitude Modulation) signal.
        Uses Hilbert transform to create analytic signal transmitting only one sideband (USB).
        """
        t = np.arange(num_samples) / num_samples
        # Message signal
        m = (0.6 * np.cos(2 * np.pi * 6 * t) + 
             0.3 * np.cos(2 * np.pi * 14 * t + 0.8) + 
             0.1 * np.sin(2 * np.pi * 22 * t))
        # Analytic signal of message via Hilbert transform
        m_analytic = signal.hilbert(m)
        fc = 25.0
        # Frequency translation to carrier: single sideband
        signal_complex = m_analytic * np.exp(2j * np.pi * fc * t)
        
        if snr_db is not None:
            signal_complex = self.add_awgn(signal_complex, snr_db)
        
        return np.column_stack([np.real(signal_complex), np.imag(signal_complex)])
    
    # Backward-compatible alias
    am_ssb_sc = am_ssb

    def wbfm(self, num_samples: int = 128, snr_db: Optional[float] = 0) -> np.ndarray:
        """
        Generate WBFM (Wideband Frequency Modulation) signal.
        Instantaneous frequency varies with message signal with high modulation index (beta >> 1).
        """
        t = np.arange(num_samples) / num_samples
        # Modulating message (audio/speech proxy: low frequency bandlimited)
        m = (0.6 * np.sin(2 * np.pi * 3 * t) + 
             0.3 * np.cos(2 * np.pi * 7 * t + 0.4) + 
             0.1 * np.sin(2 * np.pi * 11 * t))
        # High frequency deviation for wideband FM (beta >> 1)
        freq_dev = 20.0
        # Cumulative phase: integral of frequency deviation
        phase = 2 * np.pi * freq_dev * np.cumsum(m) / num_samples
        fc = 15.0
        signal_complex = np.exp(1j * (2 * np.pi * fc * t + phase))
        
        if snr_db is not None:
            signal_complex = self.add_awgn(signal_complex, snr_db)
        
        return np.column_stack([np.real(signal_complex), np.imag(signal_complex)])

    def generate_signal(self, modulation: str, num_samples: int = 5000, snr_db: Optional[float] = None) -> np.ndarray:
        """
        Generate IQ samples for a given modulation scheme.
        
        Args:
            modulation: One of the 11 supported modulation classes
            num_samples: Number of IQ samples to generate
            snr_db: Optional SNR in dB
        
        Returns:
            np.ndarray of shape (num_samples, 2)
        """
        mod_clean = modulation.upper().replace('_', '-').replace(' ', '-')
        mapping = {
            '8PSK': self.psk8,
            'AM-DSB': self.am_dsb,
            'AM-SSB': self.am_ssb,
            'BPSK': self.bpsk,
            'CPFSK': self.cpfsk,
            'GFSK': self.gfsk,
            'PAM4': self.pam4,
            'QAM16': self.qam16,
            '16QAM': self.qam16,
            'QAM64': self.qam64,
            '64QAM': self.qam64,
            'QPSK': self.qpsk,
            'WBFM': self.wbfm,
        }
        
        if mod_clean not in mapping:
            raise ValueError(f"Unknown modulation: {modulation}. Supported: {list(mapping.keys())}")
        
        return mapping[mod_clean](num_samples=num_samples, snr_db=snr_db)

    def generate_dataset(
        self,
        num_samples_per_class: int = 100,
        snr_range: Tuple[float, float] = (-20, 30)
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Generate a complete dataset with all 11 modulation types.
        
        Args:
            num_samples_per_class: Number of samples per modulation type
            snr_range: Range of SNR values (min, max)
        
        Returns:
            Tuple of (X, y, class_names)
        """
        generators = {
            '8PSK': self.psk8,
            'AM-DSB': self.am_dsb,
            'AM-SSB': self.am_ssb,
            'BPSK': self.bpsk,
            'CPFSK': self.cpfsk,
            'GFSK': self.gfsk,
            'PAM4': self.pam4,
            'QAM16': self.qam16,
            'QAM64': self.qam64,
            'QPSK': self.qpsk,
            'WBFM': self.wbfm,
        }
        
        X_list = []
        y_list = []
        
        for class_idx, (class_name, generator_func) in enumerate(generators.items()):
            for _ in range(num_samples_per_class):
                snr = np.random.uniform(snr_range[0], snr_range[1])
                signal_iq = generator_func(num_samples=128, snr_db=snr)
                X_list.append(signal_iq)
                y_list.append(class_idx)
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        return X, y, list(generators.keys())

