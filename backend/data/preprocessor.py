"""
Signal preprocessing utilities for IQ samples and audio files.
Handles normalization, windowing, and spectrogram generation.
"""

import numpy as np
import scipy.signal as signal
import librosa
from typing import Tuple, Optional
import io


class SignalPreprocessor:
    """Preprocess IQ samples and audio files for CNN classification."""
    
    def __init__(self, target_length: int = 128):
        """
        Initialize preprocessor.
        
        Args:
            target_length: Target length for windowed signals (default 128 samples)
        """
        self.target_length = target_length
    
    def load_iq_csv(self, file_content: bytes) -> Tuple[np.ndarray, str]:
        """
        Load IQ samples from CSV file.
        Supports:
        - CSV with 'I' and 'Q' column headers (e.g. 'I,Q', 'Bit,I,Q', 'Bit_1,Bit_2,I,Q')
        - CSV without headers (2 columns: I, Q; or 3 columns: Bit, I, Q)
        - Transposed format (2 rows of comma-separated floats)
        
        Args:
            file_content: Raw file bytes from upload
        
        Returns:
            Tuple of (iq_array, file_path)
        """
        try:
            # Read CSV from bytes
            csv_data = file_content.decode('utf-8')
            lines = [l.strip() for l in csv_data.strip().splitlines() if l.strip() and not l.startswith('#')]
            if not lines:
                raise ValueError("CSV file is empty")
            
            # Check for header
            header_parts = [p.strip().lower() for p in lines[0].split(',')]
            i_idx = None
            q_idx = None
            start_row = 0
            
            # Look for exact 'i' and 'q' column names in header
            for idx, col in enumerate(header_parts):
                if col == 'i':
                    i_idx = idx
                elif col == 'q':
                    q_idx = idx
            
            if i_idx is not None and q_idx is not None:
                start_row = 1
            else:
                # Check if first row is non-numeric (contains header strings)
                first_row_non_numeric = False
                for p in header_parts:
                    try:
                        float(p)
                    except ValueError:
                        first_row_non_numeric = True
                        break
                
                if first_row_non_numeric:
                    start_row = 1
                    # Look for columns containing 'i' and 'q'
                    for idx, col in enumerate(header_parts):
                        if 'i' in col and i_idx is None:
                            i_idx = idx
                        elif 'q' in col and q_idx is None:
                            q_idx = idx

            data_lines = lines[start_row:]
            if len(data_lines) == 0:
                raise ValueError("No data rows found in CSV")

            # Check if this is the 2-row transposed format (where row 0 is I, row 1 is Q)
            if len(data_lines) == 2:
                try:
                    parts0 = [float(p.strip()) for p in data_lines[0].split(',') if p.strip()]
                    parts1 = [float(p.strip()) for p in data_lines[1].split(',') if p.strip()]
                    if len(parts0) >= 32 and len(parts0) == len(parts1):
                        return np.column_stack([parts0, parts1]), "csv"
                except ValueError:
                    pass

            # Parse IQ values row by row
            iq_samples = []
            for line in data_lines:
                parts = line.split(',')
                if i_idx is not None and q_idx is not None:
                    if len(parts) > max(i_idx, q_idx):
                        try:
                            i_val = float(parts[i_idx].strip())
                            q_val = float(parts[q_idx].strip())
                            iq_samples.append([i_val, q_val])
                        except ValueError:
                            continue
                else:
                    # Inferred format based on column count
                    clean_parts = [p.strip() for p in parts if p.strip()]
                    if len(clean_parts) == 2:
                        try:
                            i_val = float(clean_parts[0])
                            q_val = float(clean_parts[1])
                            iq_samples.append([i_val, q_val])
                        except ValueError:
                            continue
                    elif len(clean_parts) >= 3:
                        # Format is Bit, I, Q: ignore Bit (col 0), use I (col 1) and Q (col 2)
                        try:
                            i_val = float(clean_parts[1])
                            q_val = float(clean_parts[2])
                            iq_samples.append([i_val, q_val])
                        except ValueError:
                            continue

            if len(iq_samples) == 0:
                raise ValueError("No valid IQ samples found in CSV")

            return np.array(iq_samples), "csv"
        except Exception as e:
            raise ValueError(f"Failed to parse CSV: {str(e)}")
    
    def load_iq_npy(self, file_content: bytes) -> Tuple[np.ndarray, str]:
        """
        Load IQ samples from NPY file.
        Expected shape: (N, 2) where N is number of samples
        
        Args:
            file_content: Raw file bytes from upload
        
        Returns:
            Tuple of (iq_array, file_path)
        """
        try:
            iq_array = np.load(io.BytesIO(file_content))
            
            # Ensure correct shape
            if iq_array.ndim == 1:
                if len(iq_array) % 2 == 0:
                    iq_array = iq_array.reshape(-1, 2)
                else:
                    raise ValueError("Array length must be even for I,Q pairs")
            elif iq_array.ndim != 2 or iq_array.shape[1] != 2:
                raise ValueError(f"Expected shape (N, 2), got {iq_array.shape}")
            
            return iq_array, "npy"
        except Exception as e:
            raise ValueError(f"Failed to load NPY: {str(e)}")
    
    def load_wav(self, file_content: bytes, sr: int = 16000) -> Tuple[np.ndarray, str]:
        """
        Load audio from WAV file and convert to IQ-like representation.
        
        Args:
            file_content: Raw WAV file bytes
            sr: Sample rate (default 16000 Hz)
        
        Returns:
            Tuple of (iq_array, file_path)
        """
        try:
            # Load audio using librosa
            y, sr_actual = librosa.load(io.BytesIO(file_content), sr=sr)
            
            # Create analytic signal using Hilbert transform to get IQ components
            analytic_signal = signal.hilbert(y)
            i_component = np.real(analytic_signal)
            q_component = np.imag(analytic_signal)
            
            iq_array = np.column_stack([i_component, q_component])
            
            return iq_array, "wav"
        except Exception as e:
            raise ValueError(f"Failed to load WAV: {str(e)}")
    
    def normalize_iq(self, iq_samples: np.ndarray) -> np.ndarray:
        """
        Normalize IQ samples to [-1, 1] range.
        
        Args:
            iq_samples: Array of shape (N, 2)
        
        Returns:
            Normalized IQ samples
        """
        # Calculate max absolute value across all samples
        max_val = np.max(np.abs(iq_samples))
        
        if max_val > 0:
            normalized = iq_samples / max_val
        else:
            normalized = iq_samples
        
        return normalized
    
    def window_signal(self, iq_samples: np.ndarray, overlap: float = 0.5) -> np.ndarray:
        """
        Extract windows from IQ samples.
        
        Args:
            iq_samples: Array of shape (N, 2)
            overlap: Overlap ratio between windows (0-1)
        
        Returns:
            Windowed samples of shape (num_windows, 2, target_length)
        """
        if len(iq_samples) < self.target_length:
            # Pad if too short
            pad_length = self.target_length - len(iq_samples)
            iq_samples = np.vstack([iq_samples, np.zeros((pad_length, 2))])
        
        stride = int(self.target_length * (1 - overlap))
        windows = []
        
        for start in range(0, len(iq_samples) - self.target_length + 1, stride):
            window = iq_samples[start:start + self.target_length]
            windows.append(window)
        
        if len(windows) == 0:
            # If no complete windows, use the first window with padding
            window = iq_samples[:self.target_length]
            if len(window) < self.target_length:
                pad = np.zeros((self.target_length - len(window), 2))
                window = np.vstack([window, pad])
            windows = [window]
        
        # Convert to (num_windows, 2, target_length) format for CNN
        windows_array = np.array(windows)  # (num_windows, target_length, 2)
        windows_array = np.transpose(windows_array, (0, 2, 1))  # (num_windows, 2, target_length)
        
        return windows_array
    
    def preprocess_iq(self, iq_samples: np.ndarray) -> np.ndarray:
        """
        Complete preprocessing pipeline for IQ samples.
        
        Args:
            iq_samples: Raw IQ samples
        
        Returns:
            Preprocessed windows ready for model inference
        """
        # Normalize
        normalized = self.normalize_iq(iq_samples)
        
        # Window
        windowed = self.window_signal(normalized)
        
        return windowed.astype(np.float32)
    
    def generate_spectrogram(self, iq_samples: np.ndarray, nperseg: int = 64) -> np.ndarray:
        """
        Generate spectrogram from IQ samples.
        
        Args:
            iq_samples: Array of shape (N, 2)
            nperseg: Length of each segment for STFT
        
        Returns:
            Spectrogram of shape (1, freq_bins, time_frames)
        """
        # Combine I and Q as complex signal
        complex_signal = iq_samples[:, 0] + 1j * iq_samples[:, 1]
        
        # Compute spectrogram
        f, t, Sxx = signal.spectrogram(
            complex_signal,
            nperseg=nperseg,
            noverlap=nperseg // 2
        )
        
        # Normalize
        Sxx = np.log10(Sxx + 1e-10)
        Sxx = (Sxx - Sxx.min()) / (Sxx.max() - Sxx.min() + 1e-10)
        
        # Reshape to (1, H, W) for 2D CNN
        if Sxx.shape[1] < 64:  # Ensure minimum time steps
            pad_width = ((0, 0), (0, 64 - Sxx.shape[1]))
            Sxx = np.pad(Sxx, pad_width, mode='constant')
        
        Sxx = np.expand_dims(Sxx, axis=0)
        
        return Sxx.astype(np.float32)


def estimate_snr(iq_samples: np.ndarray) -> float:
    """
    Rough SNR estimation from IQ samples.
    
    Args:
        iq_samples: Array of shape (N, 2)
    
    Returns:
        Estimated SNR in dB
    """
    # Simple estimation based on signal power
    complex_signal = iq_samples[:, 0] + 1j * iq_samples[:, 1]
    power = np.mean(np.abs(complex_signal) ** 2)
    
    # Rough estimate (simplified)
    snr_estimate = 10 * np.log10(power + 1e-10)
    
    return float(snr_estimate)
