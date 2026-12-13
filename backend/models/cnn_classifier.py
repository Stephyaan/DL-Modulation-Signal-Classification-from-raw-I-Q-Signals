"""
V2 ModulationCNN — Residual 1D-CNN with Dual-Pool Head.

Design goals for V2:
  • Residual blocks preserve gradient flow and improve feature reuse.
  • Dual pooling (AdaptiveAvgPool1d + AdaptiveMaxPool1d) retains both global
    statistical features AND strong local activations — helps distinguish
    16QAM vs 64QAM and WBFM vs AM-DSB.
  • Mild dropout (0.25 inside blocks, 0.35 in classifier) — less aggressive
    than the V1 0.5 fc-dropout that may have hurt convergence.
  • GELU activation — slightly smoother gradient surface than ReLU.

Compatibility guarantees (DO NOT break):
  • Class name:  ModulationCNN  (unchanged — all imports continue to work)
  • Constructor: ModulationCNN(num_classes=11)  (unchanged)
  • Input:       (batch, 2, 128)               (unchanged)
  • Output:      (batch, num_classes) raw logits (unchanged — no Softmax)
  • ModulationCNN2D is preserved verbatim for any code that may reference it.

V2 parameter count estimate: ~1.1 M  (V1 was ~0.7 M — still lightweight).

Author note: this file REPLACES backend/models/cnn_classifier.py for V2
training only.  The baseline best_model.pt was trained with the original
architecture and must NOT be re-loaded against this V2 class definition.
V2 checkpoints are saved separately as best_model_v2.pt / last_model_v2.pt.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════════
#  BUILDING BLOCKS
# ═══════════════════════════════════════════════════════════════════════════════

class ConvBnGelu(nn.Module):
    """Conv1d → BatchNorm1d → GELU (basic feature extractor block)."""

    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size,
                      stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class ResBlock1d(nn.Module):
    """
    Residual block for 1-D signals.

    Structure:
        x → Conv(3) → BN → GELU → Conv(3) → BN → (+x) → GELU
                                                    ↑
                                            skip conv (1×1) if ch differ

    A MaxPool1d(2) can be applied AFTER the residual block via the
    `downsample_pool` flag to halve the temporal dimension.
    """

    def __init__(self, in_ch: int, out_ch: int,
                 dropout: float = 0.25,
                 downsample_pool: bool = False):
        super().__init__()

        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm1d(out_ch)

        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm1d(out_ch)

        # Skip connection: 1×1 conv if channel dimensions differ
        self.skip = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

        self.dropout  = nn.Dropout(dropout)
        self.pool     = nn.MaxPool1d(2) if downsample_pool else nn.Identity()
        self.act      = nn.GELU()

    def forward(self, x):
        identity = self.skip(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity       # residual addition
        out = self.act(out)
        out = self.pool(out)       # optional spatial downsampling

        return out


# ═══════════════════════════════════════════════════════════════════════════════
#  V2 ModulationCNN   (keeps the original class name for API compatibility)
# ═══════════════════════════════════════════════════════════════════════════════

class ModulationCNN(nn.Module):
    """
    V2 — Residual 1D-CNN with Dual-Pool Classifier Head.

    Input : (batch, 2, 128)   — 2-channel IQ, 128 time steps
    Output: (batch, num_classes) — raw logits (no Softmax)

    Architecture summary
    ─────────────────────
    Stem          :  2 → 32  (ConvBnGelu, kernel=7 for wider initial receptive field)
    ResBlock 1    : 32 → 64  + MaxPool/2  → temporal = 64
    ResBlock 2    : 64 → 64              → temporal = 64  (extra feature depth)
    ResBlock 3    : 64 → 128 + MaxPool/2  → temporal = 32
    ResBlock 4    :128 → 256 + MaxPool/2  → temporal = 16
    ResBlock 5    :256 → 256             → temporal = 16  (consolidation)
    Dual-Pool Head: AdaptiveAvgPool(1) ∥ AdaptiveMaxPool(1) → 512-D vector
    FC1           : 512 → 128 + GELU + Dropout(0.35)
    FC2           : 128 → num_classes
    """

    def __init__(self, num_classes: int = 11):
        super().__init__()

        # ── Stem: wide kernel for early feature detection ─────────────────────
        # Kernel 7 with padding 3 keeps length = 128
        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )

        # ── Residual feature extraction ───────────────────────────────────────
        #   Block 1: 32→64, pool  → (batch, 64, 64)
        self.res1 = ResBlock1d(32,  64,  dropout=0.25, downsample_pool=True)
        #   Block 2: 64→64, no pool → (batch, 64, 64)  [depth without shrinking]
        self.res2 = ResBlock1d(64,  64,  dropout=0.25, downsample_pool=False)
        #   Block 3: 64→128, pool  → (batch, 128, 32)
        self.res3 = ResBlock1d(64,  128, dropout=0.25, downsample_pool=True)
        #   Block 4: 128→256, pool → (batch, 256, 16)
        self.res4 = ResBlock1d(128, 256, dropout=0.20, downsample_pool=True)
        #   Block 5: 256→256, no pool → (batch, 256, 16)  [consolidation]
        self.res5 = ResBlock1d(256, 256, dropout=0.20, downsample_pool=False)

        # ── Dual-pool head ────────────────────────────────────────────────────
        # Average pool captures global distribution, Max pool captures peaks.
        # Concatenated → 256 + 256 = 512
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        # ── Classifier ────────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(512, 128, bias=True),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes, bias=True),
        )

        # ── Canonical class list (application-side ordering from label_config) ─
        # NOTE: the actual label index ↔ class mapping is managed by
        # backend/config/label_config.py  These strings are metadata only.
        self.modulation_classes = [
            '8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK',
            'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM'
        ]

        # Weight initialisation
        self._init_weights()

    # ── Weight initialisation ─────────────────────────────────────────────────
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ── Forward pass ──────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 2, 128)
        Returns:
            logits: (batch, num_classes)  — raw, no Softmax
        """
        # Stem
        x = self.stem(x)          # (batch, 32, 128)

        # Residual blocks
        x = self.res1(x)          # (batch, 64, 64)
        x = self.res2(x)          # (batch, 64, 64)
        x = self.res3(x)          # (batch, 128, 32)
        x = self.res4(x)          # (batch, 256, 16)
        x = self.res5(x)          # (batch, 256, 16)

        # Dual-pool aggregation
        avg = self.avg_pool(x).flatten(1)   # (batch, 256)
        mx  = self.max_pool(x).flatten(1)   # (batch, 256)
        x   = torch.cat([avg, mx], dim=1)   # (batch, 512)

        # Classification head
        logits = self.classifier(x)         # (batch, num_classes)
        return logits

    # ── Utility ───────────────────────────────────────────────────────────────
    def get_class_names(self):
        """Return modulation class names (metadata)."""
        return self.modulation_classes

    def count_parameters(self) -> int:
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ═══════════════════════════════════════════════════════════════════════════════
#  ModulationCNN2D  — PRESERVED VERBATIM from V1 (do not remove)
# ═══════════════════════════════════════════════════════════════════════════════

class ModulationCNN2D(nn.Module):
    """
    2D CNN for spectrogram-based classification.
    Input: (batch_size, 1, H, W) - spectrogram
    Output: (batch_size, 11) - probabilities for 11 modulation types
    """

    def __init__(self, num_classes: int = 11):
        super(ModulationCNN2D, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        self.fc1       = nn.Linear(128, 64)
        self.fc_dropout = nn.Dropout(0.5)
        self.fc2       = nn.Linear(64, num_classes)

        self.modulation_classes = [
            'BPSK', 'QPSK', '8PSK', 'BFSK', 'CPFSK',
            'PAM4', '16QAM', '64QAM', 'GFSK', 'AM-SSB-SC', 'AM-DSB-WC'
        ]

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc_dropout(x)
        x = self.fc2(x)
        return x

    def get_class_names(self):
        return self.modulation_classes
