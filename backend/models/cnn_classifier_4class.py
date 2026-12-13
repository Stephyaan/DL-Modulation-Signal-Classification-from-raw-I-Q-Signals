"""
4-Class Modulation Classification Models & Architecture-Safe Transfer Learning.
==============================================================================

Supports:
  1. ModulationCNN_V1: Matches the baseline V1 architecture (4 Conv1D blocks,
     global average pooling, 2-layer MLP head). Fully compatible with
     backend/models/best_model.pt.
  2. ModulationCNN_V2: Matches the V2 architecture (Conv stem, 5 ResBlocks,
     dual pooling head: avg + max pool, 2-layer MLP head with GELU). Fully
     compatible with backend/models/best_model_v2.pt.

Safety guarantee:
  Each checkpoint is strictly verified and loaded ONLY into its matching
  architecture. Incompatible architectures are caught and rejected immediately.
"""

from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from config.label_config_4class import MODULATION_CLASSES_4CLASS, NUM_CLASSES_4CLASS
except ImportError:
    from backend.config.label_config_4class import MODULATION_CLASSES_4CLASS, NUM_CLASSES_4CLASS


# ═══════════════════════════════════════════════════════════════════════════════
#  V1 4-CLASS ARCHITECTURE (Matches backend/models/best_model.pt)
# ═══════════════════════════════════════════════════════════════════════════════

class ModulationCNN_V1(nn.Module):
    """
    V1 4-Class Model — 4 Conv1D blocks with MaxPool + Global Average Pooling.
    
    Weights match backend/models/best_model.pt:
      conv1: Conv1d(2, 32, 3, padding=1) + bn1(32) + pool1
      conv2: Conv1d(32, 64, 3, padding=1) + bn2(64) + pool2
      conv3: Conv1d(64, 128, 3, padding=1) + bn3(128) + pool3
      conv4: Conv1d(128, 256, 3, padding=1) + bn4(256) + pool4
      global_avg_pool: AdaptiveAvgPool1d(1) -> 256
      fc1: Linear(256, 128) + Dropout(0.5)
      fc2: Linear(128, num_classes)
    """

    def __init__(self, num_classes: int = NUM_CLASSES_4CLASS):
        super().__init__()
        self.num_classes = num_classes
        self.arch_version = "v1"

        self.conv1 = nn.Conv1d(2, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.MaxPool1d(2)

        self.conv4 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(256)
        self.pool4 = nn.MaxPool1d(2)

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        self.fc1 = nn.Linear(256, 128)
        self.fc_dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

        self.class_names = MODULATION_CLASSES_4CLASS[:num_classes]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:  (batch, 2, 128)
        Output: (batch, num_classes) raw logits
        """
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = self.global_avg_pool(x).flatten(1)
        x = F.relu(self.fc1(x))
        x = self.fc_dropout(x)
        x = self.fc2(x)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_backbone(self) -> List[str]:
        """Freeze feature extraction layers, leaving only fc2 trainable."""
        frozen_names = []
        for name, param in self.named_parameters():
            if not name.startswith("fc2"):
                param.requires_grad = False
                frozen_names.append(name)
        return frozen_names


# ═══════════════════════════════════════════════════════════════════════════════
#  V2 4-CLASS ARCHITECTURE (Matches backend/models/best_model_v2.pt)
# ═══════════════════════════════════════════════════════════════════════════════

class ResBlock1d(nn.Module):
    """Residual block for 1-D signals."""

    def __init__(self, in_ch: int, out_ch: int,
                 dropout: float = 0.25,
                 downsample_pool: bool = False):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        self.skip = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

        self.dropout = nn.Dropout(dropout)
        self.pool = nn.MaxPool1d(2) if downsample_pool else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.act(out)
        out = self.pool(out)
        return out


class ModulationCNN_V2(nn.Module):
    """
    V2 4-Class Model — Residual 1D-CNN with Dual-Pool Classifier Head.
    
    Weights match backend/models/best_model_v2.pt:
      stem: Conv1d(2, 32, 7) + bn + GELU
      res1: 32 -> 64 (pool)
      res2: 64 -> 64
      res3: 64 -> 128 (pool)
      res4: 128 -> 256 (pool)
      res5: 256 -> 256
      dual_pool: AdaptiveAvgPool1d(1) (256) || AdaptiveMaxPool1d(1) (256) -> 512
      classifier: Linear(512, 128) + GELU + Dropout(0.35) + Linear(128, num_classes)
    """

    def __init__(self, num_classes: int = NUM_CLASSES_4CLASS):
        super().__init__()
        self.num_classes = num_classes
        self.arch_version = "v2"

        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )

        self.res1 = ResBlock1d(32, 64, dropout=0.25, downsample_pool=True)
        self.res2 = ResBlock1d(64, 64, dropout=0.25, downsample_pool=False)
        self.res3 = ResBlock1d(64, 128, dropout=0.25, downsample_pool=True)
        self.res4 = ResBlock1d(128, 256, dropout=0.20, downsample_pool=True)
        self.res5 = ResBlock1d(256, 256, dropout=0.20, downsample_pool=False)

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(512, 128, bias=True),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes, bias=True),
        )

        self.class_names = MODULATION_CLASSES_4CLASS[:num_classes]
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:  (batch, 2, 128)
        Output: (batch, num_classes) raw logits
        """
        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.res4(x)
        x = self.res5(x)

        avg = self.avg_pool(x).flatten(1)
        mx = self.max_pool(x).flatten(1)
        x = torch.cat([avg, mx], dim=1)

        logits = self.classifier(x)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_backbone(self) -> List[str]:
        """Freeze feature extraction layers, leaving only classifier[3] (final linear) trainable."""
        frozen_names = []
        for name, param in self.named_parameters():
            if not name.startswith("classifier.3"):
                param.requires_grad = False
                frozen_names.append(name)
        return frozen_names


# ═══════════════════════════════════════════════════════════════════════════════
#  ARCHITECTURE DETECTION & TRANSFER LEARNING UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def detect_checkpoint_architecture(checkpoint_state_dict: Dict[str, torch.Tensor]) -> str:
    """
    Inspect state_dict keys to identify architecture version.
    
    Returns:
        'v1' if checkpoint keys match ModulationCNN_V1
        'v2' if checkpoint keys match ModulationCNN_V2
    Raises:
        ValueError if checkpoint does not match either known architecture.
    """
    keys = set(checkpoint_state_dict.keys())

    # V2 signature keys
    v2_signature = {'stem.0.weight', 'res1.conv1.weight', 'classifier.0.weight'}
    # V1 signature keys
    v1_signature = {'conv1.weight', 'bn1.weight', 'fc1.weight', 'fc2.weight'}

    if v2_signature.issubset(keys):
        return 'v2'
    elif v1_signature.issubset(keys):
        return 'v1'
    else:
        raise ValueError(
            f"Unrecognized checkpoint architecture. Checkpoint keys sample: {list(keys)[:6]}"
        )


def build_4class_model(arch: str = 'v2', num_classes: int = NUM_CLASSES_4CLASS) -> nn.Module:
    """
    Factory to instantiate the appropriate 4-class architecture.
    
    Args:
        arch: 'v1' or 'v2'
        num_classes: number of output classes (default 4)
    """
    arch = arch.lower()
    if arch == 'v1':
        return ModulationCNN_V1(num_classes=num_classes)
    elif arch == 'v2':
        return ModulationCNN_V2(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown architecture '{arch}'. Must be 'v1' or 'v2'.")


def load_checkpoint_for_transfer(
    checkpoint_path: Path,
    expected_arch: Optional[str] = None,
    num_classes: int = NUM_CLASSES_4CLASS,
    freeze_backbone: bool = False,
    device: torch.device = torch.device('cpu')
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Safely load a V1 or V2 checkpoint into its corresponding 4-class model architecture.
    
    Guarantees:
      - Automatically detects or verifies architecture version.
      - Never loads V1 weights into V2 model or vice versa.
      - Loads all compatible feature extraction weights.
      - Replaces the 11-class classification head with a fresh 4-class head.
      - Optionally freezes the backbone feature extractor.
    
    Args:
        checkpoint_path: Path to checkpoint .pt file
        expected_arch: Optional explicit arch requirement ('v1', 'v2', or None for auto)
        num_classes: Number of target classes (default 4)
        freeze_backbone: Whether to freeze feature extractor parameters
        device: Device to place the model on
    
    Returns:
        (model, transfer_info_dict)
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    # Load state dict safely on specified device
    state_dict = torch.load(checkpoint_path, map_location=device)

    # Detect architecture from keys
    detected_arch = detect_checkpoint_architecture(state_dict)

    if expected_arch is not None and expected_arch.lower() != 'auto':
        expected = expected_arch.lower()
        if expected != detected_arch:
            raise ValueError(
                f"Architecture mismatch! User requested '{expected}', but checkpoint at "
                f"'{checkpoint_path.name}' is verified to be '{detected_arch}'. "
                f"Refusing to load incompatible weights."
            )

    # Instantiate target 4-class model matching the checkpoint architecture
    model = build_4class_model(arch=detected_arch, num_classes=num_classes).to(device)

    # Filter out classification head whose output dimension is 11 (in checkpoint)
    # Target head has num_classes (4)
    model_state = model.state_dict()
    transferred_keys = []
    skipped_keys = []

    for name, param in state_dict.items():
        if name in model_state:
            if model_state[name].shape == param.shape:
                model_state[name].copy_(param)
                transferred_keys.append(name)
            else:
                skipped_keys.append((name, f"shape mismatch: {param.shape} -> {model_state[name].shape}"))
        else:
            skipped_keys.append((name, "not in target model"))

    model.load_state_dict(model_state)

    frozen_keys = []
    if freeze_backbone:
        frozen_keys = model.freeze_backbone()

    transfer_info = {
        'source_checkpoint': str(checkpoint_path),
        'architecture': detected_arch,
        'transferred_keys_count': len(transferred_keys),
        'transferred_keys': transferred_keys,
        'skipped_keys': skipped_keys,
        'backbone_frozen': freeze_backbone,
        'frozen_params_count': len(frozen_keys),
        'trainable_params_count': model.count_parameters()
    }

    return model, transfer_info
