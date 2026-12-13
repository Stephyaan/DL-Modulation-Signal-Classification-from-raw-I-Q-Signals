"""
Training script for modulation classification CNN.
Trains on synthetic data and saves the model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
import sys
import random

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

# Set global random seeds for reproducibility
def set_seed(seed: int = 42):
    """Set random seed for all libraries to ensure reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] Random seed set to {seed} for reproducibility")

from models.cnn_classifier import ModulationCNN
from data.generator import ModulationGenerator
from data.preprocessor import SignalPreprocessor
from data.radioml_loader import RadioMLLoader, create_synthetic_radioml_dataset
from config.label_config import MODULATION_CLASSES, NUM_CLASSES, LABEL_TO_IDX, IDX_TO_LABEL
from config.preprocessing_config import TARGET_LENGTH, WINDOW_OVERLAP, NORMALIZATION_METHOD


def export_test_samples_to_csv(X_test, y_test, num_samples_per_class=5):
    """
    Export test samples to CSV files for use in prediction page.
    Creates one CSV file per sample with I,Q columns.
    """
    test_samples_dir = Path(__file__).parent / 'test_samples'
    test_samples_dir.mkdir(exist_ok=True)
    
    print(f"[INFO] Exporting test samples to {test_samples_dir}...")
    
    # Group by class
    unique_classes = np.unique(y_test)
    exported_count = 0
    
    for class_idx in unique_classes:
        class_indices = np.where(y_test == class_idx)[0]
        class_name = MODULATION_CLASSES[class_idx] if class_idx < len(MODULATION_CLASSES) else f'Class_{class_idx}'
        
        # Export up to num_samples_per_class samples
        samples_to_export = min(num_samples_per_class, len(class_indices))
        
        for i, sample_idx in enumerate(class_indices[:samples_to_export]):
            signal = X_test[sample_idx]  # Shape: (128, 2)
            filename = f"{class_name.lower()}_sample_{i+1:02d}.csv"
            filepath = test_samples_dir / filename
            
            # Save as CSV with I,Q header
            np.savetxt(
                filepath,
                signal,
                delimiter=',',
                header='I,Q',
                comments='',
                fmt='%.6f'
            )
            
            print(f"[INFO] Exported: {filename}")
            exported_count += 1
    
    print(f"[INFO] Total samples exported: {exported_count}")
    return exported_count


def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        
        # Forward pass
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == batch_y).sum().item()
        total += batch_y.size(0)
    
    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def validate(model, val_loader, criterion, device):
    """Validate on validation set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)
    
    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def compute_roc_curves(model, test_loader, num_classes, device):
    """Compute ROC curves for each class (one-vs-rest)."""
    model.eval()
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            
            all_probs.append(probs)
            all_labels.append(batch_y.numpy())
    
    all_probs = np.vstack(all_probs)
    all_labels = np.hstack(all_labels)
    
    # Binarize labels
    y_bin = label_binarize(all_labels, classes=range(num_classes))
    
    # Compute ROC for each class
    roc_data = []
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        
        roc_data.append({
            'class_idx': i,
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'auc': float(roc_auc)
        })
    
    return roc_data


def train_model(
    num_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    num_samples_per_class: int = 200,
    seed: int = 42
):
    """
    Train the modulation classification model.
    
    Args:
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        num_samples_per_class: Samples to generate per modulation class
        seed: Random seed for reproducibility
    """
    # Set seed for reproducibility
    set_seed(seed)
    
    print("[INFO] Starting modulation classifier training...")
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    
    # Try to load RadioML dataset, fall back to synthetic if not available
    print("[INFO] Attempting to load RadioML 2016.10A dataset...")
    # Use the full 11-class list from the shared label config (matches NUM_CLASSES and model output)
    radioml_loader = RadioMLLoader(classes=MODULATION_CLASSES)
    
    if radioml_loader.load_dataset():
        print("[INFO] Using REAL RadioML dataset for training")
        print(f"[INFO] Loading all {NUM_CLASSES} classes: {MODULATION_CLASSES}")
        # get_train_val_test_split already performs a seeded 70/15/15 split — use it directly
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = radioml_loader.get_train_val_test_split(
            classes=MODULATION_CLASSES,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=seed
        )
        print(f"[INFO] RadioML split — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Preprocess each split independently (no re-concatenation)
        print("[INFO] Preprocessing signals...")
        print(f"[INFO] Using unified preprocessing config: target_length={TARGET_LENGTH}, overlap={WINDOW_OVERLAP}")
        preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)
        
        def preprocess_split(X_split, y_split):
            X_proc, y_exp = [], []
            for sig, label in zip(X_split, y_split):
                windows = preprocessor.preprocess_iq(sig)
                X_proc.append(windows)
                y_exp.extend([label] * len(windows))
            return np.vstack(X_proc), np.array(y_exp)
        
        X_train, y_train = preprocess_split(X_train, y_train)
        X_val,   y_val   = preprocess_split(X_val,   y_val)
        X_test,  y_test  = preprocess_split(X_test,  y_test)
        
    else:
        print("[INFO] RadioML dataset not available. Using synthetic data instead...")
        print("[INFO] To use real RadioML data:")
        print("[INFO]   1. Download from: https://www.deepsig.io/datasets")
        print("[INFO]   2. Extract RML2016.10a_dict.pkl to: backend/data/radioml/")
        X, y, _ = create_synthetic_radioml_dataset(num_samples_per_class)
        
        # Preprocess the synthetic data
        print("[INFO] Preprocessing signals...")
        print(f"[INFO] Using unified preprocessing config: target_length={TARGET_LENGTH}, overlap={WINDOW_OVERLAP}")
        preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)
        X_processed = []
        y_expanded = []
        for sig, label in zip(X, y):
            windows = preprocessor.preprocess_iq(sig)
            X_processed.append(windows)
            y_expanded.extend([label] * len(windows))
        X_processed = np.vstack(X_processed)
        y_expanded = np.array(y_expanded)
        
        # 60/20/20 split for synthetic data
        total_samples = len(X_processed)
        train_size = int(0.6 * total_samples)
        val_size   = int(0.2 * total_samples)
        indices    = np.random.permutation(total_samples)
        train_idx  = indices[:train_size]
        val_idx    = indices[train_size:train_size + val_size]
        test_idx   = indices[train_size + val_size:]
        X_train, y_train = X_processed[train_idx], y_expanded[train_idx]
        X_val,   y_val   = X_processed[val_idx],   y_expanded[val_idx]
        X_test,  y_test  = X_processed[test_idx],  y_expanded[test_idx]
    
    print(f"[INFO] Final split — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create DataLoaders
    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long()
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).long()
    )
    test_dataset = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long()
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Initialize model with unified class count
    print(f"[INFO] Initializing CNN model with {NUM_CLASSES} classes")
    print(f"[INFO] Classes: {MODULATION_CLASSES}")
    model = ModulationCNN(num_classes=NUM_CLASSES)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Training loop
    best_val_loss = float('inf')
    best_model_path = Path(__file__).parent / 'models' / 'best_model.pt'
    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Model will be saved to: {best_model_path}")
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    print("[INFO] Starting training...")
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        history['train_loss'].append(float(train_loss))
        history['train_acc'].append(float(train_acc))
        history['val_loss'].append(float(val_loss))
        history['val_acc'].append(float(val_acc))
        
        scheduler.step(val_loss)
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"[INFO] Saved best model at epoch {epoch+1}")
    
    print("[INFO] Training completed!")
    
    # Load best model
    print("[INFO] Loading best model for evaluation...")
    model.load_state_dict(torch.load(best_model_path))
    
    # Test set evaluation
    print("[INFO] Evaluating on test set...")
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            probs = torch.softmax(outputs, dim=1)
            
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute metrics using unified class names
    cm = confusion_matrix(all_labels, all_preds, labels=range(NUM_CLASSES))
    report = classification_report(all_labels, all_preds, 
                                   target_names=MODULATION_CLASSES,
                                   output_dict=True)
    
    # Compute ROC curves using unified class count
    roc_data = compute_roc_curves(model, test_loader, NUM_CLASSES, device)
    
    # Save metrics with unified class names
    metrics_path = Path(__file__).parent / 'metrics.json'
    metrics = {
        'history': history,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'roc_curves': roc_data,
        'test_accuracy': float(np.mean(all_preds == all_labels)),
        'class_names': MODULATION_CLASSES,
        'label_to_idx': LABEL_TO_IDX,
        'idx_to_label': {str(k): v for k, v in IDX_TO_LABEL.items()}
    }
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"[INFO] Metrics saved to {metrics_path}")
    print(f"[INFO] Test Accuracy: {np.mean(all_preds == all_labels):.4f}")
    
    # Export test samples for use in prediction page
    print("\n[INFO] Exporting test samples for prediction page...")
    export_test_samples_to_csv(X_test, y_test, num_samples_per_class=5)
    
    return model, metrics


if __name__ == '__main__':
    model, metrics = train_model(
        num_epochs=50,
        batch_size=32,
        learning_rate=0.001,
        num_samples_per_class=150
    )
    
    print("[INFO] Training pipeline completed successfully!")
