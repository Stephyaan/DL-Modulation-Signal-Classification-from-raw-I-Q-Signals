"""
Complete verification of the modulation classification pipeline.

This script performs:
1. Label mapping consistency check
2. Preprocessing consistency check
3. RadioML dataset validation (if available)
4. Exported test sample generation
5. Automatic inference validation on test samples
6. Comprehensive validation report generation
"""

import sys
from pathlib import Path
import numpy as np
import json
from datetime import datetime

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from config.label_config import (
    LABEL_TO_IDX, IDX_TO_LABEL, MODULATION_CLASSES, NUM_CLASSES,
    verify_mappings as verify_label_mappings
)
from config.preprocessing_config import (
    TARGET_LENGTH, WINDOW_OVERLAP, NORMALIZATION_METHOD, DATA_TYPE, CHANNEL_ORDER,
    get_preprocessing_config, verify_preprocessing_config
)


class PipelineValidator:
    """Comprehensive pipeline validation."""
    
    def __init__(self):
        """Initialize validator."""
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'label_mapping': {},
            'preprocessing': {},
            'radioml_status': {},
            'exported_samples': {},
            'validation': {},
            'errors': [],
            'warnings': []
        }
    
    def verify_label_consistency(self):
        """Verify label mappings are consistent and exact inverses."""
        print("\n" + "="*80)
        print("1. LABEL MAPPING VERIFICATION")
        print("="*80)
        
        passed = verify_label_mappings()
        
        self.results['label_mapping'] = {
            'status': 'PASSED' if passed else 'FAILED',
            'num_classes': NUM_CLASSES,
            'label_to_idx': LABEL_TO_IDX,
            'idx_to_label': {str(k): v for k, v in IDX_TO_LABEL.items()},
            'classes': MODULATION_CLASSES
        }
        
        return passed
    
    def verify_preprocessing_consistency(self):
        """Verify preprocessing configuration is valid."""
        print("\n" + "="*80)
        print("2. PREPROCESSING CONSISTENCY VERIFICATION")
        print("="*80)
        
        passed = verify_preprocessing_config()
        
        self.results['preprocessing'] = {
            'status': 'PASSED' if passed else 'FAILED',
            'config': get_preprocessing_config()
        }
        
        return passed
    
    def check_radioml_availability(self):
        """Check if RadioML dataset is available."""
        print("\n" + "="*80)
        print("3. RADIOML DATASET CHECK")
        print("="*80)
        
        from data.radioml_loader import RadioMLLoader
        
        loader = RadioMLLoader(classes=['BPSK', 'QPSK'])
        is_available = loader.load_dataset()
        
        if is_available:
            print("[SUCCESS] RadioML dataset is available")
            self.results['radioml_status']['available'] = True
            self.results['radioml_status']['can_export_samples'] = True
            return True
        else:
            print("[INFO] RadioML dataset not available")
            print("[INFO] Using synthetic data instead")
            self.results['radioml_status']['available'] = False
            self.results['radioml_status']['can_export_samples'] = False
            return False
    
    def export_test_samples(self):
        """Export test samples from RadioML dataset."""
        print("\n" + "="*80)
        print("4. EXPORTING TEST SAMPLES")
        print("="*80)
        
        if not self.results['radioml_status'].get('available', False):
            print("[INFO] Skipping test sample export (RadioML not available)")
            return False
        
        try:
            from data.radioml_loader import RadioMLLoader
            from data.preprocessor import SignalPreprocessor
            
            # Load RadioML
            loader = RadioMLLoader(classes=['BPSK', 'QPSK'])
            loader.load_dataset()
            
            # Get test samples
            (_, _), (_, _), (X_test, y_test) = loader.get_train_val_test_split(
                classes=['BPSK', 'QPSK'],
                random_seed=42
            )
            
            # Create export directory
            export_dir = Path(__file__).parent / 'test_samples'
            export_dir.mkdir(parents=True, exist_ok=True)
            
            # Export 5 samples per class
            samples_exported = {'BPSK': 0, 'QPSK': 0}
            
            for idx, (signal, label) in enumerate(zip(X_test, y_test)):
                class_name = MODULATION_CLASSES[label]
                
                if samples_exported[class_name] >= 5:
                    continue
                
                # Save as CSV (I, Q columns)
                filename = f"{class_name.lower()}_{samples_exported[class_name] + 1}.csv"
                filepath = export_dir / filename
                
                # Save signal as CSV
                np.savetxt(filepath, signal, delimiter=',', header='I,Q', comments='')
                samples_exported[class_name] += 1
                
                print(f"  Exported: {filename}")
                
                if all(count >= 5 for count in samples_exported.values()):
                    break
            
            self.results['exported_samples']['directory'] = str(export_dir)
            self.results['exported_samples']['count'] = sum(samples_exported.values())
            self.results['exported_samples']['by_class'] = samples_exported
            
            print(f"\n[SUCCESS] Exported {sum(samples_exported.values())} test samples")
            return True
        
        except Exception as e:
            print(f"[ERROR] Failed to export test samples: {str(e)}")
            self.results['errors'].append(f"Test sample export failed: {str(e)}")
            return False
    
    def validate_exported_samples(self):
        """Run inference on exported samples and validate."""
        print("\n" + "="*80)
        print("5. VALIDATING EXPORTED SAMPLES")
        print("="*80)
        
        export_dir = Path(__file__).parent / 'test_samples'
        
        if not export_dir.exists():
            print("[INFO] No exported samples found to validate")
            return None
        
        try:
            import torch
            from models.cnn_classifier import ModulationCNN
            from data.preprocessor import SignalPreprocessor
            
            # Initialize model
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = ModulationCNN(num_classes=NUM_CLASSES)
            
            model_path = Path(__file__).parent / 'models' / 'best_model.pt'
            if not model_path.exists():
                print("[WARNING] Model weights not found. Cannot validate samples.")
                self.results['warnings'].append("Model weights not found for validation")
                return None
            
            model.load_state_dict(torch.load(model_path, map_location=device))
            model = model.to(device)
            model.eval()
            
            preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)
            
            # Run inference on samples
            validation_results = []
            correct = 0
            total = 0
            
            for csv_file in sorted(export_dir.glob('*.csv')):
                # Extract expected label from filename
                expected_label = csv_file.stem.split('_')[0].upper()
                
                try:
                    # Load signal
                    iq_samples = np.loadtxt(csv_file, delimiter=',', skiprows=1)
                    
                    # Preprocess
                    windows = preprocessor.preprocess_iq(iq_samples)
                    
                    # Predict
                    with torch.no_grad():
                        all_probs = []
                        for window in windows:
                            window_tensor = torch.from_numpy(window).unsqueeze(0).float().to(device)
                            output = model(window_tensor)
                            probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                            all_probs.append(probs)
                        
                        avg_probs = np.mean(all_probs, axis=0)
                        pred_idx = np.argmax(avg_probs)
                        pred_label = MODULATION_CLASSES[pred_idx]
                        confidence = float(avg_probs[pred_idx])
                    
                    # Verify
                    passed = pred_label == expected_label
                    
                    result = {
                        'file': csv_file.name,
                        'expected': expected_label,
                        'predicted': pred_label,
                        'confidence': confidence,
                        'pass': passed
                    }
                    validation_results.append(result)
                    
                    if passed:
                        correct += 1
                    total += 1
                    
                    status = "PASS" if passed else "FAIL"
                    print(f"  {csv_file.name}: Expected {expected_label}, "
                          f"Got {pred_label} ({confidence:.2%}) - {status}")
                
                except Exception as e:
                    print(f"  {csv_file.name}: ERROR - {str(e)}")
                    self.results['errors'].append(f"Validation error for {csv_file.name}: {str(e)}")
            
            self.results['validation']['results'] = validation_results
            self.results['validation']['accuracy'] = correct / total if total > 0 else 0.0
            self.results['validation']['passed'] = correct
            self.results['validation']['total'] = total
            
            print(f"\n[RESULT] Validation accuracy: {correct}/{total} ({100*correct/total:.1f}%)")
            
            return correct == total
        
        except Exception as e:
            print(f"[ERROR] Validation failed: {str(e)}")
            self.results['errors'].append(f"Sample validation failed: {str(e)}")
            return False
    
    def generate_report(self):
        """Generate comprehensive validation report."""
        print("\n" + "="*80)
        print("COMPREHENSIVE VALIDATION REPORT")
        print("="*80)
        
        report_path = Path(__file__).parent / 'validation_report.json'
        
        with open(report_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\nReport saved to: {report_path}")
        
        # Print summary
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print(f"Label Mapping: {self.results['label_mapping'].get('status', 'UNKNOWN')}")
        print(f"Preprocessing: {self.results['preprocessing'].get('status', 'UNKNOWN')}")
        print(f"RadioML Available: {self.results['radioml_status'].get('available', False)}")
        
        if 'results' in self.results['validation']:
            acc = self.results['validation']['accuracy']
            print(f"Validation Accuracy: {acc:.1%}")
        
        if self.results['errors']:
            print(f"\nErrors ({len(self.results['errors'])}):")
            for error in self.results['errors']:
                print(f"  - {error}")
        
        if self.results['warnings']:
            print(f"\nWarnings ({len(self.results['warnings'])}):")
            for warning in self.results['warnings']:
                print(f"  - {warning}")
        
        print("\n" + "="*80)


def main():
    """Run full validation pipeline."""
    validator = PipelineValidator()
    
    # Run all checks
    label_ok = validator.verify_label_consistency()
    preprocess_ok = validator.verify_preprocessing_consistency()
    radioml_ok = validator.check_radioml_availability()
    
    if radioml_ok:
        samples_ok = validator.export_test_samples()
        if samples_ok:
            validation_ok = validator.validate_exported_samples()
    
    # Generate report
    validator.generate_report()


if __name__ == "__main__":
    main()
