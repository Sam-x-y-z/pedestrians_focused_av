#!/usr/bin/env python3
"""
Evaluate trained GCN models with detailed metrics.
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
import sys
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gcn_training.class_labels import resolve_num_classes
from gcn_models.stgcn import EnhancedSTGCN
from gcn_models.ctrgcn import EnhancedCTRGCN
from gcn_models.ctrgcn_motion import EnhancedCTRGCN_Motion
from gcn_models.tegcn import TE_GCN
try:
    from gcn_models.sht import HAS_HYPERFORMER, SHT_Hyperformer
    HAS_SHT = HAS_HYPERFORMER
except ImportError:
    HAS_SHT = False

# -----------------------------
# Dataset class
# -----------------------------
class GCNPedestrianDataset(Dataset):
    def __init__(self, data_path, labels_path):
        self.data = np.load(data_path)
        self.labels = np.load(labels_path)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx]).float(), self.labels[idx]

# -----------------------------
# Evaluation function
# -----------------------------
def evaluate_model(model, dataloader, device, class_names=None):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for data, labels in tqdm(dataloader, desc="Evaluating"):
            data = data.to(device)
            labels = labels.to(device)
            
            outputs = model(data)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    
    num_classes = all_probs.shape[1]
    class_ids = np.arange(num_classes)
    if class_names is None:
        class_names = [f"Class {i}" for i in class_ids]
    elif len(class_names) != num_classes:
        raise ValueError(f"Expected {num_classes} class names")
    if (all_labels < 0).any() or (all_labels >= num_classes).any():
        raise ValueError("Evaluation labels are outside the checkpoint's class range")

    cm = confusion_matrix(all_labels, all_preds, labels=class_ids)
    report = classification_report(all_labels, all_preds, labels=class_ids,
                                   target_names=class_names, output_dict=True, zero_division=0)
    support = cm.sum(axis=1)
    per_class_acc = np.divide(cm.diagonal(), support, out=np.full(num_classes, np.nan),
                              where=support != 0)

    return {
        'accuracy': accuracy,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'confusion_matrix': cm,
        'classification_report': report,
        'per_class_accuracy': per_class_acc,
        'class_names': class_names
    }

# -----------------------------
# Print results
# -----------------------------
def print_results(results):
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    
    print(f"\nOverall Accuracy: {results['accuracy']*100:.2f}%")
    
    print("\nPer-Class Accuracy:")
    for i, (name, acc) in enumerate(zip(results['class_names'], results['per_class_accuracy'])):
        print(f"  {name}: {acc*100:.2f}%" if not np.isnan(acc) else f"  {name}: no examples")
    
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    
    print("\nClassification Report:")
    print(classification_report(results['labels'], results['predictions'],
                               labels=np.arange(len(results['class_names'])),
                               target_names=results['class_names'], zero_division=0))
    
    # Class distribution
    unique, counts = np.unique(results['labels'], return_counts=True)
    print("\nClass Distribution in Dataset:")
    for cls, count in zip(unique, counts):
        print(f"  {results['class_names'][cls]}: {count} samples ({count/len(results['labels'])*100:.1f}%)")

# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Evaluate GCN models")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Held-out dataset directory containing data.npy and labels.npy")
    model_choices = ["stgcn", "ctrgcn", "ctrgcn_motion", "tegcn"]
    if HAS_SHT:
        model_choices.append("sht")
    parser.add_argument("--model", type=str, required=True,
                        choices=model_choices,
                        help="Model architecture")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--num_classes", type=int, default=None,
                        help="Expected number of behavior classes (defaults to checkpoint width)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu)")
    parser.add_argument("--class_names", type=str, nargs='+', default=None,
                        help="Class names (e.g., 'Walking' 'Running' 'Waving' 'Texting')")
    args = parser.parse_args()

    # Default class names: expanded set for risk analysis (matches BehaviorState)
    DEFAULT_CLASS_NAMES = [
        'Walking', 'Running', 'Crossing', 'Waiting_To_Cross', 'Idle',
        'Waving', 'Waving_Walking', 'Texting', 'Calling', 'Talking'
    ]
    
    # Device
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    data_dir = Path(args.data_dir)
    data_path = data_dir / "data.npy"
    labels_path = data_dir / "labels.npy"
    
    print(f"Loading data from {data_dir}...")
    dataset = GCNPedestrianDataset(data_path, labels_path)
    print(f"Total samples: {len(dataset)}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint["model_state_dict"]
    head_key = {"ctrgcn_motion": "spatial.fc.weight", "sht": "base_model.fc.weight"}.get(
        args.model, "fc.weight")
    num_classes = state[head_key].shape[0]
    resolve_num_classes(dataset.labels, num_classes)
    if args.num_classes is not None and args.num_classes != num_classes:
        parser.error(f"--num_classes must match the checkpoint ({num_classes})")
    if args.class_names is None and num_classes <= len(DEFAULT_CLASS_NAMES):
        args.class_names = DEFAULT_CLASS_NAMES[:num_classes]

    # Data loader
    dataloader = DataLoader(dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=2, pin_memory=True)
    
    # Get data shape
    sample_data, _ = dataset[0]
    num_joints = sample_data.shape[-1]
    in_channels = sample_data.shape[0]
    
    # Create model
    print(f"\nCreating {args.model.upper()} model...")
    if args.model == "stgcn":
        model = EnhancedSTGCN(
            in_channels=in_channels,
            num_joints=num_joints,
            num_classes=num_classes
        ).to(device)
    elif args.model == "ctrgcn":
        model = EnhancedCTRGCN(
            in_channels=in_channels,
            num_joints=num_joints,
            num_classes=num_classes
        ).to(device)
    elif args.model == "ctrgcn_motion":
        model = EnhancedCTRGCN_Motion(
            in_channels=in_channels,
            num_joints=num_joints,
            num_classes=num_classes
        ).to(device)
    elif args.model == "tegcn":
        model = TE_GCN(
            in_channels=in_channels,
            num_joints=num_joints,
            num_classes=num_classes
        ).to(device)
    elif args.model == "sht":
        if not HAS_SHT:
            raise ImportError("SHT/Hyperformer not available. Please install Hyperformer dependencies.")
        model = SHT_Hyperformer(
            in_channels=in_channels,
            num_joints=num_joints,
            num_classes=num_classes
        ).to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    model.load_state_dict(state)
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    if 'val_acc' in checkpoint:
        print(f"Checkpoint validation accuracy: {checkpoint['val_acc']:.2f}%")
    
    # Evaluate
    class_names = args.class_names if args.class_names else None
    results = evaluate_model(model, dataloader, device, class_names)
    
    # Print results
    print_results(results)
    
    # Save results
    output_path = Path(args.checkpoint).parent / 'evaluation_results.npz'
    np.savez(output_path,
             predictions=results['predictions'],
             labels=results['labels'],
             probabilities=results['probabilities'],
             confusion_matrix=results['confusion_matrix'],
             accuracy=results['accuracy'],
             per_class_accuracy=results['per_class_accuracy'])
    print(f"\nResults saved to: {output_path}")

if __name__ == '__main__':
    main()
