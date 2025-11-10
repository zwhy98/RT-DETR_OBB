"""
Training script for RT-DETR OBB with Enhanced Features.

This script trains RT-DETR-OBB-Enhanced model with:
- Oriented Proposal Generation (OPG)
- Oriented Proposal Refinement (OPR)
- Rotated Deformable Attention (5D reference boxes)
- sincos angle representation (optional)
- Wrap-aware angle loss

Usage:
    python train_rtdetr_obb_enhanced.py --data coco.yaml --epochs 100
    python train_rtdetr_obb_enhanced.py --data coco.yaml --angle-mode sincos --epochs 100
"""

import argparse
from pathlib import Path
from ultralytics import RTDETR


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train RT-DETR OBB Enhanced model')
    
    # Data
    parser.add_argument('--data', type=str, default='coco.yaml',
                        help='path to data yaml file')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='image size')
    
    # Model
    parser.add_argument('--model', type=str, 
                        default='ultralytics/cfg/models/rt-detr/rtdetr-l-obb-enhanced.yaml',
                        help='path to model yaml file')
    parser.add_argument('--weights', type=str, 
                        default='rtdetr-l.pt',  # CRITICAL: Use pretrained weights
                        help='path to pretrained weights (REQUIRED for stable training)')
    
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of training epochs')
    parser.add_argument('--batch', type=int, default=8,
                        help='batch size')
    parser.add_argument('--lr0', type=float, default=1e-4,
                        help='initial learning rate')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='final learning rate factor')
    parser.add_argument('--warmup-epochs', type=int, default=5,
                        help='warmup epochs')
    
    # OBB specific
    parser.add_argument('--angle-mode', type=str, default='direct',
                        choices=['direct', 'sincos'],
                        help='angle representation mode')
    parser.add_argument('--use-opg', action='store_true', default=True,
                        help='use Oriented Proposal Generation')
    parser.add_argument('--use-opr', action='store_true', default=True,
                        help='use Oriented Proposal Refinement')
    
    # Optimizer
    parser.add_argument('--optimizer', type=str, default='AdamW',
                        help='optimizer: SGD, Adam, AdamW')
    parser.add_argument('--weight-decay', type=float, default=0.05,
                        help='weight decay')
    
    # Training settings
    parser.add_argument('--amp', action='store_true', default=False,
                        help='use mixed precision training')
    parser.add_argument('--resume', action='store_true', default=False,
                        help='resume from checkpoint')
    parser.add_argument('--device', type=str, default='',
                        help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--workers', type=int, default=8,
                        help='number of dataloader workers')
    
    # Output
    parser.add_argument('--project', type=str, default='runs/train',
                        help='project directory')
    parser.add_argument('--name', type=str, default='rtdetr-obb-enhanced',
                        help='experiment name')
    parser.add_argument('--exist-ok', action='store_true',
                        help='allow existing project/name')
    
    # Augmentation
    parser.add_argument('--hsv-h', type=float, default=0.015,
                        help='HSV-Hue augmentation')
    parser.add_argument('--hsv-s', type=float, default=0.7,
                        help='HSV-Saturation augmentation')
    parser.add_argument('--hsv-v', type=float, default=0.4,
                        help='HSV-Value augmentation')
    parser.add_argument('--degrees', type=float, default=180.0,
                        help='rotation degrees for OBB')
    parser.add_argument('--translate', type=float, default=0.1,
                        help='translation augmentation')
    parser.add_argument('--scale', type=float, default=0.5,
                        help='scale augmentation')
    parser.add_argument('--shear', type=float, default=0.0,
                        help='shear augmentation')
    parser.add_argument('--flipud', type=float, default=0.0,
                        help='vertical flip probability')
    parser.add_argument('--fliplr', type=float, default=0.5,
                        help='horizontal flip probability')
    parser.add_argument('--mosaic', type=float, default=1.0,
                        help='mosaic augmentation probability')
    parser.add_argument('--mixup', type=float, default=0.0,
                        help='mixup augmentation probability')
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    print("=" * 60)
    print("RT-DETR OBB Enhanced Training")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Data: {args.data}")
    print(f"Angle Mode: {args.angle_mode}")
    print(f"OPG: {args.use_opg}")
    print(f"OPR: {args.use_opr}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch}")
    print(f"Image Size: {args.imgsz}")
    print(f"AMP: {args.amp}")
    print("=" * 60)
    
    # Load model
    if args.weights:
        print(f"\nLoading pretrained weights from: {args.weights}")
        model = RTDETR(args.weights)
    else:
        print(f"\n⚠️  WARNING: Training from scratch without pretrained weights!")
        print(f"   This is NOT recommended for RT-DETR and may cause NaN loss.")
        print(f"   Please download pretrained weights:")
        print(f"   - rtdetr-l.pt (recommended)")
        print(f"   - rtdetr-x.pt")
        print(f"\n   Or run with: --weights rtdetr-l.pt\n")
        
        import sys
        response = input("Continue anyway? [y/N]: ")
        if response.lower() != 'y':
            print("Aborted. Please provide pretrained weights.")
            sys.exit(1)
        
        print(f"\nInitializing model from: {args.model}")
        model = RTDETR(args.model)
    
    # Configure training parameters
    train_args = {
        # Data
        'data': args.data,
        'imgsz': args.imgsz,
        
        # Training
        'epochs': args.epochs,
        'batch': args.batch,
        'lr0': args.lr0,
        'lrf': args.lrf,
        'warmup_epochs': args.warmup_epochs,
        
        # Optimizer
        'optimizer': args.optimizer,
        'weight_decay': args.weight_decay,
        
        # Device
        'device': args.device,
        'workers': args.workers,
        'amp': args.amp,
        'resume': args.resume,
        
        # Output
        'project': args.project,
        'name': args.name,
        'exist_ok': args.exist_ok,
        
        # Augmentation
        'hsv_h': args.hsv_h,
        'hsv_s': args.hsv_s,
        'hsv_v': args.hsv_v,
        'degrees': args.degrees,
        'translate': args.translate,
        'scale': args.scale,
        'shear': args.shear,
        'flipud': args.flipud,
        'fliplr': args.fliplr,
        'mosaic': args.mosaic,
        'mixup': args.mixup,
        
        # Validation
        'val': True,
        'save': True,
        'save_period': -1,
        'plots': True,
        
        # Other
        'verbose': True,
        'deterministic': False,
        'single_cls': False,
    }
    
    # Start training
    print("\nStarting training...")
    print("-" * 60)
    
    results = model.train(**train_args)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Results saved to: {results.save_dir if hasattr(results, 'save_dir') else 'N/A'}")
    
    # Print final metrics
    if hasattr(results, 'results_dict'):
        print("\nFinal Metrics:")
        for key, value in results.results_dict.items():
            if isinstance(value, (int, float)):
                print(f"  {key}: {value:.4f}")
    
    return results


if __name__ == '__main__':
    main()
