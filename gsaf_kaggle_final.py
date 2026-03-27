

import torch
import torch.nn as nn
import torch.nn.functional as F
import ultralytics.nn.tasks as tasks
from ultralytics import YOLO
import os
import yaml
import shutil

DATASET_ROOT = '/kaggle/input/rdd2022-combined-balanced/combined_dataset'

def clean_validation_set(val_path, writable_root="/kaggle/working"):
    """
    Remove images without corresponding labels (idempotent).
    If source is read-only (Kaggle input), copies to writable location first.
    Returns the path to the cleaned validation folder.
    """
    images_path = os.path.join(val_path, "images")
    labels_path = os.path.join(val_path, "labels")
    
    if not os.path.exists(images_path) or not os.path.exists(labels_path):
        print(f" Val paths not found, skipping clean")
        return val_path
    
    image_files = {f for f in os.listdir(images_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))}
    label_files = {os.path.splitext(f)[0] for f in os.listdir(labels_path) if f.endswith('.txt')}
    
    images_without_labels = [f for f in image_files if os.path.splitext(f)[0] not in label_files]
    
    if len(images_without_labels) == 0:
        print(f" Validation set clean! ({len(image_files)} images, {len(label_files)} labels)")
        return val_path
    
    print(f"🧹 Found {len(images_without_labels)} images without labels")
    
    # Check if source is writable
    try:
        test_file = os.path.join(val_path, ".write_test")
        with open(test_file, 'w') as f:
            f.write("test")
        os.remove(test_file)
        is_writable = True
    except:
        is_writable = False
    
    if not is_writable:
        # Copy to writable location (Kaggle /kaggle/working/)
        print(f" Source is read-only, copying val to {writable_root}/val_clean/")
        clean_val_path = os.path.join(writable_root, "val_clean")
        clean_images = os.path.join(clean_val_path, "images")
        clean_labels = os.path.join(clean_val_path, "labels")
        
        os.makedirs(clean_images, exist_ok=True)
        os.makedirs(clean_labels, exist_ok=True)
        
        # Copy only images that have labels
        copied = 0
        for img_file in image_files:
            if os.path.splitext(img_file)[0] in label_files:
                shutil.copy(os.path.join(images_path, img_file), os.path.join(clean_images, img_file))
                label_file = os.path.splitext(img_file)[0] + ".txt"
                shutil.copy(os.path.join(labels_path, label_file), os.path.join(clean_labels, label_file))
                copied += 1
        
        print(f" Copied {copied} valid image-label pairs to {clean_val_path}")
        return clean_val_path
    else:
        # Source is writable, clean in place
        print(f" Cleaning in place...")
        backup_path = os.path.join(val_path, "removed_backup")
        os.makedirs(backup_path, exist_ok=True)
        
        for img_file in images_without_labels:
            shutil.move(os.path.join(images_path, img_file), os.path.join(backup_path, img_file))
        
        print(f" Cleaned! {len(image_files) - len(images_without_labels)} images remain")
        return val_path

def setup_data_yaml(val_path=None):
    """Generates the data.yaml file pointing to the Kaggle dataset."""
    # If a cleaned val path is provided, use absolute paths
    if val_path and val_path != f"{DATASET_ROOT}/val":
        data_content = {
            'path': DATASET_ROOT,
            'train': 'train/images',
            'val': f'{val_path}/images',  # Use cleaned val path
            'nc': 4,
            'names': ['D00', 'D10', 'D20', 'D40']
        }
    else:
        data_content = {
            'path': DATASET_ROOT,
            'train': 'train/images',
            'val': 'val/images',
            'nc': 4,
            'names': ['D00', 'D10', 'D20', 'D40']
        }
    
    with open('data.yaml', 'w') as f:
        yaml.dump(data_content, f, sort_keys=False)
    
    print(f" Generated data.yaml")


class GhostModule(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        c_ = c2 // 2
        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, c_, k, s, k // 2, groups=g, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU() if act else nn.Identity()
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d(c_, c_, 5, 1, 2, groups=c_, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU() if act else nn.Identity()
        )
    def forward(self, x):
        y = self.cv1(x)
        return torch.cat([y, self.cv2(y)], 1)

class GhostConv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        self.conv = GhostModule(c1, c2, k, s, g, act)
    def forward(self, x):
        return self.conv(x)

class SimAM(nn.Module):
    def __init__(self, c1=None, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda
    def forward(self, x):
        b, c, h, w = x.size()
        n = h * w - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        v = x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n
        E_inv = x_minus_mu_square / (4 * (v + self.e_lambda)) + 0.5
        return x * torch.sigmoid(E_inv)

class AFF(nn.Module):
    def __init__(self, c1=None, r=4):
        super().__init__()
        self.r = r
        self.cv1 = None
        self.cv2 = None
    def forward(self, x):
        if isinstance(x, (list, tuple)): x = sum(x)
        if self.cv1 is None:
            c = x.shape[1]
            mid = max(c // self.r, 8)
            self.cv1 = nn.Conv2d(c, mid, 1).to(x.device)
            self.cv2 = nn.Conv2d(mid, c, 1).to(x.device)
        w = torch.sigmoid(self.cv2(F.relu(self.cv1(x))))
        return x * w

# Register modules
tasks.GhostConv = GhostConv
tasks.SimAM = SimAM
tasks.AFF = AFF

GSAF_YAML = """
nc: 4
scales:
  s: [1.0, 1.0, 1024]
backbone:
  - [-1, 1, Conv, [32, 3, 2]]
  - [-1, 1, GhostConv, [64, 3, 2]]
  - [-1, 1, C2f, [64, True]]
  - [-1, 1, SimAM, []]
  - [-1, 1, GhostConv, [128, 3, 2]]
  - [-1, 2, C2f, [128, True]]
  - [-1, 1, SimAM, []]
  - [-1, 1, GhostConv, [256, 3, 2]]
  - [-1, 2, C2f, [256, True]]
  - [-1, 1, SimAM, []]
  - [-1, 1, GhostConv, [512, 3, 2]]
  - [-1, 1, C2f, [512, True]]
  - [-1, 1, SPPF, [512, 5]]
head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 8], 1, Concat, [1]]
  - [-1, 1, AFF, []]
  - [-1, 1, C2f, [256]]
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 5], 1, Concat, [1]]
  - [-1, 1, AFF, []]
  - [-1, 1, C2f, [128]]
  - [-1, 1, GhostConv, [128, 3, 2]]
  - [[-1, 16], 1, Concat, [1]]
  - [-1, 1, AFF, []]
  - [-1, 1, C2f, [256]]
  - [-1, 1, GhostConv, [256, 3, 2]]
  - [[-1, 12], 1, Concat, [1]]
  - [-1, 1, AFF, []]
  - [-1, 1, C2f, [512]]
  - [[20, 24, 28], 1, Detect, [nc]]
"""


PRETRAINED_WEIGHTS = '/kaggle/input/gsaf-stage3-weights/runs_gsaf_stage3_weights_last.pt'  # Update this path based on your upload

def main():
    print(" Starting GSAF Final Training on Kaggle...")
    
    # 1. Clean validation set first (handles read-only input)
    cleaned_val_path = clean_validation_set(f"{DATASET_ROOT}/val")
    
    # 2. Setup Data YAML with cleaned val path
    setup_data_yaml(cleaned_val_path)
    
    # 2. Setup Model YAML
    with open('gsaf.yaml', 'w') as f:
        f.write(GSAF_YAML)
    
    # 3. Build Model
    print("🏗️ Building architecture from YAML...")
    model = YOLO('gsaf.yaml')
    
    # 4. Load Weights (Transfer Learning)
    if PRETRAINED_WEIGHTS and os.path.exists(PRETRAINED_WEIGHTS):
        print(f" Loading pretrained weights from: {PRETRAINED_WEIGHTS}")
        print("=" * 60)
        try:
            # 4a. Inspect Checkpoint for Epoch Number (FIX: weights_only=False for PyTorch 2.6+)
            ckpt = torch.load(PRETRAINED_WEIGHTS, map_location='cpu', weights_only=False)
            if 'epoch' in ckpt:
                saved_epoch = ckpt['epoch']
                print(f" CHECKPOINT LOADED: Epoch {saved_epoch}")
                print(f"   → Model has learned from {saved_epoch} epochs of prior training!")
            
            # 4b. Load weights into YOLO model
            model = model.load(PRETRAINED_WEIGHTS)
            print(" WEIGHTS LOADED SUCCESSFULLY!")
            print(" Transfer Learning Mode: Using pretrained intelligence")
            print("  Epoch counter resets to 1, but the model retains prior knowledge.")
        except Exception as e:
            print(f" Warning: Could not load weights: {e}")
            print(" Proceeding with training from scratch...")
        print("=" * 60)
    else:
        print(" No pretrained weights found. Training from scratch.")
    
    # 5. Show Model Stats (GFLOPs & Params)
    print("\n Model Statistics (GFLOPs & Parameters):")
    model.info(detailed=True)
    
    # 6. Train
    # Using specific Kaggle settings: 
    # - batch=48 (safe for P100/T4)
    # - epochs=150 (long training for convergence)
    model.train(
        data='data.yaml',
        epochs=150,
        patience=25,
        batch=48,
        imgsz=640,
        project='RDD_Final_Run',
        name='gsaf_combined_balanced',
        optimizer='SGD',  # Explicit optimizer - prevents auto-optimization
        cos_lr=True,
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3.0,
        device=0,
        save=True,
        plots=True,
        amp=True
    )
    print(" Training Complete!")

if __name__ == "__main__":
    main()
