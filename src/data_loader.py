import os
import torch
from torch.utils.data import Dataset
from pathlib import Path
import cv2
import numpy as np
import random 

class GoProDataset(Dataset):
    """GoPro veri setini yüklemek için özel Dataset sınıfı."""
    
    def __init__(self, root_dir, patch_size=256, transform=None): 
        self.root_dir = Path(root_dir)
        self.patch_size = patch_size 
        self.transform = transform
        self.image_pairs = []

        scene_folders = sorted([d for d in self.root_dir.iterdir() if d.is_dir()])
        
        for scene in scene_folders:
            blur_path = scene / 'blur'
            sharp_path = scene / 'sharp'
            
            blur_images = sorted(os.listdir(blur_path))
            sharp_images = sorted(os.listdir(sharp_path))
            
            for blur_img_name, sharp_img_name in zip(blur_images, sharp_images):
                self.image_pairs.append(
                    (blur_path / blur_img_name, sharp_path / sharp_img_name)
                )

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        blur_img_path, sharp_img_path = self.image_pairs[idx]
        
        blur_image = cv2.imread(str(blur_img_path))
        sharp_image = cv2.imread(str(sharp_img_path))
        
        blur_image_rgb = cv2.cvtColor(blur_image, cv2.COLOR_BGR2RGB)
        sharp_image_rgb = cv2.cvtColor(sharp_image, cv2.COLOR_BGR2RGB)

        H, W, _ = blur_image_rgb.shape
        
        rand_h = random.randint(0, H - self.patch_size)
        rand_w = random.randint(0, W - self.patch_size)
        
        blur_patch = blur_image_rgb[rand_h:rand_h + self.patch_size, rand_w:rand_w + self.patch_size, :]
        sharp_patch = sharp_image_rgb[rand_h:rand_h + self.patch_size, rand_w:rand_w + self.patch_size, :]

        blur_tensor = torch.from_numpy(blur_patch).float().div(255.0).permute(2, 0, 1)
        sharp_tensor = torch.from_numpy(sharp_patch).float().div(255.0).permute(2, 0, 1)
        
        if self.transform:
            blur_tensor = self.transform(blur_tensor)
            sharp_tensor = self.transform(sharp_tensor)
            
        return blur_tensor, sharp_tensor