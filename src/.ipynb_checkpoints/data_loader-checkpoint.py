import os
import torch
from torch.utils.data import Dataset
from pathlib import Path
import cv2
import numpy as np

class GoProDataset(Dataset):
    """GoPro veri setini yüklemek için özel Dataset sınıfı."""
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): 'train' veya 'test' klasörünün yolu.
            transform (callable, optional): Örneklere uygulanacak opsiyonel dönüşümler.
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_pairs = []

        # root_dir içindeki tüm sahne klasörlerini bul
        scene_folders = sorted([d for d in self.root_dir.iterdir() if d.is_dir()])
        
        # Her bir sahne klasörünün içini gez
        for scene in scene_folders:
            blur_path = scene / 'blur'
            sharp_path = scene / 'sharp'
            
            # O sahnedeki bulanık ve net görüntülerin listesini al ve sırala
            blur_images = sorted(os.listdir(blur_path))
            sharp_images = sorted(os.listdir(sharp_path))
            
            # Görüntüleri eşleştir ve ana listeye ekle
            for blur_img_name, sharp_img_name in zip(blur_images, sharp_images):
                self.image_pairs.append(
                    (blur_path / blur_img_name, sharp_path / sharp_img_name)
                )

    def __len__(self):
        """Veri setindeki toplam örnek sayısını döndürür."""
        return len(self.image_pairs)

    def __getitem__(self, idx):
        """Verilen indeksteki bir adet bulanık ve net görüntü çiftini yükler ve döndürür."""
        
        # 1. Adım: İstenen indeksteki görüntü çiftinin yollarını al
        blur_img_path, sharp_img_path = self.image_pairs[idx]
        
        # 2. Adım: Görüntüleri diskten oku
        blur_image = cv2.imread(str(blur_img_path))
        sharp_image = cv2.imread(str(sharp_img_path))
        
        # 3. Adım: Renk kanallarını BGR'dan RGB'ye çevir
        blur_image_rgb = cv2.cvtColor(blur_image, cv2.COLOR_BGR2RGB)
        sharp_image_rgb = cv2.cvtColor(sharp_image, cv2.COLOR_BGR2RGB)
        
        # 4. Adım: Görüntüleri PyTorch tensörlerine dönüştür
        # a) NumPy dizisini PyTorch tensörüne çevir
        # b) Piksel değerlerini 0-1 aralığına normalize et (float'a çevirip 255'e bölerek)
        # c) Boyut sırasını (H, W, C) -> (C, H, W) olarak değiştir. PyTorch bu sırayı bekler.
        blur_tensor = torch.from_numpy(blur_image_rgb).float().div(255.0).permute(2, 0, 1)
        sharp_tensor = torch.from_numpy(sharp_image_rgb).float().div(255.0).permute(2, 0, 1)
        
        # Opsiyonel transformlar varsa uygula (şimdilik kullanmıyoruz)
        if self.transform:
            blur_tensor = self.transform(blur_tensor)
            sharp_tensor = self.transform(sharp_tensor)
            
        # Son olarak, bulanık ve net tensör çiftini döndür
        return blur_tensor, sharp_tensor