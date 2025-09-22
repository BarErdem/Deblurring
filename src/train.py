
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from model import LaKDNet
from data_loader import GoProDataset
import wandb

from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def main(args):
    """Ana eğitim fonksiyonu. Argümanları parametre olarak alır."""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = LaKDNet()
    model.to(device)

    criterion = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    train_dataset = GoProDataset(root_dir=os.path.join(args.dataset_path, 'train'))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    
    val_dataset = GoProDataset(root_dir=os.path.join(args.dataset_path, 'test'))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    start_epoch = 0
    wandb_run_id = None
    global_step = 0

    if args.resume_checkpoint and os.path.exists(args.resume_checkpoint):
        print(f"'{args.resume_checkpoint}' dosyasından devam ediliyor...")
        checkpoint = torch.load(args.resume_checkpoint, map_location=device)
        try:
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            wandb_run_id = checkpoint.get('wandb_run_id')
            global_step = start_epoch * len(train_loader)
            print(f"Checkpoint yüklendi. Eğitime {start_epoch}. epoch'tan devam edilecek.")
        except KeyError:
            model.load_state_dict(checkpoint)
            print("Eski format checkpoint yüklendi. Model ağırlıkları yüklendi ancak eğitime 1. epoch'tan başlanacak.")
    else:
        print("Yeni bir eğitim başlatılıyor.")

    wandb.init(
        project="deblurring-lakdnet-optimized",
        entity="barer",
        name=args.run_name,
        id=wandb_run_id,
        resume="allow",
        config=vars(args)
    )
    
    print(f"Kullanılacak cihaz: {device}")
    print("Veri setleri ve yükleyiciler hazır.")
    print("Model, kayıp fonksiyonu ve optimize edici hazır.")
    

    print("\nEğitim başlıyor...")
    
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_train_loss = 0
        train_progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Eğitim]")
        
        for blur_batch, sharp_batch in train_progress_bar:
            blur_batch, sharp_batch = blur_batch.to(device), sharp_batch.to(device)
            optimizer.zero_grad()
            outputs = model(blur_batch)
            loss = criterion(outputs, sharp_batch)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
            
            global_step += 1
            train_progress_bar.set_postfix(loss=loss.item())

        avg_train_loss = epoch_train_loss / len(train_loader)
        
        model.eval()
        epoch_val_loss, epoch_psnr, epoch_ssim = 0, 0, 0
        
        with torch.no_grad():
            val_progress_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Doğrulama]")
            for blur_batch, sharp_batch in val_loader:
                blur_batch, sharp_batch = blur_batch.to(device), sharp_batch.to(device)
                outputs = model(blur_batch)
                loss = criterion(outputs, sharp_batch)
                epoch_val_loss += loss.item()

                output_np = outputs.cpu().permute(0, 2, 3, 1).numpy()
                sharp_np = sharp_batch.cpu().permute(0, 2, 3, 1).numpy()
                output_np = np.clip(output_np * 255, 0, 255).astype(np.uint8)
                sharp_np = np.clip(sharp_np * 255, 0, 255).astype(np.uint8)

                for i in range(output_np.shape[0]):
                    epoch_psnr += psnr(sharp_np[i], output_np[i], data_range=255)
                    epoch_ssim += ssim(sharp_np[i], output_np[i], multichannel=True, data_range=255, channel_axis=-1)

        avg_val_loss = epoch_val_loss / len(val_loader)
        avg_psnr = epoch_psnr / len(val_dataset)
        avg_ssim = epoch_ssim / len(val_dataset)
        
        print(f"Epoch {epoch+1}/{args.epochs} -> Eğitim Kaybı: {avg_train_loss:.4f}, Doğrulama Kaybı: {avg_val_loss:.4f}, PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}")

        wandb.log({
            "epoch": epoch + 1,
            "learning_rate": scheduler.get_last_lr()[0],
            "avg_train_loss": avg_train_loss,
            "avg_val_loss": avg_val_loss,
            "avg_psnr": avg_psnr,
            "avg_ssim": avg_ssim
        }, step=global_step)

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'wandb_run_id': wandb.run.id
        }, 'lakdnet_optimized_latest.pth')

        scheduler.step()

    print("\nEğitim tamamlandı.")
    wandb.finish()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LaKDNet için eğitim betiği')
    parser.add_argument('--epochs', type=int, default=100, help='Toplam epoch sayısı')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch boyutu')
    parser.add_argument('--learning_rate', type=float, default=3e-4, help='Öğrenme oranı (Scheduler için başlangıç değeri)')
    parser.add_argument('--dataset_path', type=str, required=True, help='Veri setinin ana klasör yolu')
    parser.add_argument('--num_workers', type=int, default=2, help='Veri yükleme için işlemci çekirdeği sayısı')
    parser.add_argument('--resume_checkpoint', type=str, default=None, help='Kaldığı yerden devam etmek için checkpoint dosyasının yolu')
    parser.add_argument('--run_name', type=str, default=None, help='WandB için özel koşu adı')
    
    args = parser.parse_args()

    main(args)