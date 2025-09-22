import gradio as gr
import torch
import numpy as np
import sys
from PIL import Image
from torchvision.transforms.functional import to_tensor
import cv2

sys.path.append('src')
from model import LaKDNet

MODEL_PATH = "models/lakdnet_optimized_latest_freq.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Model yükleniyor...")
model = LaKDNet()
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(DEVICE)
model.eval()
print(f"Model başarıyla {DEVICE} üzerine yüklendi.")

def deblur_image(input_img: np.ndarray):
    """
    Görüntüyü modele göndermeden önce boyutlarını kontrol eder ve
    her zaman modelle uyumlu hale getirir.
    """
    h, w, _ = input_img.shape
    
    MAX_PIXELS = 1280 * 720
    if h * w > MAX_PIXELS:
        scale_factor = (MAX_PIXELS / (h * w)) ** 0.5
        h = int(h * scale_factor)
        w = int(w * scale_factor)
        print(f"Görüntü çok büyük. Boyut ({w}x{h}) civarına indiriliyor...")

    if h % 16 != 0 or w % 16 != 0:
        new_h = (h // 16) * 16
        new_w = (w // 16) * 16
        print(f"Model uyumluluğu için boyut ({new_w}x{new_h}) olarak ayarlanıyor...")
        input_img = cv2.resize(input_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    print("Görüntü işleniyor...")

    img_tensor = to_tensor(input_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output_tensor = model(img_tensor)

    print("İşlem tamamlandı.")
    
    output_image = output_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()
    output_image = np.clip(output_image * 255.0, 0, 255).astype(np.uint8)
    return output_image

def process_example(blurry_img_path, sharp_img_path):
    """Sadece gr.Examples tarafından kullanılacak fonksiyon."""
    blurry_img = np.array(Image.open(blurry_img_path).convert("RGB"))
    sharp_img = np.array(Image.open(sharp_img_path).convert("RGB"))
    deblurred_img = deblur_image(blurry_img)
    return blurry_img, deblurred_img, sharp_img

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # LaKDNet ile Frekans Destekli Görüntü Netleştirme
        Bulanık bir fotoğraf yükleyerek proje modelini test edebilirsiniz.
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            manual_input = gr.Image(type="numpy", image_mode="RGB", label="Bulanık Fotoğraf Yükleyin")
            manual_submit_btn = gr.Button("Netleştir!", variant="primary")
        with gr.Column(scale=1):
            manual_output = gr.Image(type="numpy", label="Netleştirilmiş Sonuç")

    manual_submit_btn.click(fn=deblur_image, inputs=manual_input, outputs=manual_output, show_progress="full")

    gr.Markdown("### Karşılaştırmalı Örnekler")

    example_blurry_path = gr.Textbox(visible=False)
    example_sharp_path = gr.Textbox(visible=False)

    with gr.Row():
        example_blurry_output = gr.Image(label="Örnek Girdi (Bulanık)")
        example_deblurred_output = gr.Image(label="Model Çıktısı")
        example_sharp_output = gr.Image(label="Orijinal (Net)")

    gr.Examples(
        examples=[
            ["examples/blurry/000026.png", "examples/sharp/000026.png"],
            ["examples/blurry/003082.png", "examples/sharp/003082.png"],
            ["examples/blurry/000181.png", "examples/sharp/000181.png"],
            ["examples/blurry/000001.png", "examples/sharp/000001.png"],
            ["examples/blurry/000042.png", "examples/sharp/000042.png"]
        ],
        inputs=[example_blurry_path, example_sharp_path],
        outputs=[example_blurry_output, example_deblurred_output, example_sharp_output],
        fn=process_example,
        cache_examples=True
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=True)