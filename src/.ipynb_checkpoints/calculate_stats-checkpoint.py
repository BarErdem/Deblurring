# src/calculate_stats.py (Doğrulama için güncellenmiş hali)

import torch
from ptflops import get_model_complexity_info
from model import LaKDNet

def calculate_model_stats():
    model = LaKDNet()
    input_resolution = (3, 256, 256)
    
    print("LaKDNet modelinin katman bazında detaylı analizi yapılıyor...")
    
    macs, params = get_model_complexity_info(
        model,
        input_resolution,
        as_strings=True,
        # ### BU DEĞERLERİ True YAP ###
        print_per_layer_stat=True, 
        verbose=True
    )
    
    print("\n" + "-" * 30)
    print("### TOPLAM SONUÇLAR ###")
    print(f"Hesaplama Yoğunluğu (MACs): {macs}")
    print(f"Öğrenilebilir Parametre Sayısı: {params}")
    print("-" * 30)

if __name__ == '__main__':
    calculate_model_stats()