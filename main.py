# 🚁 İKİ DRONE YANGIN TESPİT SİSTEMİ
import cv2
import numpy as np
from ultralytics import YOLO
import time

print("🚀 SİSTEM BAŞLATILIYOR...")
print("✅ YOLO modeli yükleniyor...")

# Modeli yükle
model = YOLO("yolov8n.pt")

def yangin_tespit_et(resim_yolu):
    """Resimde yangın tespiti yap"""
    # Resmi yükle
    resim = cv2.imread(resim_yolu)

    # Yangın tespiti
    sonuclar = model(resim, conf=0.5)

    yangin_var = False
    if sonuclar[0].boxes is not None:
        for kutu in sonuclar[0].boxes:
            sinif = model.names[int(kutu.cls[0])]
            if sinif in ["fire", "smoke"]:
                yangin_var = True
                print(f"🚨 YANGIN TESPİTİ: {sinif} (%{float(kutu.conf[0])*100:.1f} güven)")

    if yangin_var:
        print("🔴 ACİL DURUM: İtfaiye çağırın (110)")
        return True
    else:
        print("✅ Güvenli: Yangın tespit edilmedi")
        return False

# Test
if __name__ == "__main__":
    print("
🎯 TEST MODU:")
    print("1. Kendi resmini yükle")
    print("2. Örnek resim kullan")

    secim = input("Seçim (1/2): ")

    if secim == "1":
        from google.colab import files
        print("⬆️ Lütfen resim yükleyin...")
        uploaded = files.upload()
        if uploaded:
            resim_yolu = list(uploaded.keys())[0]
            yangin_tespit_et(resim_yolu)
    else:
        # Örnek resim indir
        import urllib.request
        urllib.request.urlretrieve("https://images.unsplash.com/photo-1534088568595-a066f410bcda", "test.jpg")
        yangin_tespit_et("test.jpg")
