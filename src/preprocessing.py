import cv2
import numpy as np
import os

# CONFIG
DATASET_PATH = "dataset/train"
OUTPUT_PATH = "dataset/segmented"
VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png"
)

# PREPROCESSING FUNCTIONS

def apply_median_filter(image, kernel_size=5):
    """
    Dikerjakan oleh: Najwa
    Tugas Fase 2: Menghilangkan noise (titik-titik mengganggu) pada gambar
    hasil resize dengan cv2.medianBlur, tanpa menghilangkan detail penyakit.
    """
    # Menerapkan median filter (asumsi image sudah di-resize sebelumnya oleh resize_and_normalize)
    filtered_image = cv2.medianBlur(image, kernel_size)
    return filtered_image

def resize_and_normalize(image, target_size=(256, 256)):
    """
    Dibuat oleh: Farhan Kamil Hermansyah
    Fungsi untuk menyeragamkan dimensi citra menjadi 256x256 piksel.
    
    Parameter:
        image (numpy.ndarray): Citra asli (mentah) yang dibaca menggunakan cv2.imread
        target_size (tuple): Ukuran target resolusi (width, height)
        
    Return:
        resized_image (numpy.ndarray): Citra yang ukurannya sudah seragam
    """
    # Mengubah ukuran gambar menggunakan interpolasi standar OpenCV
    resized_image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
     
    # Normalisasi (pembagian / 255.0) sengaja tidak dilakukan di sini 
    # agar fungsi HSV Disa dan fungsi Median Filter Najwa tidak error. 
    # Gambar tetap dipertahankan pada rentang warna 0-255 (uint8).
    
    return resized_image

def convert_color_spaces(image):
    """
    Dibuat oleh: Farhan Kamil Hermansyah
    Fungsi untuk mengubah ruang warna citra BGR menjadi HSV dan Grayscale.
    
    Parameter:
        image (numpy.ndarray): Citra dalam format BGR (setelah di-resize dan difilter)
        
    Return:
        hsv_image (numpy.ndarray): Citra dalam format Hue, Saturation, Value
        gray_image (numpy.ndarray): Citra dalam format Grayscale (hitam putih)
    """
    # 1. Konversi ke HSV (Nantinya digunakan Darent untuk masking warna dan ekstraksi ciri HSV)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 2. Konversi ke Grayscale (Nantinya digunakan Darent untuk ekstraksi ciri tekstur uLBP)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    return hsv_image, gray_image

def segment_leaf(hsv_image, gray_image, img_filtered=None):
    """
    Dibuat oleh: Darent
    Fungsi untuk melakukan segmentasi daun (menghilangkan background) menggunakan ruang warna HSV.
    """
    lower_bound = np.array([10, 30, 30])
    upper_bound = np.array([120, 255, 255])
    mask = cv2.inRange(hsv_image, lower_bound, upper_bound)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    segmented_hsv = cv2.bitwise_and(hsv_image, hsv_image, mask=mask_cleaned)
    segmented_gray = cv2.bitwise_and(gray_image, gray_image, mask=mask_cleaned)
    
    return segmented_hsv, segmented_gray

# PROCESS DATASET
def process_dataset():
    """
    Fungsi tambahan untuk memproses seluruh dataset jika diperlukan secara terpisah.
    """
    total_images = 0
    for class_name in os.listdir(DATASET_PATH):
        class_path = os.path.join(DATASET_PATH, class_name)
        if not os.path.isdir(class_path):
            continue

        print(f"\nMemproses kelas: {class_name}")
        save_folder = os.path.join(OUTPUT_PATH, class_name)
        os.makedirs(save_folder, exist_ok=True)
        count = 0

        for file_name in os.listdir(class_path):
            if not file_name.lower().endswith(VALID_EXTENSIONS):
                continue

            img_path = os.path.join(class_path, file_name)
            image = cv2.imread(img_path)
            if image is None:
                print(f"[ERROR] gagal membaca {file_name}")
                continue

            # 1. Resize & Normalize
            img_resized = resize_and_normalize(image)
            # 2. Terapkan filtering (Najwa)
            filtered_image = apply_median_filter(img_resized)
            # 3. Konversi
            img_hsv, img_gray = convert_color_spaces(filtered_image)
            # 4. Segmentasi daun
            segmented_hsv, segmented_gray = segment_leaf(img_hsv, img_gray)

            save_path = os.path.join(save_folder, file_name)
            # Menyimpan salah satu hasil (misalnya segmented_hsv yang diubah ke BGR untuk dilihat)
            bgr_segmented = cv2.cvtColor(segmented_hsv, cv2.COLOR_HSV2BGR)
            cv2.imwrite(save_path, bgr_segmented)

            count += 1
            total_images += 1
    
    print(f"Selesai! Total {total_images} gambar diproses.")