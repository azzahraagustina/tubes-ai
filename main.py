import os
import cv2

from src.preprocessing import resize_and_normalize, apply_median_filter, convert_color_spaces, segment_leaf
from src.feature_extraction import extract_ulbp_features, extract_hsv_stats, fuse_and_save_features
from src.classifier import train_and_evaluate_knn
from src.loader import load_images, show_random_dimensions

def main():
    print("=== Memulai Pipeline Deteksi Penyakit Daun Tomat (KNN) ===")

    dataset_dir = "dataset/train"
    
    classes = ["healthy", "late_blight", "leaf_mold", "yellow_curl"]
    
    image_data_list = []
    
    print("\n[Fase 1-3] Membaca, Preprocessing, dan Ekstraksi Ciri...")
    
    # 1. LOOPING DATASET (Otomatisasi)
    for label_name in classes:
        folder_path = os.path.join(dataset_dir, label_name)
        
        # Melewati folder jika tidak ada
        if not os.path.exists(folder_path):
            print(f"Peringatan: Folder {folder_path} tidak ditemukan!")
            continue
            
        print(f"-> Memproses kelas: {label_name} ...")
        
        for filename in os.listdir(folder_path):
            # Hanya membaca file gambar (mengabaikan file sistem/tersembunyi)
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            img_path = os.path.join(folder_path, filename)
            
            # (Darent's loader is now skipped to prevent O(N^2) loading overhead inside this loop)
            
            image = cv2.imread(img_path)
            if image is None:
                continue
                
            # ==========================================
            # FASE 2: PREPROCESSING (Ratu, Najwa, Disa, Darent)
            # ==========================================
            
            # a. Resize citra (Ratu)
            img_resized = resize_and_normalize(image, target_size=(256, 256))
            
            # b. Reduksi Noise (Najwa)
            img_filtered = apply_median_filter(img_resized, kernel_size=5)
            
            # c. Konversi Ruang Warna (Disa)
            img_hsv, img_gray = convert_color_spaces(img_filtered)
            
            # d. Segmentasi Daun (Darent)
            img_segmented_hsv, img_segmented_gray = segment_leaf(img_hsv, img_gray, img_filtered)
            
            # ==========================================
            # FASE 3: EKSTRAKSI CIRI (Darent & Disa)
            # ==========================================
            
            # a. Fitur Tekstur uLBP (Darent)
            ulbp_features = extract_ulbp_features(img_segmented_gray)
            
            # b. Fitur Warna HSV (Disa)
            hsv_features = extract_hsv_stats(img_segmented_hsv)
            
            # Menyimpan sementara ke dalam dictionary
            image_data_list.append({
                'ulbp': ulbp_features,
                'hsv': hsv_features,
                'label_name': label_name
            })
            
    print(f"\nTotal gambar berhasil diproses: {len(image_data_list)} citra.")
    
    # ==========================================
    # FASE 3 AKHIR: FEATURE FUSION & DATASET
    # ==========================================
    print("\n[Fase 3 Akhir] Menggabungkan fitur dan membuat CSV...")
    csv_filename = "dataset_features.csv"
    fuse_and_save_features(image_data_list, output_csv_name=csv_filename)
    
    # ==========================================
    # FASE 4 & 5: KLASIFIKASI & EVALUASI
    # ==========================================
    print("\n[Fase 4 & 5] Memulai Pelatihan Model KNN dan Evaluasi...")
    train_and_evaluate_knn(csv_path=csv_filename)
    
    print("\n=== Seluruh Proses Telah Selesai! ===")
    print("Silakan cek folder proyek untuk melihat file dataset_features.csv")
    print("dan gambar Confusion Matrix untuk dimasukkan ke laporan (Bab 4).")

if __name__ == "__main__":
    main()