import os
import numpy as np
import cv2
import pandas as pd

from skimage.feature import local_binary_pattern

def extract_hsv_stats(hsv_segmented_image):
    """
    Dibuat oleh: Farhan Kamil Hermansyah

    Mengekstrak fitur rata-rata (Mean) dan
    Standar Deviasi (Std) dari ruang warna HSV.

    Parameter:
        hsv_segmented_image (numpy.ndarray):
        Citra HSV yang background-nya sudah hitam.

    Return:
        hsv_features (numpy.ndarray):
        Array 1D berisi 6 nilai:
        [H_mean, S_mean, V_mean,
         H_std, S_std, V_std]
    """

    # 1. Pisahkan channel HSV
    h_channel, s_channel, v_channel = cv2.split(
        hsv_segmented_image
    )

    # 2. Buat mask untuk mengabaikan
    # background hitam
    mask = v_channel > 0

    # 3. Hitung Mean
    h_mean = np.mean(
        h_channel[mask]
    ) if np.any(mask) else 0

    s_mean = np.mean(
        s_channel[mask]
    ) if np.any(mask) else 0

    v_mean = np.mean(
        v_channel[mask]
    ) if np.any(mask) else 0

    # 4. Hitung Standard Deviation
    h_std = np.std(
        h_channel[mask]
    ) if np.any(mask) else 0

    s_std = np.std(
        s_channel[mask]
    ) if np.any(mask) else 0

    v_std = np.std(
        v_channel[mask]
    ) if np.any(mask) else 0

    # 5. Gabungkan fitur HSV
    hsv_features = np.array([
        h_mean,
        s_mean,
        v_mean,
        h_std,
        s_std,
        v_std
    ])

    return hsv_features


def extract_ulbp_features(segmented_image):
    """
    Dibuat oleh: Darent Glusefik

    Mengekstrak fitur tekstur menggunakan
    Uniform Local Binary Pattern (uLBP)
    dari citra grayscale.

    Parameter:
        segmented_image (numpy.ndarray):
        Citra hasil segmentasi/background removal.

    Return:
        ulbp_histogram (numpy.ndarray):
        Array 1D histogram tekstur citra daun.
    """

    # 1. Pastikan citra grayscale
    if len(segmented_image.shape) == 3:
        gray_image = cv2.cvtColor(segmented_image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = segmented_image

    # 2. Parameter uLBP
    radius = 1
    n_points = 8 * radius

    # 3. Terapkan Uniform LBP
    ulbp = local_binary_pattern(
        gray_image,
        P=n_points,
        R=radius,
        method="uniform"
    )

    # 4. Hitung histogram tekstur
    ulbp_histogram, _ = np.histogram(
        ulbp.ravel(),
        bins=np.arange(
            0,
            n_points + 3
        ),
        range=(
            0,
            n_points + 2
        )
    )

    # 5. Normalisasi histogram
    ulbp_histogram = ulbp_histogram.astype(
        "float"
    )

    ulbp_histogram /= (
        ulbp_histogram.sum() + 1e-7
    )

    return ulbp_histogram


def fuse_and_save_features(
    image_data_list,
    output_csv_name="dataset_features.csv"
):
    """
    Dibuat oleh: Farhan Kamil Hermansyah

    Menggabungkan fitur uLBP dan HSV,
    melakukan label encoding,
    lalu menyimpannya ke CSV.

    Parameter:
        image_data_list (list of dict):
        Data hasil looping Najwa.

        Contoh:
        {
            'ulbp': [array 10 nilai],
            'hsv': [array 6 nilai],
            'label_name': 'Late Blight'
        }

        output_csv_name (str):
        Nama file CSV output.
    """

    all_rows = []

    for data in image_data_list:
        # 1. FEATURE FUSION: Gabungkan vektor fitur tekstur dan warna
        # numpy.hstack akan menyambungkan [uLBP] + [HSV] menjadi misal 16 kolom
        combined_features = np.hstack((data['ulbp'], data['hsv']))
        
        # 2. Sisipkan nama label (kelas penyakit) di bagian paling akhir vektor
        # Tetap pertahankan format kapital seperti 'Late Blight', 'Leaf Mold', dll.
        row_data = np.append(combined_features, data['label_name'])
        
        # Masukkan baris ini ke list utama
        all_rows.append(row_data)
        
    num_lbp = len(image_data_list[0]['ulbp'])
    num_hsv = len(image_data_list[0]['hsv'])  
    
    col_names = [f"LBP_{i}" for i in range(num_lbp)] + \
                ["H_Mean", "S_Mean", "V_Mean", "H_Std", "S_Std", "V_Std"] + \
                ["Label"]
                
    df = pd.DataFrame(all_rows, columns=col_names)
    
    # Simpan ke CSV tanpa menyimpan index baris
    df.to_csv(output_csv_name, index=False)
    print(f"Data berhasi digabungkan dan disimpan ke: {output_csv_name}")
    print(f"Total data: {df.shape[0]} baris, {df.shape[1]} kolom (termasuk label).")
    
    return df

def process_and_extract_features(dataset_path="dataset/segmented"):
    """
    Dikerjakan oleh: Najwa
    Tugas Fase 3: Looping dataset, ekstraksi fitur (HSV & uLBP), dan pelabelan.
    """
    image_data_list = []
    
    if not os.path.exists(dataset_path):
        print(f"Direktori {dataset_path} tidak ditemukan.")
        return
        
    for class_name in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_path):
            continue
            
        print(f"Mengekstrak fitur untuk kelas: {class_name}...")
        for file_name in os.listdir(class_path):
            if not file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            img_path = os.path.join(class_path, file_name)
            image = cv2.imread(img_path)
            
            if image is None:
                continue
                
            # Konversi BGR ke HSV karena extract_hsv_stats butuh HSV
            hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            hsv_features = extract_hsv_stats(hsv_image)
            
            ulbp_features = extract_ulbp_features(image)
            
            data_dict = {
                'ulbp': ulbp_features,
                'hsv': hsv_features,
                'label_name': class_name
            }
            image_data_list.append(data_dict)
            
    if image_data_list:
        fuse_and_save_features(image_data_list)
    else:
        print("Tidak ada data gambar yang berhasil diproses.")

if __name__ == "__main__":
    process_and_extract_features()

