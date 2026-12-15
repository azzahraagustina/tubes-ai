import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def train_and_evaluate_knn(csv_path="dataset_features.csv"):
    """
    Dibuat oleh: Farhan Kamil Hermansyah
    Fungsi untuk melatih model KNN dengan K=3, 5, 7 dan mengeksekusi evaluasi performa.
    """
    # 1. LOAD DATASET
    print(f"Membaca dataset dari {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Memisahkan fitur (X) dan target label (y)
    X = df.drop('Label', axis=1)
    y = df['Label']
    
    # 2. DATA SPLIT (80% Train, 20% Test)
    # stratify=y memastikan proporsi kelas penyakit di data uji dan latih tetap seimbang
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. FEATURE SCALING (Sangat Penting untuk KNN)
    # Menyeragamkan rentang angka tekstur dan warna agar tidak ada yang mendominasi
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Daftar nilai K yang akan diuji sesuai batasan masalah laporan
    k_values = [3, 5, 7]
    best_k = 0
    best_acc = 0
    
    # Untuk menyimpan hasil evaluasi tiap K
    k_cv_accuracies = []
    k_test_accuracies = []
    
    # 4. SKENARIO PENGUJIAN K=3, 5, 7
    for k in k_values:
        print(f"\n{'='*40}")
        print(f"Mengeksekusi Model KNN dengan K = {k}")
        print(f"{'='*40}")
        
        # Inisialisasi dan Pelatihan Model
        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        
        # Validasi Silang / Cross-Validation (Tugas Najwa)
        print("Menjalankan 5-Fold Cross Validation... (Tugas Najwa)")
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        X_scaled = scaler.fit_transform(X)
        cv_scores = cross_val_score(knn, X_scaled, y, cv=kf, scoring='accuracy')
        print(f"Rata-rata Akurasi CV: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")
        
        knn.fit(X_train_scaled, y_train)
        
        # Prediksi menggunakan data test
        y_pred = knn.predict(X_test_scaled)
        
        # 5. EVALUASI (Fase 5)
        acc = accuracy_score(y_test, y_pred)
        print(f"Akurasi Keseluruhan: {acc * 100:.2f}%\n")
        
        # Menampilkan metrik Precision, Recall, dan F1-Score
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Simpan K terbaik untuk divisualisasikan
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_y_pred = y_pred
            
        k_cv_accuracies.append(cv_scores.mean() * 100)
        k_test_accuracies.append(acc * 100)

    # Menampilkan tabel perbandingan antar K
    print(f"\n{'='*50}")
    print(f"{'KESIMPULAN PERBANDINGAN NILAI K':^50}")
    print(f"{'='*50}")
    print(f"{'Nilai K':<10} | {'Akurasi CV (%)':<20} | {'Akurasi Test (%)':<20}")
    print(f"{'-'*50}")
    for i, k in enumerate(k_values):
        print(f"{k:<10} | {k_cv_accuracies[i]:<20.2f} | {k_test_accuracies[i]:<20.2f}")
    print(f"{'='*50}")

    # Memanggil fungsi untuk menyimpan grafik perbandingan
    generate_k_comparison_plot(k_values, k_cv_accuracies, k_test_accuracies)

    # 6. VISUALISASI CONFUSION MATRIX UNTUK LAPORAN (Fase 5)
    print(f"\nMembuat Confusion Matrix untuk model terbaik (K={best_k})...")
    generate_confusion_matrix(y_test, best_y_pred, classes=knn.classes_, k_val=best_k)


def generate_k_comparison_plot(k_values, cv_acc, test_acc):
    """
    Fungsi bantuan untuk menghasilkan grafik perbandingan Akurasi berdasarkan K
    """
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, cv_acc, marker='o', linestyle='--', color='b', label='CV Accuracy (5-Fold)')
    plt.plot(k_values, test_acc, marker='s', linestyle='-', color='g', label='Test Accuracy')
    
    for i, k in enumerate(k_values):
        plt.text(k, test_acc[i] + 0.5, f"{test_acc[i]:.1f}%", ha='center', color='g')
        plt.text(k, cv_acc[i] - 1.0, f"{cv_acc[i]:.1f}%", ha='center', color='b')
        
    plt.title('Perbandingan Akurasi KNN berdasarkan Nilai K')
    plt.xlabel('Nilai K (Jumlah Tetangga)')
    plt.ylabel('Akurasi (%)')
    plt.xticks(k_values)
    plt.ylim(0, 110)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_filename = "k_comparison_accuracy.png"
    plt.savefig(output_filename, dpi=300)
    print(f"Grafik perbandingan K berhasil disimpan sebagai '{output_filename}'")
    
def generate_confusion_matrix(y_true, y_pred, classes, k_val):
    """
    Fungsi bantuan untuk menghasilkan gambar Confusion Matrix (Gambar 4.2 di Laporan)
    """
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix KNN (K={k_val})')
    plt.ylabel('Label Sebenarnya (True)')
    plt.xlabel('Label Prediksi (Predicted)')
    plt.tight_layout()
    
    # Simpan gambar langsung ke folder (siap di-insert ke docx)
    output_filename = f"confusion_matrix_k{k_val}.png"
    plt.savefig(output_filename, dpi=300)
    print(f"Grafik berhasil disimpan sebagai '{output_filename}'")
    # plt.show()
    
def check_misclassification(
    y_true,
    y_pred,
    image_names=None
):
    """
    Dibuat oleh:
    Darent Glusefik & Disa

    Fungsi untuk mendeteksi
    data yang salah diklasifikasikan
    oleh model.

    Parameter:
    ----------
    y_true : array-like
        Label asli.

    y_pred : array-like
        Label hasil prediksi model.

    image_names : list
        Nama file gambar (opsional).

    Return:
    -------
    misclassified_df : DataFrame
        Tabel misklasifikasi.
    """

    misclassified_data = []

    for i in range(len(y_true)):

        if y_true[i] != y_pred[i]:

            row = {
                "index": i,
                "label_asli": y_true[i],
                "prediksi_model": y_pred[i]
            }

            # kalau nama file tersedia
            if image_names is not None:
                row["nama_file"] = (
                    image_names[i]
                )

            misclassified_data.append(
                row
            )

    misclassified_df = (
        pd.DataFrame(
            misclassified_data
        )
    )

    print("\n===== HASIL MISKLASIFIKASI =====")

    if misclassified_df.empty:

        print(
            "Tidak ada gambar "
            "yang salah klasifikasi."
        )

    else:

        print(
            f"Jumlah misklasifikasi: "
            f"{len(misclassified_df)}"
        )

        print(
            misclassified_df
        )

    return misclassified_df
