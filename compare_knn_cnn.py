import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from src.cnn_classifier import train_and_evaluate_cnn


def evaluate_best_knn(csv_path="dataset_features.csv", k=3, random_state=42):
    df = pd.read_csv(csv_path)
    X = df.drop("Label", axis=1)
    y = df["Label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X_train_scaled, y_train)

    start_time = time.perf_counter()
    y_pred = knn.predict(X_test_scaled)
    elapsed = time.perf_counter() - start_time

    acc = accuracy_score(y_test, y_pred) * 100
    avg_infer_ms = (elapsed / len(X_test)) * 1000
    return {
        "name": f"KNN (K={k})",
        "accuracy": acc,
        "avg_infer_ms": avg_infer_ms,
    }


def main():
    knn_res = evaluate_best_knn(csv_path="dataset_features.csv", k=3, random_state=42)
    cnn_res = train_and_evaluate_cnn(
        data_dir="dataset/train",
        model_path="models/tomato_cnn.pt",
        epochs=10,
        batch_size=16,
        random_state=42,
    )

    summary = pd.DataFrame([
        {
            "Model": knn_res["name"],
            "Akurasi Test (%)": round(knn_res["accuracy"], 2),
            "Inferensi (ms/data)": round(knn_res["avg_infer_ms"], 2),
        },
        {
            "Model": "CNN (MobileNetV2)",
            "Akurasi Test (%)": round(cnn_res["accuracy"], 2),
            "Inferensi (ms/data)": round(cnn_res["avg_infer_ms"], 2),
        },
    ])

    print("\n" + "=" * 55)
    print("PERBANDINGAN AKHIR KNN vs CNN")
    print("=" * 55)
    print(summary.to_string(index=False))

    # Simpan grafik perbandingan akurasi
    plt.figure(figsize=(6, 4))
    bars = plt.bar(summary["Model"], summary["Akurasi Test (%)"])
    plt.ylabel("Akurasi Test (%)")
    plt.title("Perbandingan Akurasi: KNN vs CNN")
    plt.ylim(0, 105)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center")
    plt.tight_layout()
    plt.savefig("knn_vs_cnn_accuracy.png", dpi=300)
    print("\nGrafik disimpan sebagai 'knn_vs_cnn_accuracy.png'")


if __name__ == "__main__":
    main()