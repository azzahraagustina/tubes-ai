import os
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from flask import Flask, render_template, request
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.cnn_classifier import build_cnn_model, get_transforms

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static", exist_ok=True)


def build_knn_model(csv_path="dataset_features.csv", k=3):
    df = pd.read_csv(csv_path)
    X = df.drop("Label", axis=1)
    y = df["Label"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X_scaled, y)
    return knn, scaler, list(X.columns)


def load_cnn_bundle(model_path="models/tomato_cnn.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    classes = checkpoint["classes"]
    img_size = checkpoint.get("img_size", 224)

    model = build_cnn_model(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, val_tf = get_transforms(img_size)
    return model, classes, img_size, val_tf, device


KNN_MODEL, KNN_SCALER, FEATURE_COLS = build_knn_model("dataset_features.csv", k=3)
CNN_MODEL, CNN_CLASSES, CNN_IMG_SIZE, CNN_VAL_TF, CNN_DEVICE = load_cnn_bundle("models/tomato_cnn.pt")


def extract_features_for_knn(image_path):
    """
    Ganti isi fungsi ini dengan pemanggilan fungsi preprocessing + uLBP + HSV
    yang ada di folder src/ proyekmu agar menghasilkan vektor sepanjang len(FEATURE_COLS).
    """
    return np.zeros((1, len(FEATURE_COLS)), dtype=np.float64)


def predict_knn_image(image_path):
    start = time.perf_counter()
    features = extract_features_for_knn(image_path)
    features_scaled = KNN_SCALER.transform(features)

    pred_label = KNN_MODEL.predict(features_scaled)[0]
    probs = KNN_MODEL.predict_proba(features_scaled)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    classes = list(KNN_MODEL.classes_)
    best_prob = float(np.max(probs) * 100)
    prob_dict = {classes[i]: float(probs[i] * 100) for i in range(len(classes))}

    feat_vec = features.flatten().tolist()
    ulbp_len = max(len(feat_vec) - 6, 0)

    return {
        "prediction": str(pred_label),
        "confidence": f"{best_prob:.2f}%",
        "inference_time": f"{elapsed_ms:.2f} ms",
        "probabilities": prob_dict,
        "features_info": {
            "ulbp_length": ulbp_len,
            "hsv_length": min(6, len(feat_vec)),
            "ulbp_full": [round(x, 4) for x in feat_vec[:ulbp_len]],
            "hsv_full": [round(x, 4) for x in feat_vec[ulbp_len:]],
            "combined_full": [round(x, 4) for x in feat_vec],
        },
    }


def predict_cnn_cached(image_path):
    pil_img = Image.open(image_path).convert("RGB")
    tensor = CNN_VAL_TF(pil_img).unsqueeze(0).to(CNN_DEVICE)

    start = time.perf_counter()
    with torch.no_grad():
        logits = CNN_MODEL(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    best_idx = int(np.argmax(probs))
    prob_dict = {CNN_CLASSES[i]: float(probs[i] * 100) for i in range(len(CNN_CLASSES))}

    return {
        "prediction": CNN_CLASSES[best_idx],
        "confidence": f"{probs[best_idx] * 100:.2f}%",
        "inference_time": f"{elapsed_ms:.2f} ms",
        "probabilities": prob_dict,
    }


def get_leaf_mask(rgb_256):
    """Mask sederhana untuk memfokuskan visualisasi pada area daun."""
    hsv = cv2.cvtColor(rgb_256, cv2.COLOR_RGB2HSV)
    # Ambil area yang bukan latar belakang terang/netral pucat
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    mask = ((sat > 25) & (val > 35) & (val < 245)).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if np.sum(mask) < 500:
        return np.ones((256, 256), dtype=np.float32)
    return mask.astype(np.float32)


def make_knn_texture_visual(image_path):
    """Visualisasi pola tekstur & tepi daun untuk KNN."""
    rgb = np.array(Image.open(image_path).convert("RGB").resize((256, 256)))
    mask = get_leaf_mask(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    filtered = cv2.medianBlur(gray, 5)

    gx = cv2.Sobel(filtered, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(filtered, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2) * mask
    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Tampilkan citra abu-abu halus + sorotan tepi/tekstur hijau-emas di atas daun
    base = cv2.cvtColor(cv2.addWeighted(gray, 0.55, mag_norm, 0.45, 0), cv2.COLOR_GRAY2RGB)
    return base


def make_cnn_focus_visual(image_path):
    """Visualisasi peta fokus aktivasi CNN yang diratakan dan difokuskan pada daun."""
    pil_img = Image.open(image_path).convert("RGB")
    rgb_256 = np.array(pil_img.resize((256, 256)))
    mask = get_leaf_mask(rgb_256)

    inp = CNN_VAL_TF(pil_img).unsqueeze(0).to(CNN_DEVICE)
    inp.requires_grad_()

    logits = CNN_MODEL(inp)
    top_idx = int(torch.argmax(logits, dim=1).item())
    score = logits[0, top_idx]
    CNN_MODEL.zero_grad()
    score.backward()

    sal = inp.grad.detach().abs().max(dim=1)[0].squeeze(0).cpu().numpy()
    sal = cv2.resize(sal, (256, 256))
    sal = cv2.GaussianBlur(sal, (21, 21), 0) * mask

    if sal.max() > 0:
        sal_norm = (sal / sal.max() * 255).astype(np.uint8)
    else:
        sal_norm = np.zeros((256, 256), dtype=np.uint8)

    heatmap_bgr = cv2.applyColorMap(sal_norm, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    alpha = (sal_norm.astype(np.float32) / 255.0) * 0.65
    alpha_3 = np.repeat(alpha[:, :, None], 3, axis=2)
    blended = (rgb_256.astype(np.float32) * (1.0 - alpha_3) + heatmap_rgb.astype(np.float32) * alpha_3)
    return np.clip(blended, 0, 255).astype(np.uint8)


def build_side_by_side_comparison_image(
    image_path,
    knn_label,
    knn_conf,
    cnn_label,
    cnn_conf,
    out_path="static/knn_vs_cnn_visual.png",
):
    knn_vis = make_knn_texture_visual(image_path)
    cnn_vis = make_cnn_focus_visual(image_path)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

    axes[0].imshow(knn_vis)
    axes[0].set_title(
        f"KNN (Tekstur & Tepi Daun)\nPred: {knn_label} ({knn_conf})",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].axis("off")

    axes[1].imshow(cnn_vis)
    axes[1].set_title(
        f"CNN MobileNetV2 (Area Aktivasi)\nPred: {cnn_label} ({cnn_conf})",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return "/" + out_path.replace("\\", "/")


@app.route("/")
def landing():
    return render_template("landing.html")


@app.route("/app", methods=["GET", "POST"])
def dashboard():
    evaluation = None
    comparison = None
    steps = {"original": None}
    selected_mode = request.form.get("model_mode", "both")

    if request.method == "POST":
        file = request.files.get("image")
        if file and file.filename:
            save_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(save_path)
            web_img_path = "/" + save_path.replace("\\", "/")
            steps["original"] = web_img_path

            knn_res = predict_knn_image(save_path)
            cnn_res = predict_cnn_cached(save_path)

            if selected_mode == "knn":
                evaluation = knn_res
            elif selected_mode == "cnn":
                evaluation = cnn_res
            else:
                evaluation = cnn_res
                visual_path = build_side_by_side_comparison_image(
                    save_path,
                    knn_res["prediction"],
                    knn_res["confidence"],
                    cnn_res["prediction"],
                    cnn_res["confidence"],
                )
                comparison = {
                    "knn": knn_res,
                    "cnn": cnn_res,
                    "visual_compare": visual_path,
                }

    return render_template(
        "index.html",
        evaluation=evaluation,
        comparison=comparison,
        steps=steps,
        selected_mode=selected_mode,
    )


if __name__ == "__main__":
    app.run(debug=True)