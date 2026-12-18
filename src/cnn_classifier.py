import os
import time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def get_transforms(img_size=224):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def build_cnn_model(num_classes, pretrained=True):
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def train_and_evaluate_cnn(
    data_dir="dataset/train",
    model_path="models/tomato_cnn.pt",
    epochs=10,
    batch_size=16,
    lr=1e-3,
    img_size=224,
    random_state=42,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf, val_tf = get_transforms(img_size)

    full_dataset_train = datasets.ImageFolder(root=data_dir, transform=train_tf)
    full_dataset_val = datasets.ImageFolder(root=data_dir, transform=val_tf)

    targets = full_dataset_train.targets
    indices = np.arange(len(targets))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=random_state, stratify=targets
    )

    train_loader = DataLoader(Subset(full_dataset_train, train_idx), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(Subset(full_dataset_val, test_idx), batch_size=batch_size, shuffle=False)

    class_names = full_dataset_train.classes
    model = build_cnn_model(num_classes=len(class_names), pretrained=True).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        train_loss = running_loss / len(train_idx)

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                y_pred.extend(preds)
                y_true.extend(labels.numpy())

        acc = accuracy_score(y_true, y_pred)
        print(f"Epoch [{epoch}/{epochs}] - Loss: {train_loss:.4f} - Val/Test Acc: {acc*100:.2f}%")

        if acc >= best_acc:
            best_acc = acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": class_names,
                "img_size": img_size,
            }, model_path)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true, y_pred = [], []
    start_time = time.perf_counter()
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())
    elapsed = time.perf_counter() - start_time
    avg_infer_ms = (elapsed / len(test_idx)) * 1000

    acc = accuracy_score(y_true, y_pred)
    print("\n=== HASIL EVALUASI CNN ===")
    print(f"Akurasi Test Terbaik: {acc*100:.2f}%")
    print(f"Rata-rata Waktu Inferensi: {avg_infer_ms:.2f} ms/gambar")
    print(classification_report(y_true, y_pred, target_names=class_names))
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": acc * 100,
        "avg_infer_ms": avg_infer_ms,
        "classes": class_names,
        "confusion_matrix": cm,
        "model_path": model_path,
    }


def predict_single_image_cnn(image_path, model_path="models/tomato_cnn.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    classes = checkpoint["classes"]
    img_size = checkpoint.get("img_size", 224)

    model = build_cnn_model(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, val_tf = get_transforms(img_size)
    img = Image.open(image_path).convert("RGB")
    tensor = val_tf(img).unsqueeze(0).to(device)

    start = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    best_idx = int(np.argmax(probs))
    prob_dict = {classes[i]: float(probs[i] * 100) for i in range(len(classes))}

    return {
        "prediction": classes[best_idx],
        "confidence": f"{probs[best_idx] * 100:.2f}%",
        "inference_time": f"{elapsed_ms:.2f} ms",
        "probabilities": prob_dict,
    }