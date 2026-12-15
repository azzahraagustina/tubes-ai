from flask import Flask, render_template, request
import os
import cv2
import time

# Import dummy/existing functions dari src
# Jika ada function yang belum ada, biarkan saja sesuai request: "untuk bagian function yang belum ada biarkan saja dulujangan dibuatkan"
try:
    from src.preprocessing import resize_and_normalize
except ImportError:
    resize_and_normalize = None

try:
    from src.preprocessing import apply_median_filter
except ImportError:
    apply_median_filter = None

try:
    from src.preprocessing import convert_color_spaces
except ImportError:
    convert_color_spaces = None

try:
    from src.preprocessing import segment_leaf
except ImportError:
    segment_leaf = None

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['STEPS_FOLDER'] = 'static/steps'

# Memastikan folder upload & steps tersedia
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['STEPS_FOLDER'], exist_ok=True)

# Konfigurasi Parameter K untuk KNN
CONFIG_K_VALUE = 3

GLOBAL_MODEL_INFO = None

def get_model_info():
    global GLOBAL_MODEL_INFO
    if GLOBAL_MODEL_INFO is not None:
        return GLOBAL_MODEL_INFO
        
    try:
        import os
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        if not os.path.exists("dataset_features.csv"):
            return None
            
        df = pd.read_csv("dataset_features.csv")
        X = df.drop('Label', axis=1)
        y = df['Label']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        knn = KNeighborsClassifier(n_neighbors=CONFIG_K_VALUE, metric='euclidean')
        knn.fit(X_train_scaled, y_train)
        y_pred = knn.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        
        GLOBAL_MODEL_INFO = {
            'accuracy': f"{acc * 100:.2f}%",
            'precision': f"{prec * 100:.2f}%",
            'recall': f"{rec * 100:.2f}%",
            'f1_score': f"{f1 * 100:.2f}%",
            'total_data': len(df),
            'algorithm': 'K-Nearest Neighbors (KNN)',
            'k_value': CONFIG_K_VALUE,
            'distance_metric': 'Euclidean',
            'features': 'uLBP (Texture) & HSV (Color)'
        }
        return GLOBAL_MODEL_INFO
    except Exception as e:
        print("Error getting model info:", e)
        return None

@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/app', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'image' not in request.files:
            return "No image uploaded", 400
        
        file = request.files['image']
        if file.filename == '':
            return "No selected file", 400
            
        if file:
            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Membaca gambar menggunakan OpenCV
            image = cv2.imread(filepath)
            if image is None:
                return "Invalid image", 400
            
            # Dictionary untuk menyimpan path gambar hasil tiap tahapan
            steps = {
                'original': filepath
            }
            
            # ==========================================
            # FASE 2: PREPROCESSING 
            # ==========================================
            img_resized = image
            if resize_and_normalize:
                try:
                    img_resized = resize_and_normalize(image, target_size=(256, 256))
                    resized_path = os.path.join(app.config['STEPS_FOLDER'], f"resized_{filename}")
                    cv2.imwrite(resized_path, img_resized)
                    steps['resized'] = resized_path
                except Exception as e:
                    print("Error at resize_and_normalize:", e)
            
            img_filtered = img_resized
            if apply_median_filter:
                try:
                    img_filtered = apply_median_filter(img_resized, kernel_size=5)
                    filtered_path = os.path.join(app.config['STEPS_FOLDER'], f"filtered_{filename}")
                    cv2.imwrite(filtered_path, img_filtered)
                    steps['filtered'] = filtered_path
                except Exception as e:
                    print("Error at apply_median_filter:", e)
            
            img_hsv = None
            img_gray = None
            if convert_color_spaces:
                try:
                    img_hsv, img_gray = convert_color_spaces(img_filtered)
                    hsv_path = os.path.join(app.config['STEPS_FOLDER'], f"hsv_{filename}")
                    gray_path = os.path.join(app.config['STEPS_FOLDER'], f"gray_{filename}")
                    cv2.imwrite(hsv_path, img_hsv)
                    cv2.imwrite(gray_path, img_gray)
                    steps['hsv'] = hsv_path
                    steps['gray'] = gray_path
                except Exception as e:
                    print("Error at convert_color_spaces:", e)
            
            if segment_leaf and img_hsv is not None and img_gray is not None:
                try:
                    img_segmented_hsv, img_segmented_gray = segment_leaf(img_hsv, img_gray)
                    seg_hsv_path = os.path.join(app.config['STEPS_FOLDER'], f"seg_hsv_{filename}")
                    seg_gray_path = os.path.join(app.config['STEPS_FOLDER'], f"seg_gray_{filename}")
                    cv2.imwrite(seg_hsv_path, img_segmented_hsv)
                    cv2.imwrite(seg_gray_path, img_segmented_gray)
                    steps['segmented_hsv'] = seg_hsv_path
                    steps['segmented_gray'] = seg_gray_path
                    
                    # TAMBAHAN UNTUK VISUALISASI uLBP (Tekstur)
                    try:
                        from skimage.feature import local_binary_pattern
                        import numpy as np
                        # Pastikan format citra 2D (grayscale) untuk LBP
                        if len(img_segmented_gray.shape) == 3:
                            gray_for_lbp = cv2.cvtColor(img_segmented_gray, cv2.COLOR_BGR2GRAY)
                        else:
                            gray_for_lbp = img_segmented_gray
                            
                        # Ekstraksi citra tekstur
                        radius = 1
                        n_points = 8 * radius
                        ulbp_img = local_binary_pattern(gray_for_lbp, P=n_points, R=radius, method="uniform")
                        
                        # Normalisasi skala warna menjadi 0-255 untuk disimpan sebagai gambar
                        ulbp_visual = (ulbp_img / ulbp_img.max() * 255).astype(np.uint8)
                        
                        ulbp_path = os.path.join(app.config['STEPS_FOLDER'], f"ulbp_vis_{filename}")
                        cv2.imwrite(ulbp_path, ulbp_visual)
                        steps['ulbp_visual'] = ulbp_path
                    except Exception as e:
                        print("Error generating uLBP visual:", e)
                        
                except Exception as e:
                    print("Error at segment_leaf:", e)
            
            # ==========================================
            # FASE 3 & 4: FEATURE EXTRACTION & KLApySIFIKASI
            # ==========================================
            evaluation_results = None
            
            try:
                from src.feature_extraction import extract_hsv_stats, extract_ulbp_features
                import numpy as np
                import pandas as pd
                from sklearn.preprocessing import StandardScaler
                from sklearn.neighbors import KNeighborsClassifier
                
                if 'segmented_hsv' in steps and 'segmented_gray' in steps:
                    print("Mengekstrak fitur...")
                    hsv_feat = extract_hsv_stats(img_segmented_hsv)
                    ulbp_feat = extract_ulbp_features(img_segmented_gray)
                    
                    combined_features = np.hstack((ulbp_feat, hsv_feat))
                    
                    # Cek apakah dataset exist
                    if os.path.exists("dataset_features.csv"):
                        print("Melatih model KNN untuk prediksi...")
                        df = pd.read_csv("dataset_features.csv")
                        X = df.drop('Label', axis=1)
                        y = df['Label']
                        
                        scaler = StandardScaler()
                        X_scaled = scaler.fit_transform(X)
                        
                        knn = KNeighborsClassifier(n_neighbors=CONFIG_K_VALUE, metric='euclidean')
                        knn.fit(X_scaled, y)
                        
                        X_new_scaled = scaler.transform([combined_features])
                        
                        start_inf = time.time()
                        prediction = knn.predict(X_new_scaled)[0]
                        probs = knn.predict_proba(X_new_scaled)[0]
                        end_inf = time.time()
                        
                        inference_time = (end_inf - start_inf) * 1000  # ms
                        confidence = f"{max(probs) * 100:.2f}%"
                        
                        classes = knn.classes_
                        prob_dict = {str(classes[i]): float(probs[i]*100) for i in range(len(classes))}
                        
                        evaluation_results = {
                            'prediction': prediction,
                            'confidence': confidence,
                            'probabilities': prob_dict,
                            'inference_time': f"{inference_time:.2f} ms",
                            'features_info': {
                                'ulbp_full': [round(float(x), 4) for x in ulbp_feat],
                                'ulbp_length': len(ulbp_feat),
                                'hsv_full': [round(float(x), 4) for x in hsv_feat],
                                'hsv_length': len(hsv_feat),
                                'combined_full': [round(float(x), 4) for x in combined_features]
                            }
                        }
                    else:
                        evaluation_results = {
                            'prediction': 'Error: dataset_features.csv tidak ditemukan!',
                            'confidence': 'Silakan jalankan main.py untuk mengekstrak fitur dataset'
                        }
            except Exception as e:
                print("Error at feature extraction or classification:", e)
                evaluation_results = {
                    'prediction': f'Error ({str(e)})',
                    'confidence': '-'
                }
            
            return render_template('index.html', steps=steps, evaluation=evaluation_results, model_info=get_model_info())
            
    return render_template('index.html', steps=None, evaluation=None, model_info=get_model_info())

if __name__ == '__main__':
    app.run(debug=True)
