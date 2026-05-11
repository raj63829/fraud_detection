"""
cnn_engine.py — CNN + OpenCV satellite image analysis engine.
Uses TensorFlow/Keras if available, falls back to sklearn SVM.
Uses OpenCV for image differencing; falls back to Pillow.
"""

import os
import io
import base64
import numpy as np
import warnings
warnings.filterwarnings('ignore')

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models_saved')
SATELLITE_DIR = os.path.join(BASE_DIR, 'dataset', 'satellite_images')
UPLOAD_DIR = os.path.join(BASE_DIR, 'media', 'satellite_uploads')

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(UPLOAD_DIR,  exist_ok=True)
os.makedirs(os.path.join(SATELLITE_DIR, 'before'), exist_ok=True)
os.makedirs(os.path.join(SATELLITE_DIR, 'after'),  exist_ok=True)

CNN_H5_PATH     = os.path.join(MODELS_DIR, 'disaster_cnn.h5')
CNN_SKLEARN_PATH = os.path.join(MODELS_DIR, 'disaster_cnn_sklearn.pkl')
IMG_SIZE        = (64, 64)
DAMAGE_CLASSES  = ['flood_damage', 'fire_damage', 'earthquake_damage', 'no_damage']


# ─── SYNTHETIC IMAGE GENERATION ──────────────────────────────────────────────

def _make_patch(w, h, dtype='normal'):
    """Create a synthetic landscape patch with PIL."""
    from PIL import Image, ImageFilter
    import random
    img = Image.new('RGB', (w, h))
    px  = img.load()
    for y in range(h):
        for x in range(w):
            if dtype == 'normal':
                r = random.randint(30, 80);  g = random.randint(100, 180); b = random.randint(20, 60)
            elif dtype == 'flood':
                if y > h // 2:
                    r = random.randint(20, 60);  g = random.randint(60, 120);  b = random.randint(150, 220)
                else:
                    r = random.randint(30, 80);  g = random.randint(80, 150);  b = random.randint(100, 180)
            elif dtype == 'fire':
                z = (x + y) % 50
                if z < 20:
                    r = random.randint(150, 220); g = random.randint(50, 100);  b = random.randint(0, 30)
                elif z < 35:
                    r = random.randint(80, 130);  g = random.randint(30, 60);   b = random.randint(10, 30)
                else:
                    r = random.randint(20, 50);   g = random.randint(20, 50);   b = random.randint(20, 50)
            elif dtype == 'earthquake':
                v = random.randint(60, 180); n = random.randint(-30, 30)
                r = g = b = max(0, min(255, v + n))
            else:
                r = g = b = 128
            px[x, y] = (r, g, b)
    return img.filter(ImageFilter.GaussianBlur(radius=1))


def generate_sample_images():
    """Create synthetic before/after satellite images if folders are empty."""
    before_dir = os.path.join(SATELLITE_DIR, 'before')
    after_dir  = os.path.join(SATELLITE_DIR, 'after')
    scenarios  = [
        ('flood',      'flood_karnataka_1'),
        ('flood',      'flood_assam_2'),
        ('fire',       'wildfire_rajasthan_1'),
        ('fire',       'wildfire_maharashtra_2'),
        ('earthquake', 'quake_gujarat_1'),
        ('earthquake', 'quake_uttarakhand_2'),
    ]
    generated = []
    for dtype, name in scenarios:
        fname = f"{name}.jpg"
        bp = os.path.join(before_dir, fname)
        ap = os.path.join(after_dir,  fname)
        if not os.path.exists(bp):
            _make_patch(256, 256, dtype='normal').save(bp, 'JPEG', quality=90)
        if not os.path.exists(ap):
            _make_patch(256, 256, dtype=dtype).save(ap, 'JPEG', quality=90)
        generated.append({'name': fname, 'disaster': dtype,
                          'before': bp, 'after': ap})
    return generated


def get_sample_pairs():
    """Return list of matching before/after image filenames."""
    bd = os.path.join(SATELLITE_DIR, 'before')
    ad = os.path.join(SATELLITE_DIR, 'after')
    if not (os.path.exists(bd) and os.path.exists(ad)):
        return []
    common = set(os.listdir(bd)) & set(os.listdir(ad))
    return [{'name': f,
             'before': os.path.join(bd, f),
             'after':  os.path.join(ad, f)} for f in sorted(common)]


# ─── OPENCV IMAGE ANALYSIS ────────────────────────────────────────────────────

def _img_to_b64_cv(arr):
    import cv2
    _, buf = cv2.imencode('.jpg', arr)
    return base64.b64encode(buf).decode('utf-8')


def _img_to_b64_pil(img):
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def analyze_image_pair(before_path, after_path):
    """Diff two satellite images. Uses OpenCV if available, else Pillow."""
    try:
        import cv2
        return _analyze_cv2(before_path, after_path)
    except ImportError:
        return _analyze_pillow(before_path, after_path)
    except Exception as e:
        return {'success': False, 'error': str(e)}


def _analyze_cv2(before_path, after_path):
    import cv2
    W, H = 256, 256
    before = cv2.resize(cv2.imread(before_path), (W, H))
    after  = cv2.resize(cv2.imread(after_path),  (W, H))
    if before is None or after is None:
        return {'success': False, 'error': 'Could not read image files.'}

    gray_b = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    gray_a = cv2.cvtColor(after,  cv2.COLOR_BGR2GRAY)
    diff   = cv2.absdiff(gray_b, gray_a)
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    damage_pct = round(float(np.sum(thresh > 0)) / (W * H) * 100, 2)
    heatmap    = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
    blend      = cv2.addWeighted(after, 0.55, heatmap, 0.45, 0)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated   = after.copy()
    big = [c for c in contours if cv2.contourArea(c) > 50]
    for c in big[:12]:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 0, 255), 2)

    return {
        'success': True,
        'damage_percentage': damage_pct,
        'affected_regions': len(big),
        'diff_heatmap':  _img_to_b64_cv(heatmap),
        'blend_heatmap': _img_to_b64_cv(blend),
        'annotated':     _img_to_b64_cv(annotated),
        'before_b64':    _img_to_b64_cv(before),
        'after_b64':     _img_to_b64_cv(after),
        'backend': 'opencv',
    }


def _analyze_pillow(before_path, after_path):
    from PIL import Image, ImageChops, ImageEnhance
    before = Image.open(before_path).convert('RGB').resize((256, 256))
    after  = Image.open(after_path).convert('RGB').resize((256, 256))
    diff   = ImageChops.difference(before, after)
    enhanced = ImageEnhance.Brightness(diff).enhance(4.0)
    arr = np.array(diff)
    damage_pct = min(round(float(np.mean(arr) / 255 * 300), 2), 99.0)
    blend = Image.blend(after, enhanced, 0.5)
    return {
        'success': True,
        'damage_percentage': damage_pct,
        'affected_regions': max(1, int(damage_pct / 10)),
        'diff_heatmap':  _img_to_b64_pil(enhanced),
        'blend_heatmap': _img_to_b64_pil(blend),
        'annotated':     _img_to_b64_pil(after),
        'before_b64':    _img_to_b64_pil(before),
        'after_b64':     _img_to_b64_pil(after),
        'backend': 'pillow',
    }


# ─── TRAINING DATA ────────────────────────────────────────────────────────────

def _generate_training_data(n=150):
    dtype_map = {
        0: 'flood', 1: 'fire', 2: 'earthquake', 3: 'normal'
    }
    X, y = [], []
    for label, dtype in dtype_map.items():
        for _ in range(n):
            arr = np.array(_make_patch(*IMG_SIZE, dtype=dtype), dtype=np.float32) / 255.0
            X.append(arr)
            y.append(label)
    X = np.array(X); y = np.array(y)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


# ─── CNN TRAINING ─────────────────────────────────────────────────────────────

def train_cnn():
    """Train CNN. Uses TensorFlow if available, else sklearn SVM fallback."""
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models

        X, y = _generate_training_data(150)
        split = int(0.8 * len(X))
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        model = models.Sequential([
            layers.Input(shape=(*IMG_SIZE, 3)),
            layers.Conv2D(32, (3,3), activation='relu', padding='same'),
            layers.MaxPooling2D(),
            layers.Conv2D(64, (3,3), activation='relu', padding='same'),
            layers.MaxPooling2D(),
            layers.Conv2D(128, (3,3), activation='relu', padding='same'),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.4),
            layers.Dense(len(DAMAGE_CLASSES), activation='softmax'),
        ])
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

        history = model.fit(X_tr, y_tr,
                            validation_data=(X_te, y_te),
                            epochs=10, batch_size=32, verbose=0)
        model.save(CNN_H5_PATH)
        _, acc = model.evaluate(X_te, y_te, verbose=0)

        return {
            'success': True, 'backend': 'tensorflow',
            'accuracy': round(acc * 100, 2),
            'classes': DAMAGE_CLASSES,
            'history': {
                'accuracy':     [round(v*100,2) for v in history.history.get('accuracy', [])],
                'val_accuracy': [round(v*100,2) for v in history.history.get('val_accuracy', [])],
            }
        }
    except ImportError:
        return _train_sklearn_fallback()
    except Exception as e:
        return {'success': False, 'error': str(e)}


def _train_sklearn_fallback():
    import joblib
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score

    X, y = _generate_training_data(100)
    X_flat = X.reshape(len(X), -1)
    split  = int(0.8 * len(X_flat))
    X_tr, X_te = X_flat[:split], X_flat[split:]
    y_tr, y_te = y[:split], y[split:]

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)

    clf = SVC(kernel='rbf', probability=True, random_state=42)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    joblib.dump({'model': clf, 'scaler': sc, 'classes': DAMAGE_CLASSES}, CNN_SKLEARN_PATH)

    return {
        'success': True, 'backend': 'sklearn_svm',
        'accuracy': round(acc * 100, 2),
        'classes': DAMAGE_CLASSES,
        'history': {'accuracy': [round(acc*100,2)], 'val_accuracy': [round(acc*100,2)]}
    }


# ─── CNN INFERENCE ────────────────────────────────────────────────────────────

def classify_damage(image_path):
    """Classify satellite image damage. Returns dict with class, confidence, probs."""
    try:
        from PIL import Image
        arr = np.array(
            Image.open(image_path).convert('RGB').resize(IMG_SIZE),
            dtype=np.float32) / 255.0

        # Try TF model
        if os.path.exists(CNN_H5_PATH):
            try:
                import tensorflow as tf
                model = tf.keras.models.load_model(CNN_H5_PATH)
                pred  = model.predict(arr[np.newaxis], verbose=0)[0]
                idx   = int(np.argmax(pred))
                return {
                    'success': True,
                    'class':   DAMAGE_CLASSES[idx],
                    'class_display': DAMAGE_CLASSES[idx].replace('_', ' ').title(),
                    'confidence':    round(float(pred[idx]) * 100, 1),
                    'probabilities': {DAMAGE_CLASSES[i]: round(float(p)*100,1)
                                      for i, p in enumerate(pred)},
                    'backend': 'tensorflow',
                }
            except ImportError:
                pass

        # Try sklearn fallback
        if os.path.exists(CNN_SKLEARN_PATH):
            import joblib
            bundle = joblib.load(CNN_SKLEARN_PATH)
            clf, sc = bundle['model'], bundle['scaler']
            X = sc.transform(arr.reshape(1, -1))
            idx  = clf.predict(X)[0]
            prob = clf.predict_proba(X)[0]
            return {
                'success': True,
                'class':   DAMAGE_CLASSES[idx],
                'class_display': DAMAGE_CLASSES[idx].replace('_', ' ').title(),
                'confidence':    round(float(max(prob)) * 100, 1),
                'probabilities': {DAMAGE_CLASSES[i]: round(float(p)*100,1)
                                  for i, p in enumerate(prob)},
                'backend': 'sklearn_svm',
            }

        return {'success': False, 'error': 'No model trained yet. Click "Build CNN Model" first.'}
    except Exception as e:
        return {'success': False, 'error': str(e)}


def cnn_model_exists():
    return os.path.exists(CNN_H5_PATH) or os.path.exists(CNN_SKLEARN_PATH)
