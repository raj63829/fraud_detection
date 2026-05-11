import json
import os
import traceback
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.http import require_POST, require_GET
from django.contrib import messages
from django.conf import settings

from .models import ModelMetrics, PredictionLog, SatelliteAnalysisLog
from .ml_engine import (train_model, predict, get_dataset_stats,
                        ALGORITHMS, FEATURE_COLS, TARGET_COL)

DISASTER_TYPES   = ['flood', 'earthquake', 'wildfire']
ALGORITHM_NAMES  = list(ALGORITHMS.keys())

# ─── HOME ─────────────────────────────────────────────────────────────────────

def home(request):
    trained_count    = ModelMetrics.objects.count()
    prediction_count = PredictionLog.objects.count()
    satellite_count  = SatelliteAnalysisLog.objects.count()
    best_models = []
    for d in DISASTER_TYPES:
        m = ModelMetrics.objects.filter(disaster_type=d).order_by('-accuracy').first()
        if m:
            best_models.append(m)
    context = {
        'trained_count':    trained_count,
        'prediction_count': prediction_count,
        'satellite_count':  satellite_count,
        'best_models':      best_models,
        'recent_predictions': PredictionLog.objects.all()[:5],
    }
    return render(request, 'disaster_app/home.html', context)


# ─── TRAIN ────────────────────────────────────────────────────────────────────

def train_view(request):
    if request.method == 'POST':
        disaster_type = request.POST.get('disaster_type')
        algorithm     = request.POST.get('algorithm')
        if disaster_type not in DISASTER_TYPES or algorithm not in ALGORITHM_NAMES:
            messages.error(request, 'Invalid selection.')
            return redirect('train')
        try:
            result = train_model(disaster_type, algorithm)
            obj, created = ModelMetrics.objects.update_or_create(
                disaster_type=disaster_type,
                algorithm=algorithm,
                defaults={
                    'accuracy':  result['accuracy'],
                    'precision': result['precision'],
                    'recall':    result['recall'],
                    'f1_score':  result['f1_score'],
                    'confusion_matrix_json':   json.dumps(result['confusion_matrix']),
                    'feature_importance_json': json.dumps(result['feature_importance']),
                    'classes_json':            json.dumps(result['classes']),
                }
            )
            action = "trained" if created else "retrained"
            messages.success(request, f"Model {action} successfully! Accuracy: {result['accuracy']:.2%}")
            return redirect('metrics_detail', pk=obj.pk)
        except Exception as e:
            messages.error(request, f"Training failed: {str(e)}")
            return redirect('train')

    existing = {f"{m.disaster_type}_{m.algorithm}": m
                for m in ModelMetrics.objects.all()}
    context = {
        'disaster_types': DISASTER_TYPES,
        'algorithms':     ALGORITHM_NAMES,
        'existing':       existing,
        'feature_cols':   FEATURE_COLS,
    }
    return render(request, 'disaster_app/train.html', context)


def train_all_ajax(request):
    defaults = {
        'flood':      'random_forest',
        'earthquake': 'svm',
        'wildfire':   'gradient_boosting',
    }
    results = []
    for disaster_type, algorithm in defaults.items():
        try:
            result = train_model(disaster_type, algorithm)
            ModelMetrics.objects.update_or_create(
                disaster_type=disaster_type,
                algorithm=algorithm,
                defaults={
                    'accuracy':  result['accuracy'],
                    'precision': result['precision'],
                    'recall':    result['recall'],
                    'f1_score':  result['f1_score'],
                    'confusion_matrix_json':   json.dumps(result['confusion_matrix']),
                    'feature_importance_json': json.dumps(result['feature_importance']),
                    'classes_json':            json.dumps(result['classes']),
                }
            )
            results.append({'disaster': disaster_type, 'algorithm': algorithm,
                            'accuracy': f"{result['accuracy']:.2%}", 'status': 'ok'})
        except Exception as e:
            results.append({'disaster': disaster_type, 'algorithm': algorithm,
                            'status': 'error', 'msg': str(e)})
    return JsonResponse({'results': results})


# ─── METRICS ──────────────────────────────────────────────────────────────────

def metrics_list(request):
    metrics = ModelMetrics.objects.all().order_by('disaster_type', '-accuracy')
    grouped = {}
    for m in metrics:
        grouped.setdefault(m.disaster_type, []).append(m)
    context = {'grouped': grouped, 'disaster_types': DISASTER_TYPES}
    return render(request, 'disaster_app/metrics_list.html', context)


def metrics_detail(request, pk):
    try:
        m = ModelMetrics.objects.get(pk=pk)
    except ModelMetrics.DoesNotExist:
        messages.error(request, 'Model not found.')
        return redirect('metrics_list')
    cm        = m.get_confusion_matrix()
    classes   = m.get_classes()
    feat_imp  = m.get_feature_importance()
    feat_imp_sorted = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)
    feat_labels = [x[0] for x in feat_imp_sorted]
    feat_values = [x[1] for x in feat_imp_sorted]
    context = {
        'm': m, 'cm': cm, 'classes': classes,
        'feat_labels_json': json.dumps(feat_labels),
        'feat_values_json': json.dumps(feat_values),
        'cm_json':          json.dumps(cm),
        'classes_json':     json.dumps(classes),
    }
    return render(request, 'disaster_app/metrics_detail.html', context)


# ─── COMPARISON ───────────────────────────────────────────────────────────────

def compare_view(request):
    metrics = ModelMetrics.objects.all().order_by('disaster_type', 'algorithm')
    labels      = [f"{m.get_disaster_type_display()} / {m.get_algorithm_display()}" for m in metrics]
    accuracies  = [round(m.accuracy  * 100, 2) for m in metrics]
    precisions  = [round(m.precision * 100, 2) for m in metrics]
    recalls     = [round(m.recall    * 100, 2) for m in metrics]
    f1s         = [round(m.f1_score  * 100, 2) for m in metrics]
    context = {
        'metrics':        metrics,
        'labels_json':    json.dumps(labels),
        'accuracies_json':json.dumps(accuracies),
        'precisions_json':json.dumps(precisions),
        'recalls_json':   json.dumps(recalls),
        'f1s_json':       json.dumps(f1s),
        'has_data':       len(metrics) > 0,
    }
    return render(request, 'disaster_app/compare.html', context)


# ─── PREDICT ──────────────────────────────────────────────────────────────────

def predict_view(request):
    trained_models = list(ModelMetrics.objects.values('disaster_type', 'algorithm'))
    context = {
        'trained_models':  trained_models,
        'feature_cols':    json.dumps(FEATURE_COLS),
        'disaster_types':  DISASTER_TYPES,
        'algorithms':      ALGORITHM_NAMES,
        'recent':          PredictionLog.objects.all()[:10],
    }
    return render(request, 'disaster_app/predict.html', context)


def predict_ajax(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    data          = json.loads(request.body)
    disaster_type = data.get('disaster_type')
    algorithm     = data.get('algorithm')
    input_values  = data.get('inputs', {})
    try:
        prediction, confidence, probas = predict(disaster_type, algorithm, input_values)
        PredictionLog.objects.create(
            disaster_type=disaster_type,
            input_data_json=json.dumps(input_values),
            prediction=str(prediction),
            confidence=confidence,
        )
        return JsonResponse({
            'prediction':    str(prediction),
            'confidence':    round(confidence, 1),
            'probabilities': probas,
        })
    except FileNotFoundError:
        return JsonResponse({'error': 'Model not trained yet. Please train first.'}, status=400)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


# ─── DATA EXPLORER ────────────────────────────────────────────────────────────

def data_explorer(request):
    disaster_type = request.GET.get('type', 'flood')
    if disaster_type not in DISASTER_TYPES:
        disaster_type = 'flood'
    stats        = get_dataset_stats(disaster_type)
    class_labels = list(stats['class_distribution'].keys())
    class_counts = list(stats['class_distribution'].values())
    feat_names   = list(stats['numeric_stats'].keys())
    feat_means   = [stats['numeric_stats'][f]['mean'] for f in feat_names]
    context = {
        'disaster_type':      disaster_type,
        'disaster_types':     DISASTER_TYPES,
        'stats':              stats,
        'class_labels_json':  json.dumps(class_labels),
        'class_counts_json':  json.dumps(class_counts),
        'feat_names_json':    json.dumps(feat_names),
        'feat_means_json':    json.dumps(feat_means),
        'numeric_stats_json': json.dumps(stats['numeric_stats']),
    }
    return render(request, 'disaster_app/data_explorer.html', context)


# ─── GIS MAP ──────────────────────────────────────────────────────────────────

# Predefined disaster-prone zones across India
DISASTER_ZONES = [
    {'name': 'Gujarat Coast', 'lat': 22.30, 'lng': 70.80, 'type': 'earthquake', 'severity': 'High',   'radius': 80000},
    {'name': 'Assam Valley',  'lat': 26.20, 'lng': 92.00, 'type': 'flood',      'severity': 'High',   'radius': 70000},
    {'name': 'Uttarakhand',   'lat': 30.07, 'lng': 79.45, 'type': 'flood',      'severity': 'Medium', 'radius': 60000},
    {'name': 'Odisha Coast',  'lat': 20.50, 'lng': 85.80, 'type': 'flood',      'severity': 'High',   'radius': 75000},
    {'name': 'Rajasthan',     'lat': 27.02, 'lng': 74.22, 'type': 'wildfire',   'severity': 'Medium', 'radius': 90000},
    {'name': 'Himachal Pradesh', 'lat': 31.10, 'lng': 77.17, 'type': 'earthquake', 'severity': 'Medium', 'radius': 55000},
    {'name': 'Maharashtra Drought', 'lat': 19.75, 'lng': 75.71, 'type': 'wildfire', 'severity': 'Low', 'radius': 85000},
    {'name': 'Andaman Islands',     'lat': 11.74, 'lng': 92.66, 'type': 'earthquake', 'severity': 'High', 'radius': 50000},
    {'name': 'Kerala Floods',       'lat': 10.85, 'lng': 76.27, 'type': 'flood',      'severity': 'High', 'radius': 65000},
    {'name': 'Manipur',             'lat': 24.66, 'lng': 93.90, 'type': 'earthquake', 'severity': 'Medium', 'radius': 45000},
]


def gis_map_view(request):
    total_predictions = PredictionLog.objects.count()
    satellite_count   = SatelliteAnalysisLog.objects.count()
    zone_counts = {
        'flood': sum(1 for z in DISASTER_ZONES if z['type'] == 'flood'),
        'earthquake': sum(1 for z in DISASTER_ZONES if z['type'] == 'earthquake'),
        'wildfire': sum(1 for z in DISASTER_ZONES if z['type'] == 'wildfire'),
    }
    context = {
        'total_predictions': total_predictions,
        'satellite_count':   satellite_count,
        'zone_counts':       zone_counts,
        'total_zones':       len(DISASTER_ZONES),
    }
    return render(request, 'disaster_app/gis_map.html', context)


def map_data_ajax(request):
    """Return GeoJSON-style data for all map markers and zones."""
    markers = []

    # Earthquake prediction logs have lat/lng in input_data
    for log in PredictionLog.objects.filter(disaster_type='earthquake').order_by('-timestamp')[:50]:
        try:
            inp = json.loads(log.input_data_json)
            lat = float(inp.get('latitude', 0))
            lng = float(inp.get('longitude', 0))
            if lat and lng:
                markers.append({
                    'lat':       lat, 'lng': lng,
                    'type':      'earthquake',
                    'label':     f"Earthquake: {log.prediction}",
                    'confidence': round(log.confidence, 1),
                    'timestamp': log.timestamp.strftime('%Y-%m-%d %H:%M'),
                    'source':    'prediction_log',
                })
        except Exception:
            pass

    # Satellite analysis logs with coordinates
    for sal in SatelliteAnalysisLog.objects.exclude(latitude=None).exclude(longitude=None):
        markers.append({
            'lat':       sal.latitude, 'lng': sal.longitude,
            'type':      sal.disaster_type,
            'label':     f"Satellite: {sal.cnn_prediction or 'Analyzed'}",
            'confidence': sal.cnn_confidence,
            'timestamp': sal.analyzed_at.strftime('%Y-%m-%d %H:%M'),
            'source':    'satellite',
            'damage_pct': sal.damage_percentage,
        })

    return JsonResponse({
        'markers': markers,
        'zones':   DISASTER_ZONES,
    })


# ─── SATELLITE ANALYSIS ───────────────────────────────────────────────────────

def satellite_view(request):
    from .cnn_engine import cnn_model_exists, get_sample_pairs
    pairs = get_sample_pairs()
    recent = SatelliteAnalysisLog.objects.all()[:8]
    context = {
        'cnn_ready':    cnn_model_exists(),
        'sample_pairs': pairs,
        'recent':       recent,
    }
    return render(request, 'disaster_app/satellite.html', context)


def satellite_ajax(request):
    """Analyze a before/after image pair + run CNN classification."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    from .cnn_engine import analyze_image_pair, classify_damage, get_sample_pairs

    before_path = after_path = None

    # Case 1: sample image selected
    sample_name = request.POST.get('sample_name', '').strip()
    if sample_name:
        for p in get_sample_pairs():
            if p['name'] == sample_name:
                before_path = p['before']
                after_path  = p['after']
                break

    # Case 2: uploaded files
    if not before_path:
        before_file = request.FILES.get('before_image')
        after_file  = request.FILES.get('after_image')
        if not before_file or not after_file:
            return JsonResponse({'error': 'Please provide before and after images.'}, status=400)

        upload_dir = os.path.join(settings.MEDIA_ROOT, 'satellite_uploads')
        os.makedirs(upload_dir, exist_ok=True)

        def _save(f, prefix):
            ext  = os.path.splitext(f.name)[1] or '.jpg'
            path = os.path.join(upload_dir, f'{prefix}{ext}')
            with open(path, 'wb') as out:
                for chunk in f.chunks():
                    out.write(chunk)
            return path

        before_path = _save(before_file, 'before_upload')
        after_path  = _save(after_file,  'after_upload')

    # Run analysis
    analysis = analyze_image_pair(before_path, after_path)
    if not analysis.get('success'):
        return JsonResponse({'error': analysis.get('error', 'Analysis failed.')}, status=500)

    # Run CNN
    cnn_result = classify_damage(after_path)

    # Save log
    try:
        SatelliteAnalysisLog.objects.create(
            damage_percentage = analysis['damage_percentage'],
            affected_regions  = analysis['affected_regions'],
            cnn_prediction    = cnn_result.get('class', ''),
            cnn_confidence    = cnn_result.get('confidence', 0.0),
            cnn_backend       = cnn_result.get('backend', ''),
            analysis_backend  = analysis.get('backend', ''),
        )
    except Exception:
        pass

    return JsonResponse({
        'analysis': analysis,
        'cnn':      cnn_result,
    })


def load_samples_ajax(request):
    """Generate synthetic sample satellite images if not present."""
    from .cnn_engine import generate_sample_images, get_sample_pairs
    try:
        generate_sample_images()
        pairs = get_sample_pairs()
        return JsonResponse({'success': True,
                             'pairs': [p['name'] for p in pairs]})
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


# ─── CNN SETUP ────────────────────────────────────────────────────────────────

def setup_cnn_ajax(request):
    """Train the CNN model (or sklearn fallback). Returns training metrics."""
    from .cnn_engine import train_cnn
    try:
        result = train_cnn()
        return JsonResponse(result)
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


def cnn_status_ajax(request):
    from .cnn_engine import cnn_model_exists, CNN_H5_PATH, CNN_SKLEARN_PATH
    has_tf     = os.path.exists(CNN_H5_PATH)
    has_sklearn= os.path.exists(CNN_SKLEARN_PATH)
    backend    = 'tensorflow' if has_tf else ('sklearn_svm' if has_sklearn else 'none')
    return JsonResponse({
        'exists':  cnn_model_exists(),
        'backend': backend,
    })
