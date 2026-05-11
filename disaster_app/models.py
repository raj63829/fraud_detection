from django.db import models
import json

class ModelMetrics(models.Model):
    DISASTER_CHOICES = [
        ('flood', 'Flood'),
        ('earthquake', 'Earthquake'),
        ('wildfire', 'Wildfire'),
    ]
    ALGORITHM_CHOICES = [
        ('random_forest', 'Random Forest'),
        ('svm', 'Support Vector Machine'),
        ('gradient_boosting', 'Gradient Boosting'),
        ('decision_tree', 'Decision Tree'),
        ('logistic_regression', 'Logistic Regression'),
    ]

    disaster_type = models.CharField(max_length=20, choices=DISASTER_CHOICES)
    algorithm = models.CharField(max_length=30, choices=ALGORITHM_CHOICES)
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    confusion_matrix_json = models.TextField(default='[]')
    feature_importance_json = models.TextField(default='{}')
    classes_json = models.TextField(default='[]')
    trained_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('disaster_type', 'algorithm')
        ordering = ['-trained_at']

    def __str__(self):
        return f"{self.get_disaster_type_display()} - {self.get_algorithm_display()} ({self.accuracy:.2%})"

    def get_confusion_matrix(self):
        return json.loads(self.confusion_matrix_json)

    def get_feature_importance(self):
        return json.loads(self.feature_importance_json)

    def get_classes(self):
        return json.loads(self.classes_json)


class PredictionLog(models.Model):
    DISASTER_CHOICES = [
        ('flood', 'Flood'),
        ('earthquake', 'Earthquake'),
        ('wildfire', 'Wildfire'),
    ]
    disaster_type = models.CharField(max_length=20, choices=DISASTER_CHOICES)
    input_data_json = models.TextField()
    prediction = models.CharField(max_length=100)
    confidence = models.FloatField(default=0.0)
    timestamp = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-timestamp']

    def __str__(self):
        return f"{self.disaster_type} prediction: {self.prediction} at {self.timestamp}"


class SatelliteAnalysisLog(models.Model):
    DISASTER_CHOICES = [
        ('flood', 'Flood'),
        ('earthquake', 'Earthquake'),
        ('wildfire', 'Wildfire'),
        ('unknown', 'Unknown'),
    ]
    disaster_type    = models.CharField(max_length=20, choices=DISASTER_CHOICES, default='unknown')
    location_name    = models.CharField(max_length=120, blank=True, default='')
    latitude         = models.FloatField(null=True, blank=True)
    longitude        = models.FloatField(null=True, blank=True)
    damage_percentage = models.FloatField(default=0.0)
    affected_regions  = models.IntegerField(default=0)
    cnn_prediction   = models.CharField(max_length=50, blank=True, default='')
    cnn_confidence   = models.FloatField(default=0.0)
    cnn_backend      = models.CharField(max_length=30, blank=True, default='')
    analysis_backend = models.CharField(max_length=30, blank=True, default='')
    analyzed_at      = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-analyzed_at']

    def __str__(self):
        return f"Satellite [{self.disaster_type}] — {self.damage_percentage:.1f}% damage @ {self.analyzed_at:%Y-%m-%d %H:%M}"
