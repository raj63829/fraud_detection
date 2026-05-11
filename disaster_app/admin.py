from django.contrib import admin
from .models import ModelMetrics, PredictionLog
admin.site.register(ModelMetrics)
admin.site.register(PredictionLog)
