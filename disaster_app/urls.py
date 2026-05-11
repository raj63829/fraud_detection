from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('train/', views.train_view, name='train'),
    path('train/all/', views.train_all_ajax, name='train_all'),
    path('metrics/', views.metrics_list, name='metrics_list'),
    path('metrics/<int:pk>/', views.metrics_detail, name='metrics_detail'),
    path('compare/', views.compare_view, name='compare'),
    path('predict/', views.predict_view, name='predict'),
    path('predict/ajax/', views.predict_ajax, name='predict_ajax'),
    path('data/', views.data_explorer, name='data_explorer'),
    # ── New: GIS + CNN + Satellite ────────────────────────────────────────────
    path('map/', views.gis_map_view, name='gis_map'),
    path('map/data/', views.map_data_ajax, name='map_data'),
    path('satellite/', views.satellite_view, name='satellite'),
    path('satellite/analyze/', views.satellite_ajax, name='satellite_ajax'),
    path('satellite/samples/', views.load_samples_ajax, name='load_samples'),
    path('cnn/setup/', views.setup_cnn_ajax, name='setup_cnn'),
    path('cnn/status/', views.cnn_status_ajax, name='cnn_status'),
]
