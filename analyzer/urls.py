from django.urls import path
from . import views
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path("", views.code_analyzer, name="code_analyzer"),
    path("", views.code_analyzer, name="code_analyzer"),
    path('generate_report/', views.generate_report, name='generate_report'),

]
