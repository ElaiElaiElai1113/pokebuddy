from django.urls import path
from rag import views

urlpatterns = [
    path("api/health", views.health),
    path("api/ingest", views.ingest),
    path("api/chat", views.chat),
    path("api/autocomplete", views.autocomplete),
]
