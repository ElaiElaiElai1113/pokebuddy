from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-secret-key")
DEBUG = os.environ.get("DJANGO_DEBUG", "true").lower() == "true"
ALLOWED_HOSTS = [host.strip() for host in os.environ.get("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if host.strip()]

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.staticfiles",
    "corsheaders",
    "rag",
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.common.CommonMiddleware",
]

ROOT_URLCONF = "pokebuddy.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [],
        },
    }
]

WSGI_APPLICATION = "pokebuddy.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

CORS_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ALLOWED_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]

_raw_data_path = os.environ.get("POKEBUDDY_DATA_PATH", str(BASE_DIR / "data" / "pokedex.json"))
if os.path.isabs(_raw_data_path):
    POKEBUDDY_DATA_PATH = _raw_data_path
else:
    normalized_parts = Path(_raw_data_path).parts
    if normalized_parts and normalized_parts[0] == "backend":
        POKEBUDDY_DATA_PATH = str(BASE_DIR.parent / Path(*normalized_parts))
    else:
        POKEBUDDY_DATA_PATH = str(BASE_DIR / _raw_data_path)
POKEBUDDY_CHROMA_PATH = os.environ.get("POKEBUDDY_CHROMA_PATH", str(BASE_DIR / "chroma"))
POKEBUDDY_COLLECTION = os.environ.get("POKEBUDDY_COLLECTION", "purukitto")
POKEBUDDY_MODEL = os.environ.get("POKEBUDDY_MODEL", "gpt-4o-mini")
POKEBUDDY_OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
POKEAPI_ENABLED = os.environ.get("POKEAPI_ENABLED", "true").lower() == "true"
POKEAPI_BASE_URL = os.environ.get("POKEAPI_BASE_URL", "https://pokeapi.co/api/v2")
OLLAMA_ENABLED = os.environ.get("OLLAMA_ENABLED", "true").lower() == "true"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
