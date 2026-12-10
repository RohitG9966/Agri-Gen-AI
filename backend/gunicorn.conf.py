"""Gunicorn configuration tuned for low-memory deployment (e.g. Render 512 MB)."""

from __future__ import annotations

import os

# Apply conservative C++ thread and Linux allocator bounds before worker app import.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

bind = f"0.0.0.0:{os.getenv('PORT', '5000')}"

# Force a single worker by default so TensorFlow/MobileNetV2 cannot multiply across forks.
workers = max(1, int(os.getenv("GUNICORN_WORKERS", "1")))
worker_class = "gthread"
threads = max(1, int(os.getenv("GUNICORN_THREADS", "2")))

timeout = max(30, int(os.getenv("GUNICORN_TIMEOUT", "120")))
graceful_timeout = 30
keepalive = 5

# Keep master lightweight and defer ML imports to worker demand.
preload_app = False
