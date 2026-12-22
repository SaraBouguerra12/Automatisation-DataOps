import os
import time

import psutil
from fastapi import APIRouter, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    REGISTRY,
    generate_latest,
)
from starlette.middleware.base import BaseHTTPMiddleware


router = APIRouter()

HTTP_REQUESTS = Counter(
    "moderation_http_requests_total",
    "Nombre total de requetes HTTP",
    ["method", "route", "status"],
)

HTTP_ERRORS = Counter(
    "moderation_http_errors_total",
    "Nombre de reponses HTTP en erreur",
    ["method", "route", "status"],
)

HTTP_LATENCY = Histogram(
    "moderation_http_request_duration_seconds",
    "Duree des requetes HTTP en secondes",
    ["method", "route"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)

PROCESS_CPU_SECONDS = Gauge(
    "moderation_process_cpu_seconds",
    "Temps CPU cumule du processus API en secondes",
)

PROCESS_MEMORY_BYTES = Gauge(
    "moderation_process_resident_memory_bytes",
    "Memoire residente du processus API en octets",
)


class MonitoringMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)

        start_time = time.perf_counter()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration = time.perf_counter() - start_time

            route_object = request.scope.get("route")
            route = getattr(route_object, "path", "unmatched")
            method = request.method

            HTTP_REQUESTS.labels(
                method=method,
                route=route,
                status=str(status_code),
            ).inc()

            HTTP_LATENCY.labels(
                method=method,
                route=route,
            ).observe(duration)

            if status_code >= 400:
                HTTP_ERRORS.labels(
                    method=method,
                    route=route,
                    status=str(status_code),
                ).inc()


@router.get("/metrics", include_in_schema=False)
def metrics():
    process = psutil.Process(os.getpid())
    cpu_times = process.cpu_times()

    PROCESS_CPU_SECONDS.set(cpu_times.user + cpu_times.system)
    PROCESS_MEMORY_BYTES.set(process.memory_info().rss)

    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )
