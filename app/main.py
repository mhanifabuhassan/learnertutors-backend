"""FastAPI application: routers, lifespan, request logging, /health and /ready."""
import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import Settings, apply_tracing_policy
from app import tenants
from app.security import TenantBoundary

# Disable LangSmith tracing before any LangChain module is imported or used.
apply_tracing_policy()

from app.api import admin, chat, document_images, documents, downloads, illustrations  # noqa: E402

# Configure application logging before importing/serving requests.
s = Settings()
configured_log_level = getattr(logging, s.log_level.upper(), logging.INFO)
logging.basicConfig(
    level=configured_log_level,
    format="%(asctime)s %(levelname)s %(name)s [%(threadName)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
request_logger = logging.getLogger("app.requests")
request_logger.setLevel(configured_log_level)


async def warm_vector_store():
    """Initialize Chroma and run its one-time metadata migration before traffic.

    A missing or broken dependency (ImportError) stops startup; any other
    failure is logged and the service keeps running in a not-ready state.
    """
    started = time.perf_counter()
    request_logger.info("startup.vector_store.start")
    try:
        from app.retrieval.vector_store import get_collection

        collection = await asyncio.to_thread(get_collection)
        count = await asyncio.to_thread(collection.count)
        request_logger.info(
            "startup.vector_store.ready chunks=%s duration_ms=%.2f",
            count,
            (time.perf_counter() - started) * 1000,
        )
    except ImportError as exc:
        # A broken install will not fix itself: fail fast with a clear message.
        request_logger.error("startup.vector_store.import_error: %s", exc)
        raise
    except Exception:
        request_logger.exception(
            "startup.vector_store.failed duration_ms=%.2f",
            (time.perf_counter() - started) * 1000,
        )
        # Keep health/admin endpoints available for diagnosis. /ready reports
        # not_ready and the first retrieval attempt will surface the same error.


async def sweep_generated_files():
    """Delete expired temporary files (study sheet PDFs), /explain illustrations and
    finished indexing job records now and then every few minutes."""
    from app.ingestion import index_jobs
    from app.common.temp_files import cleanup_expired
    from app.tools import illustrations as illustration_store

    while True:
        try:
            for site in tenants.sites():
                with tenants.bind(site):
                    for cleanup in (cleanup_expired, illustration_store.cleanup_expired, index_jobs.cleanup_expired):
                        try:
                            await asyncio.to_thread(cleanup)
                        except Exception:
                            request_logger.exception("tenant=%s cleanup failed", site.name)
        except Exception:
            request_logger.exception("Tenant sweep failed")
        await asyncio.sleep(max(30, s.generated_files_cleanup_seconds))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up Chroma before serving traffic, sweep expired generated files in the
    background, and stop the sweeper and the retrieval thread pool on shutdown.
    Indexing jobs a previous process left unfinished are marked failed."""
    from app.ingestion import index_jobs

    for site in tenants.sites():
        with tenants.bind(site):
            request_logger.info("tenant=%s startup", site.name)
            await warm_vector_store()
            await asyncio.to_thread(index_jobs.recover_interrupted)
    sweeper = asyncio.create_task(sweep_generated_files())
    yield
    sweeper.cancel()
    try:
        await sweeper
    except asyncio.CancelledError:
        pass
    from app.retrieval.retrieval import shutdown_retrieval_executor

    stopped = shutdown_retrieval_executor()
    request_logger.info("shutdown.retrieval_executor stopped=%s", stopped)
    request_logger.info("shutdown.indexing_executor stopped=%s", index_jobs.shutdown())


app = FastAPI(
    title=s.app_name,
    version="0.2.0",
    description="Local Moodle RAG backend using FastAPI, ChromaDB, and AI providers.",
    docs_url=None if s.app_env == "production" else "/docs",
    redoc_url=None if s.app_env == "production" else "/redoc",
    openapi_url=None if s.app_env == "production" else "/openapi.json",
    lifespan=lifespan,
)

app.include_router(admin.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1")
app.include_router(illustrations.router, prefix="/api/v1")
app.include_router(downloads.router, prefix="/api/v1")
app.include_router(document_images.router, prefix="/api/v1")


@app.middleware("http")
async def log_requests(request, call_next):
    """Attach a correlation ID and log every request without logging secrets."""
    tenant = tenants.current().name if request.scope["path"] not in ("/health", "/ready") else "-"
    started = time.perf_counter()
    request_id = uuid.uuid4().hex
    status_code = "error"
    request.state.request_id = request_id
    client_host = request.client.host if request.client else "unknown"

    request_logger.info(
        "request.start tenant=%s id=%s method=%s path=%s client=%s",
        tenant, request_id,
        request.method,
        request.url.path,
        client_host,
    )

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception:
        request_logger.exception(
            "request.error tenant=%s id=%s method=%s path=%s",
            tenant, request_id,
            request.method,
            request.url.path,
        )
        raise
    finally:
        request_logger.info(
            "request.finish tenant=%s id=%s method=%s path=%s status=%s duration_ms=%.2f",
            tenant, request_id,
            request.method,
            request.url.path,
            status_code,
            (time.perf_counter() - started) * 1000,
        )


# Registered last so this boundary also protects signed file routes.
app.add_middleware(TenantBoundary)


@app.get("/health")
def health():
    """Liveness check: the process is up. No authentication, no dependencies."""
    return {"status": "ok", "service": s.app_name, "environment": s.app_env}


@app.get("/ready")
def ready(request: Request):
    """Readiness check: Chroma opens and reports its chunk count, otherwise 503."""
    try:
        from app.retrieval.vector_store import get_collection

        if "x-rag-api-key" in request.headers:
            return {"status": "ready", "indexed_chunks": get_collection().count()}
        # Public probes must not disclose tenant names or document counts.
        sites = tenants.sites()
        if not sites:
            raise RuntimeError("No active sites")
        for site in sites:
            with tenants.bind(site):
                get_collection().count()
        return {"status": "ready"}
    except Exception:
        logging.exception("Readiness check failed")
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "detail": "backend not ready"},
        )
