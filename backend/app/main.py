from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .api.routes_audit import router as audit_router
from .api.routes_health import router as health_router
from .core.errors import CudaOutOfMemoryError, ModelServiceUnavailable, is_cuda_oom


def create_app() -> FastAPI:
    app = FastAPI(title="Local-Code-Guardian")

    app.include_router(audit_router)
    app.include_router(health_router)

    @app.exception_handler(ModelServiceUnavailable)
    async def _model_down(_: Request, exc: ModelServiceUnavailable) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={
                "error": "model_service_unavailable",
                "detail": str(exc),
            },
        )

    @app.exception_handler(CudaOutOfMemoryError)
    async def _oom(_: Request, exc: CudaOutOfMemoryError) -> JSONResponse:
        return JSONResponse(
            status_code=507,
            content={
                "error": "cuda_oom",
                "detail": str(exc),
            },
        )

    @app.exception_handler(RuntimeError)
    async def _runtime(_: Request, exc: RuntimeError) -> JSONResponse:
        if is_cuda_oom(exc):
            return JSONResponse(
                status_code=507,
                content={
                    "error": "cuda_oom",
                    "detail": str(exc),
                },
            )

        return JSONResponse(
            status_code=500,
            content={
                "error": "runtime_error",
                "detail": str(exc),
            },
        )

    return app


app = create_app()
