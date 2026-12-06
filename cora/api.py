import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from cora.planner import make_planner
from cora.schemas import ChatRequest
from cora.service import Service, ServiceError
from cora.store import Store

STATIC = Path(__file__).parent / "static"
security = HTTPBearer(auto_error=False)


def bearer(credentials: HTTPAuthorizationCredentials | None = Depends(security)):
    return credentials.credentials if credentials else None


def create_app(db_path=None, planner=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service = Service(Store(db_path or os.getenv("CORA_DB", "runtime/cora.sqlite3")),
                                    planner or make_planner())
        yield

    app = FastAPI(title="Cora Retail Agent", version="0.1.0", lifespan=lifespan,
                  description="Local simulated retail agent; all monetary values are USD cents. "
                  "Create a session via /chat + identity. Use its token as Bearer for subsequent requests.")

    @app.exception_handler(ServiceError)
    async def service_error(_request, exc):
        return JSONResponse(status_code=exc.status, content={"detail": exc.detail})

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        return response

    @app.get("/health")
    def health(request: Request):
        planner = request.app.state.service.planner
        return {"status": "ok", "backend": planner.name,
                "model_loaded": getattr(planner, "model", None) is not None,
                "simulated_store": True}

    @app.post("/chat")
    def chat(body: ChatRequest, request: Request, token=Depends(bearer)):
        return request.app.state.service.chat(body, token)

    @app.get("/orders/{order_id}")
    def order(order_id: str, request: Request, token=Depends(bearer)):
        return request.app.state.service.read_order(token, order_id)

    @app.get("/audit/{session_id}")
    def audit(session_id: str, request: Request, token=Depends(bearer)):
        return {"events": request.app.state.service.audit(token, session_id)}

    @app.get("/backoffice")
    def backoffice(request: Request, token=Depends(bearer)):
        return request.app.state.service.backoffice(token)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
