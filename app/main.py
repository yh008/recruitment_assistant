"""FastAPI 应用入口"""
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import config
from app.api.routes import router as api_router
from app.api.schemas import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时
    print(f"[Startup] Initializing Recruitment Assistant...")
    yield
    # 关闭时
    print(f"[Shutdown] Cleaning up...")


# 创建 FastAPI 应用
app = FastAPI(
    title="招聘助手 AI 应用",
    description="基于 LangChain + LangGraph + Milvus + Gradio 的智能招聘系统",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 中间件（允许 Gradio 前端访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(api_router, prefix="/api/v1")


@app.get("/", response_model=HealthResponse)
async def root():
    """健康检查"""
    return HealthResponse(
        status="ok",
        message="招聘助手 AI 服务正在运行",
        version="1.0.0",
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """详细健康检查"""
    from app.retrieval.embedder import is_gpu_available, get_optimal_device

    return HealthResponse(
        status="ok",
        message=f"Running on {get_optimal_device()}",
        gpu_available=is_gpu_available(),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=config.HOST,
        port=config.PORT,
        reload=True,
        log_level="info",
    )