"""启动脚本 - 启动 FastAPI 和 Gradio 服务"""
import argparse
import subprocess
import time
import sys
import os

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import config


def check_milvus():
    """检查 Milvus 是否运行"""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    result = sock.connect_ex((config.MILVUS_HOST, config.MILVUS_PORT))
    sock.close()
    return result == 0


def check_dependencies():
    """检查依赖是否安装"""
    required = ["fastapi", "uvicorn", "langchain", "gradio", "pymilvus"]
    missing = []

    for pkg in required:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"缺少依赖: {', '.join(missing)}")
        print("请运行: pip install -r requirements.txt")
        return False
    return True


def start_fastapi(port: int = None):
    """启动 FastAPI 服务"""
    port = port or config.PORT
    print(f"\n[FastAPI] 启动服务 on http://0.0.0.0:{port}")

    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info",
    )


def start_gradio(port: int = None):
    """启动 Gradio 前端"""
    port = port or config.GRADIO_PORT
    print(f"\n[Gradio] 启动前端 on http://0.0.0.0:{port}")

    from app.ui.gradio_app import launch_app
    launch_app(host="0.0.0.0", port=port)


def start_all(port: int = None, gradio_port: int = None):
    """同时启动 FastAPI 和 Gradio"""
    import threading

    def run_fastapi():
        start_fastapi(port)

    # 先启动 Gradio（前台）
    gradio_thread = threading.Thread(target=run_fastapi, daemon=True)
    gradio_thread.start()

    time.sleep(2)  # 等待 FastAPI 启动

    # 启动 Gradio
    start_gradio(gradio_port)


def main():
    parser = argparse.ArgumentParser(description="招聘助手 AI 应用启动器")
    parser.add_argument("--api", action="store_true", help="仅启动 FastAPI")
    parser.add_argument("--ui", action="store_true", help="仅启动 Gradio")
    parser.add_argument("--port", type=int, default=config.PORT, help="FastAPI 端口")
    parser.add_argument("--gradio-port", type=int, default=config.GRADIO_PORT, help="Gradio 端口")

    args = parser.parse_args()

    # 检查依赖
    if not check_dependencies():
        sys.exit(1)

    # 检查 Milvus（可选）
    if not check_milvus():
        print("\n[Warning] Milvus 未运行，RAG 功能将不可用")
        print("启动 Milvus: docker run -d --name milvus-standalone ...")

    if args.api:
        start_fastapi(args.port)
    elif args.ui:
        start_gradio(args.gradio_port)
    else:
        start_all(args.port, args.gradio_port)


if __name__ == "__main__":
    main()