# 招聘助手 AI 应用
# 涵盖知识点：Python基础/异步 + FastAPI + LangChain + LangGraph + Gradio + RAG + Milvus + LLM API + Prompt + PyTorch

"""
项目架构：
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI 入口
│   ├── config.py            # 配置管理
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py        # API 路由
│   │   └── schemas.py       # Pydantic 模型
│   ├── core/
│   │   ├── __init__.py
│   │   ├── llm.py           # LLM 调用（OpenAI兼容）
│   │   ├── prompt.py        # Prompt 模板
│   │   └── parser.py        # 输出解析
│   ├── chains/
│   │   ├── __init__.py
│   │   ├── basic_chain.py   # 基础对话链
│   │   └── rag_chain.py     # RAG 检索链
│   ├── graph/
│   │   ├── __init__.py
│   │   └── interview_graph.py  # LangGraph 面试流程图
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── milvus_client.py    # Milvus 向量库
│   │   ├── embedder.py         # 嵌入模型
│   │   └── pdf_processor.py   # PDF 处理
│   └── ui/
│       ├── __init__.py
│       └── gradio_app.py    # Gradio 前端
├── data/
│   └── resume_samples/      # 示例简历 PDF
├── logs/
├── tests/
├── .env.example
├── requirements.txt
└── README.md
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """应用配置"""

    # MiniMax LLM（默认）
    MINIMAX_API_KEY: str = os.getenv("MINIMAX_API_KEY", "")
    MINIMAX_API_BASE: str = os.getenv("MINIMAX_API_BASE", "https://api.minimaxi.com/v1")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "MiniMax-M2.7")

    # Milvus 配置
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT: int = int(os.getenv("MILVUS_PORT", "19530"))
    MILVUS_COLLECTION: str = "recruitment_resumes"

    # 向量模型配置
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DEVICE: str = "cpu"  # GPU 可改为 "cuda"

    # PDF 处理
    PDF_FOLDER: str = os.path.join(os.path.dirname(__file__), "data", "resume_samples")
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # FastAPI 配置
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Gradio 配置
    GRADIO_PORT: int = 7860


config = Config()