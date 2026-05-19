"""嵌入模型模块 - sentence-transformers + HuggingFace"""
from typing import List, Optional

from app.config import config


def _get_torch():
    """延迟导入 torch"""
    try:
        import torch
        return torch
    except ImportError:
        return None


class Embedder:
    """文本嵌入器"""

    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL,
        device: str = config.EMBEDDING_DEVICE,
    ):
        self.model_name = model_name
        self.device = device
        self._embeddings = None

    @property
    def embeddings(self):
        """懒加载嵌入模型"""
        if self._embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={"device": self.device},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    def embed_text(self, text: str) -> List[float]:
        """单文本嵌入"""
        return self.embeddings.embed_query(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """多文本嵌入"""
        return self.embeddings.embed_documents(texts)

    @property
    def dimension(self) -> int:
        """获取向量维度"""
        if "all-MiniLM" in self.model_name:
            return 384
        elif "bge-large" in self.model_name:
            return 1024
        return 384


# ============== GPU 可用性检查 ==============
def get_optimal_device() -> str:
    """获取最佳计算设备"""
    torch = _get_torch()
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_gpu_available() -> bool:
    """检查是否有 GPU 可用"""
    torch = _get_torch()
    if torch is None:
        return False
    return torch.cuda.is_available() or (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )


# ============== GPU 内存检查 ==============
def get_gpu_memory_info() -> dict:
    """获取 GPU 内存信息"""
    torch = _get_torch()
    if torch is None or not torch.cuda.is_available():
        return {"available": False}

    device = torch.cuda.current_device()
    return {
        "available": True,
        "device_name": torch.cuda.get_device_name(device),
        "memory_allocated_mb": torch.cuda.memory_allocated(device) / 1024 / 1024,
        "memory_reserved_mb": torch.cuda.memory_reserved(device) / 1024 / 1024,
        "memory_total_mb": torch.cuda.get_device_properties(device).total_memory / 1024 / 1024,
    }


# ============== 多模型嵌入策略 ==============
class MultiEmbedder:
    """多模型嵌入器，用于提升检索质量"""

    def __init__(self):
        # 主模型：高质量嵌入
        self.primary = Embedder(model_name="BAAI/bge-large-zh-v1.5", device=get_optimal_device())
        # 备选模型：英文场景
        self.english = Embedder(model_name="sentence-transformers/all-mpnet-base-v2", device=get_optimal_device())

    def embed(self, text: str, lang: str = "auto") -> List[float]:
        """根据语言选择嵌入模型"""
        if lang == "en" or (lang == "auto" and _is_english(text)):
            return self.english.embed_text(text)
        return self.primary.embed_text(text)


def _is_english(text: str) -> bool:
    """简单判断是否为英文文本"""
    english_chars = sum(1 for c in text if c.isascii())
    return english_chars / len(text) > 0.8 if text else False


# ============== 批量嵌入优化 ==============
def batch_embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """
    批量嵌入文本（带内存优化）
    """
    embedder = Embedder()
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        embeddings = embedder.embed_texts(batch)
        all_embeddings.extend(embeddings)

        # 每批处理完检查 GPU 内存
        if is_gpu_available():
            mem_info = get_gpu_memory_info()
            if mem_info["available"]:
                total_mb = mem_info["memory_total_mb"]
                allocated_mb = mem_info["memory_allocated_mb"]
                if allocated_mb > total_mb * 0.9:
                    print(f"Warning: GPU memory usage high at {allocated_mb:.0f}MB")

    return all_embeddings


# 全局实例
default_embedder = Embedder()
multi_embedder = MultiEmbedder()