"""LLM 调用模块 - 支持 OpenAI 兼容接口和国内模型"""
import os
from typing import Optional
from langchain_openai import ChatOpenAI

from app.config import config


class LLMClient:
    """LLM 客户端，支持多提供商"""

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self._llm = self._init_llm()

    def _init_llm(self):
        """根据 provider 初始化不同的 LLM"""
        if self.provider == "minimax":
            return ChatOpenAI(
                model=config.LLM_MODEL,
                api_key=config.MINIMAX_API_KEY,
                base_url=config.MINIMAX_API_BASE,
                temperature=0.7,
                streaming=True,
            )
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def invoke(self, messages: list[dict]) -> str:
        """同步调用 LLM"""
        response = self._llm.invoke(messages)
        return response.content

    async def ainvoke(self, messages: list[dict]) -> str:
        """异步调用 LLM（AI 应用必备）"""
        response = await self._llm.ainvoke(messages)
        return response.content

    def stream(self, messages: list[dict]):
        """流式调用 LLM"""
        for chunk in self._llm.stream(messages):
            yield chunk.content


# 全局实例
minimax_llm = LLMClient(provider="minimax")


def get_llm(provider: str = "minimax") -> LLMClient:
    """获取 LLM 客户端"""
    if provider == "minimax":
        return minimax_llm
    raise ValueError(f"Unknown provider: {provider}")


# ============== 装饰器示例：LLM 调用日志 ==============
from functools import wraps
import time


def log_llm_call(func):
    """装饰器：记录 LLM 调用日志"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"[LLM] {func.__name__} took {elapsed:.2f}s")
        return result
    return wrapper


@log_llm_call
def analyze_resume(resume_text: str) -> str:
    """分析简历（示例 LLM 调用）"""
    llm = get_llm()
    messages = [
        {"role": "system", "content": "你是一个专业的HR，擅长分析简历"},
        {"role": "user", "content": f"请分析以下简历，提取关键信息：\n{resume_text}"}
    ]
    return llm.invoke(messages)


# ============== 生成器示例：流式响应 ==============
def generate_response(prompt: str):
    """生成器示例：模拟流式响应"""
    llm = get_llm()
    for chunk in llm.stream([{"role": "user", "content": "讲一个笑话"}]):
        yield chunk