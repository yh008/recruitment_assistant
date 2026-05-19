# 招聘助手 AI 应用 - 项目详解文档

> 本文档详细介绍招聘助手 AI 应用的架构设计、功能模块、代码实现、Python 语法知识点，以及如何运行和扩展项目。

---

## 目录

1. [项目概述](#1-项目概述)
2. [功能详解](#2-功能详解)
3. [架构设计](#3-架构设计)
4. [代码语法详解](#4-代码语法详解)
5. [API 接口文档](#5-api-接口文档)
6. [Gradio 前端说明](#6-gradio-前端说明)
7. [环境配置与启动](#7-环境配置与启动)
8. [Python 知识点地图](#8-python-知识点地图)
9. [扩展与优化建议](#9-扩展与优化建议)

---

## 1. 项目概述

### 1.1 项目背景

本项目是一个**智能招聘系统**，旨在帮助 HR 和面试官更高效地筛选候选人、管理简历、以及进行模拟面试。项目结合了最新的 LLM（大语言模型）技术和 RAG（检索增强生成）架构，是学习 AI 应用开发的理想实战项目。

### 1.2 核心技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| **LLM 层** | LangChain + ChatOpenAI | 支持 OpenAI、硅基流动等 OpenAI 兼容接口 |
| **Agent 层** | LangGraph | 基于状态图的复杂多步骤 Agent 开发框架 |
| **向量数据库** | Milvus | 高性能向量检索，支持十亿级向量 |
| **嵌入模型** | sentence-transformers | 开源文本嵌入模型（CPU/GPU 兼容） |
| **后端框架** | FastAPI + uvicorn | 异步高性能 Python Web 框架 |
| **前端界面** | Gradio | 快速构建 ML/AI 可视化界面 |
| **深度学习** | PyTorch | 简历分类神经网络模型（可选） |

### 1.3 项目目标

- ✅ 提供完整的 AI 应用开发范式（LLM + RAG + Agent）
- ✅ 涵盖 Python 中高级语法（异步、装饰器、生成器、类型提示）
- ✅ 包含 Prompt 工程主流技巧（CoT、ReAct、Few-shot、Skeleton）
- ✅ 展示 LangChain 最新版本（LCEL 表达式链）的用法
- ✅ 提供可直接运行的实战代码，可作为个人项目展示

---

## 2. 功能详解

### 2.1 智能对话

**模块**: `app/chains/basic_chain.py` → `BasicChatChain`

**功能**: 支持上下文的对话机器人，可记忆会话历史。

**核心代码示例**:
```python
class BasicChatChain:
    def __init__(self, role: str = "招聘助手", provider: str = "siliconflow"):
        self.llm = get_llm(provider)
        self.history: List[Dict[str, str]] = []  # 内存式对话历史
        self.chain = self._build_chain()

    def _build_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"你是一个专业的{self.role}。请用专业、友好的态度回答问题。"),
            MessagesPlaceholder(variable_name="history"),  # 动态注入历史
            ("human", "{input}"),
        ])
        # LCEL 表达式链：prompt -> llm -> parser
        return prompt | self.llm._llm | StrOutputParser()
```

**对话历史管理**:
```python
def chat(self, input_text: str) -> str:
    history_messages = []
    for msg in self.history:
        if msg["role"] == "user":
            history_messages.append(("human", msg["content"]))
        else:
            history_messages.append(("ai", msg["content"]))

    response = self.chain.invoke({
        "input": input_text,
        "history": history_messages,
    })
    # 更新历史
    self.history.append({"role": "user", "content": input_text})
    self.history.append({"role": "ai", "content": response})
    return response
```

### 2.2 简历解析

**模块**: `app/core/parser.py` → `ResumeParser`

**功能**: 从简历文本或 PDF 中提取结构化信息（姓名、学历、技能、工作年限等）。

**解析流程**:
```
简历文本 -> Prompt 模板 -> LLM 调用 -> PydanticOutputParser -> 结构化 JSON
```

**核心代码**:
```python
class ResumeParser:
    def __init__(self, provider: str = "siliconflow"):
        self.llm = get_llm(provider)
        # LangChain LCEL 链式调用
        self.chain = RESUME_ANALYSIS_TEMPLATE | self.llm._llm | resume_parser

    def parse(self, resume_text: str) -> dict:
        result = self.chain.invoke({"resume_text": resume_text})
        return result.model_dump()  # Pydantic Model -> dict
```

**输出模型（Pydantic）**:
```python
class ResumeInfo(BaseModel):
    name: str = Field(description="候选人姓名")
    age: Optional[int] = Field(description="年龄")
    education: str = Field(description="学历")
    work_experience_years: int = Field(description="工作年限")
    skills: list[str] = Field(description="技能列表")
    current_company: Optional[str] = Field(description="当前公司")
    expected_position: Optional[str] = Field(description="期望职位")
    salary_expectation: Optional[str] = Field(description="薪资期望")
```

### 2.3 技能匹配

**模块**: `app/chains/basic_chain.py` → `SkillMatchChain`

**功能**: 评估候选人与岗位的匹配度，给出匹配分数、匹配技能、缺失技能和提升建议。

**核心代码**:
```python
class SkillMatchChain:
    def evaluate(self, resume_text: str, job_requirements: List[str]) -> Dict:
        requirements_text = "\n".join([f"{i+1}. {req}" for i, req in enumerate(job_requirements)])

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的招聘专家。请评估候选人与岗位的匹配度。
            输出 JSON 格式，包含 match_score(0-100), matched_skills, missing_skills, suggestions"""),
            ("human", f"岗位要求：\n{requirements_text}\n\n简历内容：\n{resume_text}"),
        ])

        # PydanticOutputParser 确保输出格式
        chain = prompt | self.llm._llm | PydanticOutputParser(pydantic_object=MatchResult)
        result = chain.invoke({})
        return result.model_dump()
```

### 2.4 RAG 问答

**模块**: `app/chains/rag_chain.py` → `RAGChain`

**功能**: 基于向量检索的简历知识库问答。先从 Milvus 检索相关简历片段，再让 LLM 根据检索结果生成答案。

**RAG 架构流程**:
```
用户问题 -> 向量嵌入 -> Milvus 检索 -> 上下文拼接 -> LLM 生成 -> 答案
```

**核心代码**:
```python
class RAGChain:
    def query(self, question: str) -> Dict[str, Any]:
        # 1. 检索相关文档
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.top_k})
        docs = retriever.get_relevant_documents(question)

        # 2. 构建上下文
        context = "\n\n".join([doc.page_content for doc in docs])

        # 3. LCEL 链：prompt + llm + parser
        chain = prompt | self.llm._llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        return {"answer": answer, "sources": docs}
```

### 2.5 模拟面试

**模块**: `app/graph/interview_graph.py` → `InterviewAgent`

**功能**: 基于 LangGraph 的多步骤面试 Agent，支持状态管理、条件分支、人机交互。

**面试流程图**:
```
开始 -> 自我介绍 -> 技术评估 -> 项目讨论 -> 行为面试 -> 结束
```

**LangGraph 状态图定义**:
```python
class InterviewState(TypedDict):
    """面试流程状态"""
    messages: Annotated[Sequence[BaseMessage], operator.add]  # 消息列表，累积
    current_step: str        # 当前步骤
    candidate_info: dict    # 候选人信息
    evaluation: dict         # 评估结果
    is_complete: bool        # 是否完成

# 构建状态图
workflow = StateGraph(InterviewState)
workflow.add_node("start", start_interview)
workflow.add_node("self_intro", handle_self_intro)
workflow.add_node("tech_eval", handle_tech_eval)
workflow.add_node("project_discuss", handle_project_discuss)
workflow.add_node("behavioral", handle_behavioral)
workflow.add_node("final", handle_final)

# 设置边
workflow.add_edge("start", "self_intro")
workflow.add_edge("self_intro", "tech_eval")
# ... 更多边
workflow.add_edge("final", END)
workflow.set_entry_point("start")

agent = workflow.compile()
```

---

## 3. 架构设计

### 3.1 项目结构

```
recruitment_assistant/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI 应用入口
│   ├── config.py            # 配置管理（.env 加载）
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py        # 12 个 API 路由
│   │   └── schemas.py       # Pydantic 请求/响应模型
│   ├── core/
│   │   ├── __init__.py
│   │   ├── llm.py           # LLM 客户端（OpenAI/硅基流动）
│   │   ├── prompt.py        # Prompt 模板（CoT/ReAct/Few-shot）
│   │   └── parser.py        # 简历解析器 + PyTorch 分类模型
│   ├── chains/
│   │   ├── __init__.py
│   │   ├── basic_chain.py   # BasicChat / ResumeAnalysis / SkillMatch 链
│   │   └── rag_chain.py     # RAG / AdvancedRAG / ResumeQA 链
│   ├── graph/
│   │   ├── __init__.py
│   │   └── interview_graph.py  # LangGraph 面试 Agent
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── milvus_client.py   # Milvus 向量库 CRUD
│   │   ├── embedder.py        # sentence-transformers 嵌入
│   │   └── pdf_processor.py   # PDF 文本提取 + 分块
│   └── ui/
│       ├── __init__.py
│       └── gradio_app.py    # Gradio 前端（5 个标签页）
├── data/
│   └── resume_samples/      # 简历 PDF 存放目录
├── requirements.txt        # 依赖清单
├── run.py                  # 启动脚本
└── README.md
```

### 3.2 数据流

```
[Gradio 前端] <--HTTP--> [FastAPI] <--> [LangChain Chains]
                                              |
                   [Milvus] <--向量检索--> [LangGraph Agent]
                         |
                   [LLM API] <--调用--> [OpenAI / 硅基流动]
```

### 3.3 模块依赖关系

```
run.py
  └── main.py (FastAPI app)
        └── routes.py
              ├── BasicChatChain (chains/basic_chain.py)
              │     ├── LLMClient (core/llm.py)
              │     ├── ChatPromptTemplate (core/prompt.py)
              │     └── StrOutputParser (langchain_core)
              ├── ResumeParser (core/parser.py)
              │     ├── LLMClient
              │     └── PydanticOutputParser + ResumeInfo Model
              ├── SkillMatchChain (chains/basic_chain.py)
              ├── RAGChain (chains/rag_chain.py)
              │     ├── MilvusClient (retrieval/milvus_client.py)
              │     ├── HuggingFaceEmbeddings (retrieval/embedder.py)
              │     └── PDFProcessor (retrieval/pdf_processor.py)
              ├── InterviewAgent (graph/interview_graph.py)
              │     └── LangGraph StateGraph
              └── GradioApp (ui/gradio_app.py)
                    └── 所有 Chain 类
```

---

## 4. 代码语法详解

### 4.1 异步编程 `async/await`

**文件**: `app/core/llm.py`

```python
# 异步调用 LLM
async def ainvoke(self, messages: list[dict]) -> str:
    response = await self._llm.ainvoke(messages)  # await 等待异步IO
    return response.content

# FastAPI 异步路由
@router.post("/chat")
async def chat(request: ChatRequest):
    response = await chain.achat(request.message)  # 在 async 函数中调用
    return ChatResponse(response=response)
```

**为什么需要异步?**:
- LLM API 调用是 IO 密集型（网络等待）
- 异步可以同时处理多个请求
- FastAPI 原生支持 async/await

### 4.2 装饰器 `@wraps`

**文件**: `app/core/llm.py`

```python
from functools import wraps
import time

def log_llm_call(func):
    """装饰器：记录 LLM 调用耗时"""
    @wraps(func)  # 保留原函数元数据（name, docstring）
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"[LLM] {func.__name__} took {elapsed:.2f}s")
        return result
    return wrapper

@log_llm_call  # 使用装饰器
def analyze_resume(resume_text: str) -> str:
    """分析简历"""
    ...
```

**作用**: 在不修改原函数的情况下，增加日志、计时、权限验证等功能。

### 4.3 生成器 `yield`

**文件**: `app/core/llm.py`

```python
def stream(self, messages: list[dict]):
    """流式调用 LLM，逐块返回"""
    for chunk in self._llm.stream(messages):  # LLM 流式输出
        yield chunk.content  # yield 替代 return，每次返回一个 chunk

# 使用
for content in llm.stream([{"role": "user", "content": "讲个笑话"}]):
    print(content, end="", flush=True)  # 实时打印
```

**生成器 vs 普通函数**:
- 普通函数：`return` 一次返回全部结果
- 生成器函数：`yield` 多次返回，节省内存，适合处理大数据流

### 4.4 类型提示 `Typing` / `TypedDict`

**文件**: `app/graph/interview_graph.py`

```python
from typing import TypedDict, Annotated, Sequence, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import operator

class InterviewState(TypedDict):
    """面试流程状态 - 静态类型检查"""
    messages: Annotated[Sequence[BaseMessage], operator.add]  # 消息列表，+= 操作累积
    current_step: str    # 字符串类型
    candidate_info: dict  # 字典类型
    evaluation: dict       # 字典类型
    is_complete: bool     # 布尔类型
```

**TypedDict 优势**:
- 静态类型检查（IDE 提示、mypy 检查）
- 文档化数据结构
- LangGraph 需要它来定义状态 schema

**Annotated[list, operator.add]**:
- 告诉 LangGraph 这个 list 可以通过 `+=` 操作来更新（累积消息）

### 4.5 LCEL 表达式链 `|`

**文件**: `app/chains/basic_chain.py`

```python
# LangChain 的管道操作符 | 将多个 Runnable 组装成链
chain = prompt | self.llm._llm | StrOutputParser()

# 等价于:
# chain = RunnableSequence(first=prompt, middle=[self.llm._llm], last=StrOutputParser())

# 调用
result = chain.invoke({"input": "你好", "history": [...]})
# 输入 -> prompt -> llm -> parser -> 输出
```

**LCEL 核心优势**:
- 统一接口：`|invoke()` / `ainvoke()` / `stream()`
- 自动处理异步、批处理、流式
- 支持 `.bind()` `.with_config()` 动态配置

### 4.6 Pydantic 数据模型

**文件**: `app/api/schemas.py`, `app/core/prompt.py`

```python
from pydantic import BaseModel, Field
from typing import Optional, List

class ChatRequest(BaseModel):
    message: str                                        # 必填字段
    session_id: Optional[str] = None                    # 可选字段，默认 None
    use_memory: bool = True                            # 带默认值

class ResumeParseResponse(BaseModel):
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

# Field 参数可以添加验证和文档
class InterviewFeedback(BaseModel):
    score: int = Field(description="评分 1-10", ge=1, le=10)  # ge=greater equal, le=less equal
    strengths: list[str] = Field(description="优点列表")
```

**Pydantic 主要功能**:
- 自动数据验证（类型、范围、格式）
- 自动生成 JSON Schema
- FastAPI 依赖注入（路由参数自动解析）
- LangChain 输出解析（`PydanticOutputParser`）

### 4.7 上下文管理器 `with` / `__enter__` / `__exit__`

**文件**: `app/core/parser.py` (PyTorch 模型部分)

```python
# 使用 torch.no_grad() 上下文管理器
with torch.no_grad():
    probs = model(token_tensor)
# 退出上下文时自动释放 GPU 内存

# 文件操作（Python 内置）
with open("resume.txt", "r") as f:
    content = f.read()
# 退出时自动 close 文件
```

### 4.8 延迟导入 / 可选导入

**文件**: `app/retrieval/embedder.py`, `app/core/parser.py`

```python
# 延迟导入 torch，仅在需要时导入
def _get_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None

# 可选 PyTorch
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    class ResumeClassifier(nn.Module):
        ...
else:
    class ResumeClassifier:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch not available")
```

**延迟导入的作用**:
- 避免主流程依赖未安装的库（如 torch）
- 加快模块初始加载速度
- 可以优雅地处理可选依赖

### 4.9 列表/字典推导式

**文件**: `app/core/prompt.py`, `app/chains/basic_chain.py`

```python
# 列表推导式
requirements_text = "\n".join([f"{i+1}. {req}" for i, req in enumerate(job_requirements)])

# 字典推导式
all_probabilities = {c: f"{p:.2%}" for c, p in zip(categories, probs[0].tolist())}

# 带条件的推导式
matched = [s for s in skills if s in job_requirements]  # 只保留匹配的技能
```

### 4.10 面向对象：类与继承

```python
# LangChain Runnable 的设计模式
class BasicChatChain:
    def __init__(self, role: str):
        self.llm = get_llm()
        self.chain = self._build_chain()

    def _build_chain(self):
        prompt = ChatPromptTemplate.from_messages([...])
        return prompt | self.llm._llm | StrOutputParser()

    def chat(self, input_text: str) -> str:
        return self.chain.invoke({"input": input_text, "history": []})

# LangGraph StateGraph 的节点函数
def handle_tech_eval(state: InterviewState) -> InterviewState:
    """节点函数：处理技术评估"""
    messages = state["messages"]
    evaluation = state.get("evaluation", {}).copy()

    tech_score = min(10, len(str(messages[-1])) // 50)
    evaluation["tech_score"] = tech_score

    return {
        **state,  # 展开原状态
        "evaluation": evaluation,
        "current_step": "project_discuss",
        "messages": state["messages"] + [AIMessage(content="请介绍一个项目")],
    }
```

### 4.11 文件系统操作

**文件**: `app/retrieval/pdf_processor.py`

```python
import os
from pathlib import Path

# PDF 文件夹路径
folder = Path(config.PDF_FOLDER)
if not folder.exists():
    folder.mkdir(parents=True, exist_ok=True)

# 遍历文件夹
for filename in os.listdir(folder):
    if filename.lower().endswith(".pdf"):
        pdf_path = folder / filename

# 临时文件
import tempfile
with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
    tmp.write(content)
    tmp_path = tmp.name
# 使用完后手动删除
os.unlink(tmp_path)
```

### 4.12 线程池 `ThreadPoolExecutor`

**文件**: `app/retrieval/pdf_processor.py`

```python
from concurrent.futures import ThreadPoolExecutor

class PDFProcessor:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=4)

    async def aextract_texts_from_folder(self, folder: Optional[str] = None):
        """异步执行 CPU 密集型任务（PDF 解析）"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self.extract_texts_from_folder, folder)
```

**作用**: 将 CPU 密集型任务（PDF 解析）放到线程池中执行，避免阻塞主线程。Python 的 GIL 问题通过 I/O 操作可以绕过。

---

## 5. API 接口文档

### 5.1 接口列表

FastAPI 应用启动后访问 http://localhost:8000/docs 查看完整的 Swagger 文档。

| 方法 | 路径 | 功能 |
|------|------|------|
| GET | `/` | 健康检查 |
| GET | `/health` | 详细健康检查（含 GPU 信息） |
| POST | `/api/v1/chat` | 通用对话 |
| POST | `/api/v1/chat/stream` | 流式对话（SSE） |
| POST | `/api/v1/resume/parse` | 解析简历文本 |
| POST | `/api/v1/resume/upload` | 上传并解析 PDF |
| POST | `/api/v1/match/skills` | 技能匹配评估 |
| POST | `/api/v1/rag/query` | RAG 知识库问答 |
| POST | `/api/v1/rag/index` | 索引简历到向量库 |
| POST | `/api/v1/interview/start` | 开始面试 |
| POST | `/api/v1/interview/respond` | 面试对话 |
| POST | `/api/v1/batch/resume/analyze` | 批量简历分析 |
| GET | `/api/v1/chains/list` | 列出活跃会话 |
| DELETE | `/api/v1/chains/{session_id}` | 删除会话 |

### 5.2 请求/响应示例

**对话接口**:
```bash
POST /api/v1/chat
Content-Type: application/json

{
  "message": "张三有什么技能？",
  "session_id": "abc123",  // 可选，不提供则自动创建
  "use_memory": true
}

# 响应
{
  "response": "张三是一名5年经验的Python开发工程师...",
  "session_id": "abc123"
}
```

**简历解析**:
```bash
POST /api/v1/resume/parse
{
  "resume_text": "张三，28岁，985本科，5年Python开发经验，熟悉Django、FastAPI..."
}

# 响应
{
  "success": true,
  "data": {
    "name": "张三",
    "age": 28,
    "education": "985本科",
    "work_experience_years": 5,
    "skills": ["Python", "Django", "FastAPI", "Redis", "PostgreSQL"],
    "current_company": "某科技公司",
    "expected_position": "高级Python开发",
    "salary_expectation": "30-40K"
  },
  "error": null
}
```

**技能匹配**:
```bash
POST /api/v1/match/skills
{
  "resume_text": "5年Python，熟悉Django...",
  "job_requirements": ["Python 3年+", "Web框架", "数据库", "异步编程"]
}

# 响应
{
  "success": true,
  "data": {
    "match_score": 75,
    "matched_skills": ["Python", "Web框架"],
    "missing_skills": ["异步编程"],
    "suggestions": ["建议学习 asyncio", "补充微服务经验"]
  }
}
```

---

## 6. Gradio 前端说明

### 6.1 界面布局

Gradio 前端包含 **5 个标签页**：

| 标签页 | 功能 | 关键组件 |
|--------|------|---------|
| 💬 智能对话 | 通用对话机器人 | Chatbot, Textbox, Button |
| 📄 简历解析 | 文本/PDF 简历提取 | Textbox, File, Button |
| 🎯 技能匹配 | 候选人与岗位匹配 | Textbox × 2, Button |
| 📚 RAG 问答 | 简历知识库检索 | Chatbot, Textbox, Button |
| 🎤 模拟面试 | AI 面试官多轮对话 | Textbox, Button, 评估报告 |

### 6.2 回调函数设计

```python
# Gradio 的事件驱动模型
def chat_response(message: str, history: List) -> Tuple[str, List]:
    """处理对话 - 返回（清空输入, 更新历史）"""
    if not message.strip():
        return "", history
    response = app_state.chat_chain.chat(message)
    history.append((message, response))  # (user, assistant) 元组
    return "", history  # 清空输入框，更新历史

# 绑定事件
submit_btn.click(chat_response, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
msg_input.submit(chat_response, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
```

### 6.3 状态管理

```python
class AppState:
    """全局状态管理"""
    def __init__(self):
        self.chat_chain = BasicChatChain(role="招聘助手")
        self.resume_parser = ResumeParser()
        self.skill_matcher = SkillMatchChain()
        self.rag_chain = None          # 延迟初始化
        self.interview_agent = None     # 面试 Agent
        self.interview_state = None     # 面试状态
```

### 6.4 流式输出

```python
def chat_stream(request: ChatRequest):
    """SSE 流式响应"""
    async def generate():
        async for chunk in chain.llm.astream(messages):
            yield f"data: {chunk}\n\n"  # SSE 格式
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
    )
```

---

## 7. 环境配置与启动

### 7.1 环境要求

- Python 3.10+
- Docker（用于运行 Milvus 向量数据库）
- LLM API Key（OpenAI 或硅基流动）

### 7.2 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- `fastapi>=0.109.0` - Web 框架
- `uvicorn[standard]>=0.27.0` - ASGI 服务器
- `langchain>=0.1.4` - LLM 应用框架
- `langgraph>=0.0.20` - Agent 开发框架
- `gradio>=4.0.0` - ML 前端框架
- `pymilvus>=2.3.0` - 向量数据库客户端
- `pypdf>=4.0.0` - PDF 处理
- `sentence-transformers>=2.2.0` - 文本嵌入

### 7.3 配置环境变量

```bash
cp .env.example .env

# 编辑 .env
SILICONFLOW_API_KEY=your-api-key-here
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct  # 或 gpt-4o-mini
```

### 7.4 启动 Milvus（可选，RAG 需要）

```bash
# 单机模式
docker run -d --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  milvusdb/milvus:v2.3.3

# 或使用 docker-compose
docker-compose up -d
```

### 7.5 启动服务

```bash
# 方式一：同时启动 FastAPI + Gradio
python run.py

# 方式二：仅启动 API 后端
python run.py --api

# 方式三：仅启动 Gradio 前端
python run.py --ui

# 方式四：指定端口
python run.py --port 8001 --gradio-port 7861
```

### 7.6 访问地址

| 服务 | 地址 | 说明 |
|------|------|------|
| Gradio 前端 | http://localhost:7860 | 可视化界面 |
| FastAPI 文档 | http://localhost:8000/docs | Swagger UI |
| FastAPI 健康 | http://localhost:8000/health | 健康检查 |
| OpenAPI JSON | http://localhost:8000/openapi.json | API 规范 |

---

## 8. Python 知识点地图

本项目涵盖的 Python 知识点，按模块分类：

### 8.1 基础语法

| 知识点 | 示例文件 | 行号 |
|--------|---------|------|
| 变量与类型 | `config.py` | 所有行 |
| 函数定义与调用 | `llm.py` | `invoke()`, `ainvoke()` |
| 类与对象 | `basic_chain.py` | `BasicChatChain` |
| 继承与多态 | `parser.py` | `ResumeClassifier` |
| 模块导入 (`import`, `from`) | 所有文件 | - |

### 8.2 中级语法

| 知识点 | 示例文件 | 行号 |
|--------|---------|------|
| 列表/字典推导式 | `prompt.py` | `["{i+1}. {req}" for i, req in ...]` |
| `*args`, `**kwargs` | `llm.py` | `wrapper(*args, **kwargs)` |
| 上下文管理器 `with` | `parser.py` | `with torch.no_grad()` |
| 异常处理 `try/except` | `parser.py` | `try: ... except: ...` |
| 文件操作 `open/read/write` | `pdf_processor.py` | 临时文件处理 |
| `lambda` 表达式 | `basic_chain.py` | 回调函数 |
| `enumerate` / `zip` | `basic_chain.py` | 遍历索引 |

### 8.3 高级语法

| 知识点 | 示例文件 | 行号 |
|--------|---------|------|
| 异步 `async/await` | `llm.py`, `routes.py` | `async def ainvoke()` |
| 生成器 `yield` | `llm.py` | `yield chunk.content` |
| 装饰器 `@wraps` | `llm.py` | `@log_llm_call` |
| 类型提示 `TypedDict` | `interview_graph.py` | `class InterviewState` |
| `Annotated` + `operator` | `interview_graph.py` | `Annotated[Sequence, operator.add]` |
| `TYPE_CHECKING` | `parser.py` | `if TYPE_CHECKING:` |
| 延迟导入 | `embedder.py` | `def _get_torch()` |
| 可选导入 `try/except` | `parser.py` | `try: import torch` |

### 8.4 设计模式

| 模式 | 示例文件 | 说明 |
|------|---------|------|
| 工厂模式 | `llm.py` | `get_llm(provider)` 根据 provider 返回不同实例 |
| 单例模式 | `llm.py` | 全局单例 `openai_llm`, `siliconflow_llm` |
| 策略模式 | `basic_chain.py` | 不同 Chain 实现不同策略 |
| 观察者模式 | `gradio_app.py` | 事件绑定 `btn.click(fn, inputs, outputs)` |
| 管道模式 | `chains/` | LCEL `\|` 操作符链式调用 |

---

## 9. 扩展与优化建议

### 9.1 功能扩展

1. **多模态支持**: 增加图片简历识别（结合 PyTorch + OCR）
2. **面试录音转写**: 接入 Whisper API 实现语音面试
3. **人才库管理**: 增加简历的增删改查和搜索过滤
4. **面试评估报告**: 生成 PDF 格式的面试报告

### 9.2 性能优化

1. **向量检索优化**: 使用 Milvus 的分区和索引优化
2. **LLM 缓存**: 增加 Redis 缓存重复问题
3. **异步批处理**: 批量处理多个简历解析请求
4. **GPU 加速**: 配置 `EMBEDDING_DEVICE=cuda` 启用 GPU

### 9.3 代码优化

1. **添加单元测试**: 使用 `pytest` 为每个模块编写测试
2. **日志系统**: 增加 `logging` 模块统一日志管理
3. **配置中心化**: 使用 `pydantic-settings` 替代 `.env`
4. **Docker 部署**: 添加 Dockerfile 和 docker-compose.yml

### 9.4 生产环境考虑

1. **API 限流**: 使用 `slowapi` 添加 rate limiting
2. **认证授权**: 添加 JWT 或 API Key 验证
3. **CORS 配置**: 生产环境限制允许的域名
4. **健康检查**: 增加数据库、向量库连接检查
5. **监控告警**: 接入 Prometheus + Grafana

---

## 附录：文件速查表

| 文件 | 核心内容 | 重要函数/类 |
|------|---------|------------|
| `run.py` | 启动入口 | `start_fastapi()`, `start_gradio()` |
| `app/main.py` | FastAPI 应用 | `app`, `lifespan()` |
| `app/config.py` | 配置管理 | `Config`, `config` |
| `app/core/llm.py` | LLM 调用 | `LLMClient`, `get_llm()`, `@log_llm_call` |
| `app/core/prompt.py` | Prompt 模板 | `RESUME_ANALYSIS_TEMPLATE`, `get_prompt_template()` |
| `app/core/parser.py` | 简历解析 | `ResumeParser`, `SkillMatchChain` |
| `app/chains/basic_chain.py` | 对话链 | `BasicChatChain`, `ResumeAnalysisChain`, `SkillMatchChain` |
| `app/chains/rag_chain.py` | RAG 链 | `RAGChain`, `AdvancedRAGChain`, `ResumeQARetrievalChain` |
| `app/graph/interview_graph.py` | LangGraph | `InterviewAgent`, `create_interview_graph()` |
| `app/retrieval/milvus_client.py` | 向量库 | `MilvusClient`, `create_milvus_vectorstore()` |
| `app/retrieval/embedder.py` | 嵌入模型 | `Embedder`, `default_embedder` |
| `app/retrieval/pdf_processor.py` | PDF 处理 | `PDFProcessor`, `TextChunker`, `ResumePipeline` |
| `app/api/routes.py` | API 路由 | `router`, 14 个端点 |
| `app/api/schemas.py` | 数据模型 | 10+ 个 Pydantic 模型 |
| `app/ui/gradio_app.py` | Gradio UI | `create_gradio_app()`, `AppState` |

---

*文档版本: 1.0*
*最后更新: 2026-04-24*
*项目地址: /opt/hermes/recruitment_assistant*