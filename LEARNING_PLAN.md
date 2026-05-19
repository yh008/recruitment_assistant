# 招聘助手 AI 应用 - 一个月学习计划

> 本计划以招聘助手项目为主线，边学边做，四周掌握 Python AI 应用开发核心技能。

---

## 计划概览

| 周 | 主题 | 核心产出 |
|----|------|---------|
| **第1周** | Python 语法 + LLM API + Prompt 工程 | 对话功能跑通 |
| **第2周** | LangChain + FastAPI + 项目后端 | 简历解析 API 上线 |
| **第3周** | RAG 架构 + Milvus 向量库 + Gradio 前端 | RAG 问答 + Gradio UI |
| **第4周** | LangGraph Agent + PyTorch 深度学习 | 模拟面试 Agent + 简历分类模型 |

---

## 第1周：Python 语法基础与 LLM API 快速上手

> **目标**：理解 Python 中高级语法，掌握 LLM API 调用方式，独立完成对话功能。
>
> **项目对应模块**：`app/core/llm.py`、`app/core/prompt.py`

### 周一：Python 语法基础回顾

**学习内容**：
- Python 环境、IDE（VSCode/PyCharm）配置
- 基础语法：变量、数据类型、流程控制
- 函数定义与调用、参数传递（`*args`, `**kwargs`）
- 模块导入（`import`, `from ... import`）

**语法知识点**：
```python
# *args 和 **kwargs
def func(*args, **kwargs):
    print(args)   # tuple: (1, 2, 3)
    print(kwargs) # dict: {"name": "张三"}

# 模块导入
from app.core.llm import LLMClient, get_llm
import app.core.prompt as prompt
```

**练习题**：
1. 写一个函数，接收任意数量参数，返回它们的类型列表
2. 创建 `app/utils/__init__.py`，在其中导出 `get_llm` 函数

---

### 周二：Python 中高级语法（一）

**学习内容**：
- 列表/字典推导式
- 上下文管理器（`with` 语句）
- 异常处理（`try/except/finally`）
- 文件操作（读写文本/PDF）

**项目源码对照**：
```python
# app/retrieval/pdf_processor.py - 文件操作 + 异常处理
class PDFProcessor:
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        try:
            with open(pdf_path, "rb") as f:  # 上下文管理器
                reader = PdfReader(f)
                text = "\n".join([page.extract_text() for page in reader.pages])
                return text
        except FileNotFoundError:
            return f"文件不存在: {pdf_path}"
        except Exception as e:
            return f"读取失败: {str(e)}"
```

**语法知识点**：
```python
# 列表推导式
requirements_text = "\n".join([f"{i+1}. {req}" for i, req in enumerate(job_requirements)])

# 字典推导式
all_probabilities = {c: f"{p:.2%}" for c, p in zip(categories, probs[0].tolist())}

# with 上下文管理器
with torch.no_grad():  # 自动释放 GPU 内存
    probs = model(token_tensor)
```

**练习题**：
1. 用列表推导式筛选出简历中包含 "Python" 的行
2. 用 `with` 语句实现一个安全的文件读取函数

---

### 周三：Python 中高级语法（二）

**学习内容**：
- 装饰器（`@wraps`）
- 生成器（`yield`）
- 类型提示（`typing`, `TypedDict`）
- 面向对象（类、继承、属性）

**项目源码对照**：`app/core/llm.py`

```python
# 装饰器：记录 LLM 调用耗时
from functools import wraps
import time

def log_llm_call(func):
    @wraps(func)  # 保留原函数元数据
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"[LLM] {func.__name__} took {elapsed:.2f}s")
        return result
    return wrapper

@log_llm_call
def analyze_resume(resume_text: str) -> str:
    ...

# 生成器：流式返回 LLM 输出
def stream(self, messages: list[dict]):
    for chunk in self._llm.stream(messages):
        yield chunk.content  # 每次返回一个 chunk
```

**TypedDict**：`app/graph/interview_graph.py`
```python
from typing import TypedDict, Annotated, Sequence
import operator

class InterviewState(TypedDict):
    """面试状态 - 静态类型检查"""
    messages: Annotated[Sequence[str], operator.add]  # 消息列表，+= 累积
    current_step: str
    candidate_info: dict
    evaluation: dict
    is_complete: bool
```

**练习题**：
1. 写一个装饰器 `@retry`，失败时自动重试3次
2. 用生成器实现一个斐波那契数列函数

---

### 周四：异步编程 `async/await`

**学习内容**：
- 异步编程概念（事件循环、协程）
- `async`/`await` 语法
- 异步函数与同步函数的区别
- FastAPI 中的异步路由

**项目源码对照**：`app/core/llm.py` + `app/api/routes.py`

```python
# app/core/llm.py - 异步 LLM 调用
class LLMClient:
    async def ainvoke(self, messages: list[dict]) -> str:
        """异步调用 LLM"""
        response = await self._llm.ainvoke(messages)  # await 等待异步IO
        return response.content

# app/api/routes.py - FastAPI 异步路由
@router.post("/chat")
async def chat(request: ChatRequest):
    response = await chain.achat(request.message)  # 在 async 函数中调用异步方法
    return ChatResponse(response=response)
```

**为什么需要异步？**
- LLM API 调用是 IO 密集型（网络等待）
- 异步可以同时处理多个请求，不阻塞
- FastAPI 原生支持 async/await，性能远高于同步框架

**练习题**：
1. 写一个异步函数 `async_fetch(url)` 模拟异步请求
2. 将 `BasicChatChain.chat()` 改写为异步版本 `achat()`

---

### 周五：LLM API 调用实战

**学习内容**：
- OpenAI API 兼容接口调用方式
- 硅基流动 API（国内 OpenAI 替代）
- LangChain 的 `ChatOpenAI` 封装
- 对话上下文管理（消息历史）

**项目源码对照**：`app/core/llm.py`

```python
from langchain_openai import ChatOpenAI
from app.config import config

class LLMClient:
    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self._llm = self._init_llm()

    def _init_llm(self):
        if self.provider == "siliconflow":
            return ChatOpenAI(
                model=config.LLM_MODEL,
                api_key=config.SILICONFLOW_API_KEY,
                base_url="https://api.siliconflow.cn/v1",  # 硅基流动端点
                temperature=0.7,
                streaming=True,
            )
        elif self.provider == "openai":
            return ChatOpenAI(
                model=config.LLM_MODEL,
                api_key=config.OPENAI_API_KEY,
                base_url=config.OPENAI_API_BASE,
                temperature=0.7,
                streaming=True,
            )

    def invoke(self, messages: list[dict]) -> str:
        response = self._llm.invoke(messages)
        return response.content

    def stream(self, messages: list[dict]):
        for chunk in self._llm.stream(messages):
            yield chunk.content
```

**练习题**：
1. 申请硅基流动 API Key，配置 `.env` 文件
2. 修改 `get_llm()` 支持第三个 provider `zhipu`（智谱AI）

---

### 周六：Prompt 工程基础

**学习内容**：
- Prompt 的基本结构（System / User / Assistant）
- Few-shot Prompt（少样本提示）
- CoT (Chain of Thought) 思维链
- Prompt 优化技巧

**项目源码对照**：`app/core/prompt.py`

```python
# 基础问答
SIMPLE_QA_TEMPLATE = """你是招聘助手，请回答用户的问题。
问题：{question}
回答："""

# Few-shot 示例
FEWSHOT_EXAMPLES = [
    {"input": "5年经验Python工程师", "output": "技术能力强"},
    {"input": "3年经验，产品经理转开发", "output": "有产品思维，适合创新项目"},
]

def build_fewshot_prompt(question: str) -> str:
    example_text = "\n".join([f"输入：{e['input']}\n输出：{e['output']}" for e in FEWSHOT_EXAMPLES])
    return f"请根据以下示例判断：\n{example_text}\n\n新输入：{question}\n\n输出："

# CoT 思维链
COT_TEMPLATE = """你是一个专业的技术面试官。
问题：{question}
请按以下步骤思考：
1. 分析问题要求
2. 列出关键知识点
3. 给出具体回答
思考过程："""
```

**练习题**：
1. 写一个 Few-shot Prompt，让 LLM 判断简历适合的岗位级别
2. 用 CoT 方式写一个算法题解析的 Prompt

---

### 周日：结构化输出 + Pydantic 模型

**学习内容**：
- Pydantic 数据验证
- `PydanticOutputParser` 结构化输出
- LangChain 的 `output_parsers`
- 简历解析实战

**项目源码对照**：`app/core/prompt.py` + `app/core/parser.py`

```python
# app/core/prompt.py - Pydantic 输出模型
from pydantic import BaseModel, Field
from typing import Optional
from langchain_core.output_parsers import PydanticOutputParser

class ResumeInfo(BaseModel):
    name: str = Field(description="候选人姓名")
    age: Optional[int] = Field(description="年龄")
    education: str = Field(description="学历")
    work_experience_years: int = Field(description="工作年限")
    skills: list[str] = Field(description="技能列表")
    current_company: Optional[str] = Field(description="当前公司")
    expected_position: Optional[str] = Field(description="期望职位")
    salary_expectation: Optional[str] = Field(description="薪资期望")

resume_parser = PydanticOutputParser(pydantic_object=ResumeInfo)

# app/core/parser.py - 解析器
class ResumeParser:
    def __init__(self, provider: str = "siliconflow"):
        self.llm = get_llm(provider)
        self.chain = RESUME_ANALYSIS_TEMPLATE | self.llm._llm | resume_parser

    def parse(self, resume_text: str) -> dict:
        result = self.chain.invoke({"resume_text": resume_text})
        return result.model_dump()  # Pydantic Model -> dict
```

**练习题**：
1. 定义一个 `JobDescription` 模型，解析岗位描述
2. 用 `PydanticOutputParser` 让 LLM 返回 JSON 格式的面试问题列表

---

## 第2周：LangChain 核心 + FastAPI 后端开发

> **目标**：掌握 LangChain LCEL 表达式链，理解 FastAPI 路由和数据模型，独立完成简历解析 API。
>
> **项目对应模块**：`app/chains/basic_chain.py`、`app/api/routes.py`、`app/api/schemas.py`

### 周一：LangChain 核心概念

**学习内容**：
- LangChain 四大组件（Model / Prompt / Chain / Memory）
- LangChain Expression Language (LCEL) `|` 管道操作符
- `Runnable` 接口（`invoke` / `ainvoke` / `stream`）
- LangChain 与 LangChain Core 的区别

**项目源码对照**：`app/chains/basic_chain.py`

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from app.core.llm import get_llm

class BasicChatChain:
    def _build_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"你是一个专业的{self.role}。"),
            MessagesPlaceholder(variable_name="history"),  # 动态历史
            ("human", "{input}"),
        ])
        # LCEL 管道：prompt -> LLM -> 字符串解析器
        return prompt | self.llm._llm | StrOutputParser()

    def chat(self, input_text: str) -> str:
        return self.chain.invoke({"input": input_text, "history": []})
```

**LCEL 原理**：
```
input dict
  ↓
prompt (ChatPromptTemplate) → formatted string
  ↓
LLM (ChatOpenAI) → BaseMessage
  ↓
parser (StrOutputParser) → str
```

**练习题**：
1. 用 LCEL 构建一个翻译链（中文 → 英文）
2. 比较 `invoke` / `ainvoke` / `stream` 三种调用方式的区别

---

### 周二：LangChain 提示词模板

**学习内容**：
- `ChatPromptTemplate` 多消息模板
- `MessagesPlaceholder` 动态历史注入
- Prompt 模板组合与复用
- ReAct (Reasoning + Acting) 模式

**项目源码对照**：`app/core/prompt.py`

```python
# 多消息模板
RESUME_ANALYSIS_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的HR，擅长分析简历。
请以JSON格式输出，包含 name, age, education, work_experience_years, skills..."""),
    ("human", "请分析以下简历：\n{resume_text}"),
])

# 动态历史注入
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{role}。"),
    MessagesPlaceholder(variable_name="history"),  # ← 对话历史在这里注入
    ("human", "{input}"),
])

# ReAct 模板
REACT_TEMPLATE = """你是一个智能招聘助手。
目标：{task}
请按以下格式思考：
思考：你需要做什么？
行动：搜索 [关键词]
观察：从搜索结果中得到的信息
最终答案：..."""
```

**练习题**：
1. 写一个 `MessagesPlaceholder` 示例，演示如何注入空历史和非空历史
2. 实现一个 ReAct Prompt，模拟 HR 搜索候选人

---

### 周三：LangChain Chain 类型

**学习内容**：
- `LLMChain`（简单链）
- `ConversationChain`（带记忆的对话链）
- `RetrievalQA`（RAG 检索问答链）
- 自定义 Chain

**项目源码对照**：`app/chains/rag_chain.py`

```python
# RetrievalQA 链（LangChain 内置 RAG）
from langchain.chains import RetrievalQA

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",  # stuff / map_reduce / refine
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    return_source_documents=True,
)
result = qa_chain.invoke({"query": "张三有什么技能？"})
```

**练习题**：
1. 对比 `stuff` / `map_reduce` / `refine` 三种 chain_type 的适用场景
2. 实现一个自定义 `ConversationChain`，带摘要记忆

---

### 周四：FastAPI 基础

**学习内容**：
- FastAPI vs Flask vs Django 对比
- 路由定义（`@router.post`, `@router.get`）
- 请求体解析（Pydantic 模型）
- 响应模型与状态码
- 异步路由

**项目源码对照**：`app/api/routes.py`

```python
from fastapi import APIRouter, HTTPException, status
from app.api.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/api/v1", tags=["chat"])

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """对话接口"""
    if not request.message.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="消息不能为空"
        )
    try:
        response = await chain.achat(request.message)
        return ChatResponse(response=response, session_id=request.session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

**练习题**：
1. 实现一个 GET 路由 `/api/v1/health` 返回服务状态
2. 实现一个文件上传路由 `POST /api/v1/resume/upload`

---

### 周五：FastAPI 数据模型与依赖注入

**学习内容**：
- Pydantic BaseModel 定义请求/响应
- Field 验证与自定义校验器
- 依赖注入（`Depends`）
- 中间件与异常处理

**项目源码对照**：`app/api/schemas.py`

```python
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户消息")
    session_id: Optional[str] = None
    use_memory: bool = True

    @field_validator("message")
    @classmethod
    def message_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("消息不能为空或空白")
        return v

class ResumeParseRequest(BaseModel):
    resume_text: str = Field(..., description="简历文本内容")
    focus: Optional[str] = Field(None, description="分析重点")

class MatchSkillsRequest(BaseModel):
    resume_text: str
    job_requirements: List[str] = Field(..., min_length=1)

class SkillMatchResult(BaseModel):
    match_score: int = Field(ge=0, le=100, description="匹配分数 0-100")
    matched_skills: List[str]
    missing_skills: List[str]
    suggestions: List[str]
```

**练习题**：
1. 定义一个 `InterviewRequest`，包含候选人姓名、简历文本、岗位描述
2. 实现一个依赖 `get_current_user()` 验证 API Key

---

### 周六：FastAPI 项目结构与部署

**学习内容**：
- FastAPI 应用结构（router / schema / dependency）
- 中间件（CORS / 日志 / 限流）
- uvicorn 运行与热重载
- Docker 部署基础

**项目源码对照**：`app/main.py`

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    print("应用启动")
    yield
    print("应用关闭")

app = FastAPI(
    title="招聘助手 AI 应用",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
from app.api.routes import router
app.include_router(router)

# 健康检查
@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0"}
```

**练习题**：
1. 添加一个自定义中间件记录请求耗时
2. 用 Docker 打包 FastAPI 应用

---

### 周日：项目集成 - 简历解析 API 完成

**综合练习**：
整合本周内容，完成简历解析 API 的完整实现。

**要求**：
1. `POST /api/v1/resume/parse` - 解析简历文本
2. `POST /api/v1/resume/upload` - 上传 PDF 解析
3. `POST /api/v1/match/skills` - 技能匹配评估
4. 返回统一的 JSON 结构 `{success, data, error}`

**项目源码参考**：
```python
# app/api/routes.py
@router.post("/resume/parse")
async def parse_resume(request: ResumeParseRequest):
    parser = ResumeParser(provider="siliconflow")
    try:
        result = parser.parse(request.resume_text)
        return ResumeParseResponse(success=True, data=result)
    except Exception as e:
        return ResumeParseResponse(success=False, error=str(e))

@router.post("/resume/upload")
async def upload_resume(file: UploadFile = File(...)):
    processor = PDFProcessor()
    text = await processor.aextract_text_from_pdf(file)
    parser = ResumeParser()
    result = parser.parse(text)
    return ResumeParseResponse(success=True, data=result)
```

---

## 第3周：RAG 架构 + Milvus 向量库 + Gradio 前端

> **目标**：理解 RAG 全流程，掌握 Milvus 向量库操作，独立完成 Gradio 前端界面。
>
> **项目对应模块**：`app/retrieval/`、`app/chains/rag_chain.py`、`app/ui/gradio_app.py`

### 周一：RAG（检索增强生成）原理

**学习内容**：
- 为什么需要 RAG（解决幻觉、知识时效性问题）
- RAG 架构四大组件（Document / Embedding / VectorDB / LLM）
- RAG 流程：分块 → 嵌入 → 存储 → 检索 → 生成
- 常见 RAG 优化策略

**RAG 流程图**：
```
用户问题 → 向量化 → Milvus 检索 → Top-K 相关文档 → 拼接上下文 → LLM 生成 → 答案
```

**项目源码对照**：`app/chains/rag_chain.py`

```python
class RAGChain:
    def query(self, question: str) -> Dict[str, Any]:
        # 1. 检索相关文档
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.top_k})
        docs = retriever.get_relevant_documents(question)

        # 2. 构建上下文
        context = "\n\n".join([doc.page_content for doc in docs])

        # 3. LLM 生成
        prompt = ChatPromptTemplate.from_messages([
            ("system", "根据上下文回答，不要编造。"),
            ("human", "上下文：\n{context}\n\n问题：{question}"),
        ])
        chain = prompt | self.llm._llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        return {"answer": answer, "sources": docs}
```

**练习题**：
1. 手动实现一个简化版 RAG（不依赖 LangChain）
2. 分析 RAG 相比直接 LLM 问答的优势

---

### 周二：文本嵌入模型

**学习内容**：
- 文本向量化的原理（Word2Vec → Transformer → BERT → Sentence-Transformers）
- `sentence-transformers` 库使用
- HuggingFace Embeddings 与 LangChain 集成
- GPU 加速配置

**项目源码对照**：`app/retrieval/embedder.py`

```python
from langchain_huggingface import HuggingFaceEmbeddings

class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-large-zh-v1.5", device: str = "cuda"):
        self._embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},  # cuda / cpu / mps
            encode_kwargs={"normalize_embeddings": True},  # 余弦相似度用
        )

    def embed_text(self, text: str) -> List[float]:
        return self._embeddings.embed_query(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self._embeddings.embed_documents(texts)

# 批量嵌入（内存优化）
def batch_embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        all_embeddings.extend(embedder.embed_texts(batch))
    return all_embeddings
```

**练习题**：
1. 测试 `all-MiniLM-L6-v2` 和 `bge-large-zh-v1.5` 的向量维度
2. 比较 CPU 和 GPU 嵌入速度

---

### 周三：Milvus 向量数据库

**学习内容**：
- Milvus 架构（Collection / Partition / Segment）
- 向量索引类型（HNSW / IVF / DiskANN）
- Milvus Python SDK（`pymilvus`）
- CRUD 操作（创建/插入/查询/删除）

**项目源码对照**：`app/retrieval/milvus_client.py`

```python
from pymilvus import MilvusClient, Collection, CollectionNotExistException

class MilvusClient:
    def __init__(self, uri: str = "http://localhost:19530"):
        self.client = MilvusClient(uri=uri)

    def create_collection(self, collection_name: str, dim: int = 1024):
        schema = CollectionSchema(
            fields=[
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
            ],
            description="简历知识库"
        )
        self.client.create_collection(collection_name, schema, index_params={"HNSW": {"M": 16, "efConstruction": 200}})

    def insert(self, collection_name: str, data: List[Dict]):
        self.client.insert(collection_name, data)

    def search(self, collection_name: str, query_vector: List[float], top_k: int = 5):
        results = self.client.search(
            collection_name,
            data=[query_vector],
            limit=top_k,
            output_fields=["content"],
        )
        return results

    def delete_collection(self, collection_name: str):
        self.client.drop_collection(collection_name)
```

**启动 Milvus**：
```bash
docker run -d --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  milvusdb/milvus:v2.3.3
```

**练习题**：
1. 用 Milvus 存储 10 条简历片段，测试向量检索
2. 比较 HNSW 和 IVF 索引的搜索速度与精度

---

### 周四：PDF 处理与文本分块

**学习内容**：
- PDF 文本提取（`pypdf` / `pdfplumber`）
- 文本分块策略（固定大小 / 语义分割 / 递归分块）
- LangChain 的 `TextSplitter`
- 简历 RAG 最佳分块大小

**项目源码对照**：`app/retrieval/pdf_processor.py`

```python
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter

class TextChunker:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ". ", " "],
        )

    def chunk_text(self, text: str) -> List[str]:
        return self.splitter.split_text(text)

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        return self.splitter.split_documents(documents)

class PDFProcessor:
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        with open(pdf_path, "rb") as f:
            reader = PdfReader(f)
            return "\n".join([page.extract_text() for page in reader.pages])

    def process_resume_folder(self, folder: str):
        chunker = TextChunker()
        for filename in os.listdir(folder):
            if filename.endswith(".pdf"):
                text = self.extract_text_from_pdf(os.path.join(folder, filename))
                chunks = chunker.chunk_text(text)
                # 存入 Milvus...
```

**练习题**：
1. 实现一个按句子分块的 `SentenceSplitter`
2. 比较 `chunk_size=300/500/1000` 对 RAG 效果的影响

---

### 周五：高级 RAG 策略

**学习内容**：
- 混合检索（向量检索 + 关键词检索）
- Query 扩展与改写
- 重排序（Reranker）
- RAG 评估指标

**项目源码对照**：`app/chains/rag_chain.py` - `AdvancedRAGChain`

```python
class AdvancedRAGChain:
    def query_with_rerank(self, question: str) -> Dict:
        # 1. 检索更多候选
        retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
        docs = retriever.get_relevant_documents(question)

        # 2. TF-IDF 重排序
        reranked = self._simple_rerank(question, docs)

        # 3. 取 Top-3
        context = "\n\n".join([doc.page_content for doc in reranked[:3]])
        answer = chain.invoke({"context": context, "question": question})
        return {"answer": answer, "sources": reranked[:3]}

    def _simple_rerank(self, query: str, docs: List) -> List:
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = [doc.page_content for doc in docs]
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([query] + texts)
        similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
        sorted_indices = similarities.argsort()[::-1]
        return [docs[i] for i in sorted_indices]
```

**练习题**：
1. 实现 BM25 关键词检索（替代 TF-IDF）
2. 接入 BAAI/bge-reranker-base 模型做精确重排序

---

### 周六：Gradio 基础与界面开发

**学习内容**：
- Gradio vs Streamlit vs React 对比
- `Blocks` / `Interface` / `ChatInterface` 三种写法
- 组件（Textbox / Button / Chatbot / File / Slider）
- 事件绑定（`click` / `submit` / `change`）

**项目源码对照**：`app/ui/gradio_app.py`

```python
import gradio as gr

def create_gradio_app() -> gr.Blocks:
    with gr.Blocks(title="招聘助手 AI 应用") as app:
        gr.Markdown("# 招聘助手 AI 应用\n\n基于 LangChain + LangGraph + Milvus")

        with gr.Tab("💬 智能对话"):
            chatbot = gr.Chatbot(height=400)
            msg_input = gr.Textbox(label="输入消息", placeholder="请输入您的问题...")
            with gr.Row():
                submit_btn = gr.Button("发送", variant="primary")
                clear_btn = gr.Button("清空对话")

            # 事件绑定
            submit_btn.click(chat_response, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
            msg_input.submit(chat_response, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
            clear_btn.click(clear_chat, outputs=[msg_input, chatbot])

        with gr.Tab("📄 简历解析"):
            resume_input = gr.Textbox(label="简历文本", lines=10)
            parse_btn = gr.Button("解析", variant="primary")
            parse_result = gr.Textbox(label="结果", lines=12, interactive=False)
            parse_btn.click(parse_resume, inputs=[resume_input], outputs=[parse_result])

    return app
```

**练习题**：
1. 用 Gradio 实现一个计算器界面（加减乘除）
2. 用 `gr.ChatInterface` 重写对话功能

---

### 周日：Gradio 进阶与状态管理

**学习内容**：
- 全局状态管理（`AppState` 类）
- 多标签页开发
- 文件上传与处理
- Gradio 部署（`share=True` / HuggingFace Spaces）

**项目源码对照**：`app/ui/gradio_app.py`

```python
class AppState:
    """全局状态管理"""
    def __init__(self):
        self.chat_chain = BasicChatChain(role="招聘助手")
        self.resume_parser = ResumeParser()
        self.skill_matcher = SkillMatchChain()
        self.rag_chain = None          # 延迟初始化
        self.interview_agent = None

    def reset(self):
        self.chat_chain.clear_history()

app_state = AppState()

def chat_response(message: str, history: List) -> Tuple[str, List]:
    if not message.strip():
        return "", history
    response = app_state.chat_chain.chat(message)
    history.append((message, response))
    return "", history  # 返回（清空输入，更新历史）

def launch_app():
    app = create_gradio_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
```

**练习题**：
1. 为简历解析添加 PDF 文件上传功能
2. 实现 `AppState` 的持久化（重启后恢复会话）

---

## 第4周：LangGraph Agent + PyTorch 深度学习

> **目标**：理解 LangGraph 状态机原理，掌握 Agent 开发，理解 PyTorch 基础，完成模拟面试 Agent。
>
> **项目对应模块**：`app/graph/interview_graph.py`、`app/core/parser.py`（PyTorch 部分）

### 周一：LangGraph 核心概念

**学习内容**：
- 为什么需要 LangGraph（复杂多步骤 Agent）
- 状态机与状态图（StateGraph）
- 节点（Node）与边（Edge）
- 条件边与条件路由

**项目源码对照**：`app/graph/interview_graph.py`

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class InterviewState(TypedDict):
    messages: list  # 消息列表
    current_step: str
    candidate_info: dict
    evaluation: dict
    is_complete: bool

# 构建状态图
workflow = StateGraph(InterviewState)

# 添加节点
workflow.add_node("start", start_interview)
workflow.add_node("self_intro", handle_self_intro)
workflow.add_node("tech_eval", handle_tech_eval)
workflow.add_node("final", handle_final)

# 添加边
workflow.add_edge("start", "self_intro")
workflow.add_edge("self_intro", "tech_eval")
workflow.add_edge("tech_eval", END)

workflow.set_entry_point("start")
agent = workflow.compile()
```

**练习题**：
1. 用 LangGraph 实现一个订单处理状态机（下单 → 支付 → 发货 → 送达）
2. 添加条件边实现分支路由

---

### 周二：LangGraph 节点函数与状态更新

**学习内容**：
- 节点函数签名（接收 state，返回 state）
- 状态更新策略（替换 vs 合并）
- `Annotated` + `operator.add` 累积消息
- 多 Agent 协作模式

**项目源码对照**：

```python
from typing import Annotated
import operator
from langchain_core.messages import HumanMessage, AIMessage

class InterviewState(TypedDict):
    messages: Annotated[list, operator.add]  # += 操作累积消息
    current_step: str
    candidate_info: dict
    evaluation: dict
    is_complete: bool

def handle_tech_eval(state: InterviewState) -> InterviewState:
    """节点函数：处理技术评估"""
    messages = state["messages"]
    last_answer = messages[-1].content if messages else ""

    # 计算技术评分
    tech_score = min(10, max(1, len(last_answer.split()) // 20))

    new_evaluation = state.get("evaluation", {}).copy()
    new_evaluation["tech_score"] = tech_score

    # 构建下一个问题
    next_question = "请介绍一下你最近的项目经历。"
    new_messages = messages + [
        AIMessage(content=next_question)
    ]

    return {
        **state,  # 展开原状态
        "messages": new_messages,
        "current_step": "project_discuss",
        "evaluation": new_evaluation,
        "is_complete": False,
    }
```

**练习题**：
1. 实现一个「心理测试 Agent」，根据回答给出性格分析
2. 比较 `state["messages"].append()` 和 `Annotated[list, operator.add]` 的区别

---

### 周三：LangGraph 面试 Agent 完整实现

**学习内容**：
- 多步骤面试流程设计
- 评估体系（技术/项目/行为）
- Agent 与 LLM 的结合
- 最终评估报告生成

**项目源码对照**：`app/graph/interview_graph.py`

```python
class InterviewAgent:
    def __init__(self):
        self.llm = get_llm(provider="siliconflow")
        self.workflow = create_interview_graph()  # 构建状态图
        self.graph = self.workflow.compile()

    def start(self, candidate_name: str) -> str:
        initial_state = {
            "messages": [],
            "current_step": "start",
            "candidate_info": {"name": candidate_name},
            "evaluation": {},
            "is_complete": False,
        }
        result = self.graph.invoke(initial_state)
        return result["messages"][-1].content

    def respond(self, state: dict, user_input: str) -> dict:
        state["messages"] = state["messages"] + [HumanMessage(content=user_input)]
        result = self.graph.invoke(state)
        return result

# 面试流程
def create_interview_graph():
    workflow = StateGraph(InterviewState)
    workflow.add_node("start", start_interview)
    workflow.add_node("self_intro", handle_self_intro)
    workflow.add_node("tech_eval", handle_tech_eval)
    workflow.add_node("project_discuss", handle_project_discuss)
    workflow.add_node("behavioral", handle_behavioral)
    workflow.add_node("final", handle_final)
    workflow.add_edge("start", "self_intro")
    workflow.add_edge("self_intro", "tech_eval")
    workflow.add_edge("tech_eval", "project_discuss")
    workflow.add_edge("project_discuss", "behavioral")
    workflow.add_edge("behavioral", "final")
    workflow.add_edge("final", END)
    workflow.set_entry_point("start")
    return workflow
```

**练习题**：
1. 添加「编码测试」步骤，生成算法题并评估答案
2. 实现面试中断恢复功能（保存状态到文件）

---

### 周四：PyTorch 基础与张量操作

**学习内容**：
- PyTorch vs TensorFlow vs JAX 对比
- 张量创建与操作
- 自动求导（`autograd`）
- GPU 加速（CUDA）

**项目源码对照**：`app/core/parser.py`（PyTorch 部分）

```python
import torch
import torch.nn as nn

# 检查 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 张量创建
x = torch.randn(3, 4)  # 正态分布
y = torch.zeros(2, 3)  # 全零
z = torch.tensor([1.0, 2.0, 3.0])  # 从列表创建

# GPU 操作
x_gpu = x.to(device)
y_gpu = x_gpu @ x_gpu.T  # 矩阵乘法

# 自动求导
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2
y.sum().backward()  # 求导
print(x.grad)  # tensor([2., 4., 6.])
```

**练习题**：
1. 实现两个矩阵的乘法，分别在 CPU 和 GPU 上运行，比较速度
2. 用 `autograd` 求函数 `f(x) = x^3 - 2x^2 + 1` 的导数

---

### 周五：PyTorch 神经网络基础

**学习内容**：
- `nn.Module` 自定义网络
- 全连接层、激活函数、Dropout
- 损失函数与优化器
- 训练循环

**项目源码对照**：`app/core/parser.py`

```python
class ResumeClassifier(nn.Module):
    """简历分类模型"""
    def __init__(self, vocab_size: int = 10000, embed_dim: int = 128, num_classes: int = 5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(256, num_classes)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        last_hidden = lstm_out[:, -1, :]  # 取最后一个 hidden state
        logits = self.fc(last_hidden)
        return self.softmax(logits)

# 训练循环
model = ResumeClassifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(100):
    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
```

**练习题**：
1. 实现一个 3 层全连接网络（MLP）对手写数字分类
2. 保存/加载模型权重（`torch.save` / `torch.load`）

---

### 周六：PyTorch 简历分类模型实战

**综合练习**：
完成简历分类模型的训练和推理。

**模型设计**：
- 输入：简历文本（分词后 token ID 序列）
- 输出：5 个类别（后端开发 / 前端开发 / 全栈开发 / AI/ML / 运维）
- 架构：Embedding → BiLSTM → FC → Softmax

**代码实现**：
```python
# 1. 准备数据
class ResumeDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
        )
        return {
            "input_ids": torch.tensor(encoding["input_ids"]),
            "label": torch.tensor(self.labels[idx]),
        }

# 2. 训练
def train_model(model, train_loader, epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(batch["input_ids"])
            loss = criterion(outputs, batch["label"])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

# 3. 推理
def classify_resume(text: str, model, tokenizer, categories):
    model.eval()
    with torch.no_grad():
        encoding = tokenizer(text, return_tensors="pt")
        probs = model(encoding["input_ids"])
        pred_class = categories[torch.argmax(probs, dim=1).item()]
        confidence = probs[0][torch.argmax(probs, dim=1)].item()
    return {"category": pred_class, "confidence": f"{confidence:.2%}"}
```

**练习题**：
1. 添加 Early Stopping 防止过拟合
2. 使用 TensorBoard 可视化训练过程

---

### 周日：项目收尾与总结

**本周完成目标**：
- [ ] 模拟面试 Agent 完整运行
- [ ] 简历分类模型训练完成
- [ ] 所有模块联调测试

**代码整合**：
```python
# run.py - 统一启动入口
def main():
    args = parse_args()

    if args.api and args.ui:
        # 同时启动 FastAPI + Gradio
        import threading
        threading.Thread(target=start_fastapi, daemon=True).start()
        start_gradio()
    elif args.api:
        start_fastapi()
    elif args.ui:
        start_gradio()

if __name__ == "__main__":
    main()
```

**四周学习总结**：

| 技术点 | 掌握程度 | 项目对应模块 |
|--------|---------|-------------|
| Python 中高级语法 | ✅ 能独立使用 | 所有文件 |
| LLM API 调用 | ✅ 支持多 provider | `app/core/llm.py` |
| Prompt 工程 | ✅ CoT/ReAct/Few-shot | `app/core/prompt.py` |
| LangChain LCEL | ✅ 能构建自定义链 | `app/chains/` |
| FastAPI | ✅ REST API 开发 | `app/api/routes.py` |
| RAG 架构 | ✅ 全流程实现 | `app/chains/rag_chain.py` |
| Milvus 向量库 | ✅ CRUD + 检索 | `app/retrieval/milvus_client.py` |
| Gradio 前端 | ✅ 多标签页 UI | `app/ui/gradio_app.py` |
| LangGraph Agent | ✅ 状态机设计 | `app/graph/interview_graph.py` |
| PyTorch 基础 | ✅ 能训练简单模型 | `app/core/parser.py` |

---

## 附录

### A. 环境安装清单

```bash
# 核心依赖
pip install fastapi uvicorn langchain langchain-core langchain-community
pip install langchain-openai langchain-huggingface langgraph gradio
pip install pymilvus pypdf sentence-transformers torch

# 可选
pip install pydantic-settings aiofiles python-multipart
```

### B. Docker 启动

```bash
# Milvus 向量数据库
docker run -d --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  milvusdb/milvus:v2.3.3

# 或 docker-compose
docker-compose up -d
```

### C. API Key 配置

```bash
# .env
SILICONFLOW_API_KEY=your-key-here
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
```

### D. 每日代码任务模板

```
00_基础（30分钟）
  → 阅读文档 + 敲一遍示例代码

01_对照项目（1小时）
  → 在项目中找到对应模块的代码
  → 理解每一行代码的作用

02_修改实验（1小时）
  → 改动代码，测试不同效果
  → 记录发现的问题和解决思路

03_总结输出（30分钟）
  → 用自己的话写学习笔记
  → 记录未解决的问题
```

---

*计划版本: 1.0*
*制定日期: 2026-04-24*
*适用对象: C# 转型 AI 应用开发者*
*学习方式: 边做边学，以项目驱动*