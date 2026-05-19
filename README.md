# 招聘助手 AI 应用

基于 LangChain + LangGraph + Milvus + Gradio + FastAPI 的智能招聘系统，涵盖 Python 全栈知识点。

## 功能特性

- 💬 **智能对话** - 支持上下文的对话机器人
- 📄 **简历解析** - 从 PDF 或文本提取结构化信息
- 🎯 **技能匹配** - 评估候选人与岗位的匹配度
- 📚 **RAG 问答** - 基于向量检索的简历知识库问答
- 🎤 **模拟面试** - LangGraph 驱动的多步骤面试 Agent

## 技术栈

| 模块 | 技术 |
|------|------|
| LLM 调用 | LangChain + OpenAI API / 硅基流动 |
| Prompt 工程 | CoT, ReAct, Few-shot, 结构化输出 |
| 向量数据库 | Milvus + sentence-transformers |
| RAG | LangChain RAG Chain + 混合检索 |
| Agent | LangGraph StateGraph |
| 后端框架 | FastAPI + uvicorn |
| 前端界面 | Gradio |
| 深度学习 | PyTorch (简历分类模型) |

## 项目结构

```
recruitment_assistant/
├── app/
│   ├── main.py              # FastAPI 入口
│   ├── config.py            # 配置管理
│   ├── api/
│   │   ├── routes.py        # API 路由
│   │   └── schemas.py       # Pydantic 模型
│   ├── core/
│   │   ├── llm.py           # LLM 调用
│   │   ├── prompt.py        # Prompt 模板
│   │   └── parser.py        # 简历解析 + PyTorch
│   ├── chains/
│   │   ├── basic_chain.py   # 基础对话链
│   │   └── rag_chain.py     # RAG 检索链
│   ├── graph/
│   │   └── interview_graph.py  # LangGraph 面试流程
│   ├── retrieval/
│   │   ├── milvus_client.py   # Milvus 客户端
│   │   ├── embedder.py         # 嵌入模型
│   │   └── pdf_processor.py   # PDF 处理
│   └── ui/
│       └── gradio_app.py    # Gradio 前端
├── data/
│   └── resume_samples/      # 示例简历
├── tests/
├── requirements.txt
└── run.py
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动 Milvus（向量数据库）

```bash
# 使用 docker-compose
docker-compose up -d

# 或手动启动
docker run -d --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  milvusdb/milvus:v2.3.3
```

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入 API Key
```

### 4. 启动服务

```bash
# 启动全部服务（FastAPI + Gradio）
python run.py

# 或分别启动
python run.py --api     # 仅 API
python run.py --ui      # 仅前端
```

### 5. 访问界面

- Gradio 前端：http://localhost:7860
- FastAPI 文档：http://localhost:8000/docs
- API 健康检查：http://localhost:8000/health

## API 接口

### 对话

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "你好"}'
```

### 简历解析

```bash
# 文本解析
curl -X POST http://localhost:8000/api/v1/resume/parse \
  -H "Content-Type: application/json" \
  -d '{"resume_text": "张三，5年Python开发经验..."}'

# PDF 上传
curl -X POST http://localhost:8000/api/v1/resume/upload \
  -F "file=@resume.pdf"
```

### 技能匹配

```bash
curl -X POST http://localhost:8000/api/v1/match/skills \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "5年Python，熟悉Django",
    "job_requirements": ["Python 3年+", "Web框架"]
  }'
```

### RAG 问答

```bash
curl -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "谁有Python经验？"}'
```

### 开始面试

```bash
curl -X POST http://localhost:8000/api/v1/interview/start \
  -H "Content-Type: application/json" \
  -d '{"candidate_name": "张三"}'
```

## 学习路径

按四周计划学习，每天的代码都在这个项目里有对应实现：

| 周 | 主题 | 对应代码 |
|----|------|---------|
| 第1周 | Python基础 + LLM API + Prompt | `app/core/` |
| 第2周 | LangChain + FastAPI | `app/chains/`, `app/api/` |
| 第3周 | RAG + Milvus + Gradio | `app/retrieval/`, `app/ui/` |
| 第4周 | LangGraph + PyTorch | `app/graph/`, `app/core/parser.py` |

## 注意事项

1. **API Key**: 必须配置 `.env` 才能调用 LLM
2. **Milvus**: RAG 功能需要 Milvus 运行
3. **GPU**: 向量模型支持 GPU 加速，设备配置 `EMBEDDING_DEVICE=cuda`
4. **简历文件夹**: 默认 `data/resume_samples/`，放入 PDF 即可测试

## License

MIT