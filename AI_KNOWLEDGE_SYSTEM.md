# AI 应用开发核心知识体系

> 本文档系统整理 AI 应用开发的核心知识体系，覆盖 RAG、Agent、LangChain/LangGraph、向量数据库、Prompt 工程五大领域。适合面试前查漏补缺，也适合系统性学习。

---

## 目录

1. [RAG 检索增强生成](#1-rag-检索增强生成)
2. [Agent 智能体](#2-agent-智能体)
3. [LangChain 与 LangGraph](#3-langchain-与-langgraph)
4. [向量数据库与 Embedding](#4-向量数据库与-embedding)
5. [Prompt 工程与模型调优](#5-prompt-工程与模型调优)
6. [高频面试题汇总](#6-高频面试题汇总)

---

## 1. RAG 检索增强生成

### 1.1 什么是 RAG

**RAG = Retrieval Augmented Generation（检索增强生成）**

核心思想：不让 LLM 凭空编造（幻觉），而是在生成回答前，先从知识库检索相关文档，再让 LLM 基于这些文档生成答案。

```
用户问题 → 检索 → 相关文档 → 加入 Prompt → LLM 生成 → 最终回答
```

**为什么需要 RAG：**
- LLM 知识有截止日期，无法回答实时问题
- LLM 在垂直领域（企业内部知识）上知识不足
- 直接让 LLM 回答可能胡编乱造
- RAG 可以追溯答案来源，提高可信度

### 1.2 RAG 核心流程

RAG 分为两个阶段：

#### 阶段一：索引（Indexing）— 离线构建

```
文档 → 分块（Chunking） → Embedding → 向量数据库
```

**分块策略（Chunking）：**
- 固定大小分块：如 500 token/块， overlap 50 token
- 按语义分块：用大模型判断句子边界
- 按结构分块：标题、段落、表格分开处理
- 分块大小影响召回率和精度：太大丢失细节，太小丢失上下文

**Embedding 模型：**
- OpenAI text-embedding-ada-002 / text-embedding-3
- 国产：智谱 Embedding、硅基流动 embedding
- 开源：sentence-transformers（你的项目在用）

#### 阶段二：检索（Retrieval）— 在线查询

```
用户问题 → Embedding → 向量数据库检索 → Top-K 相关文档 → 送给 LLM
```

**检索方式：**
- 纯向量检索（语义相似度）
- 关键词检索（BM25）
- 混合检索（向量 + BM25 加权）

### 1.3 RAG 优化策略（面试常问）

#### 问题1：召回率低怎么办？

**答案：**
1. 优化分块大小：小块有助于精确匹配，大块有助于保留上下文
2. 混合检索：结合语义检索和关键词检索
3. 查询扩展：用 LLM 把问题改写成 3 个不同表达
4. 重排序（Rerank）：先用向量检索召回 10 条，再用交叉编码器重排取前 3
5. 迭代检索：第一次检索结果不满意，让 LLM 分析后再次检索

#### 问题2：上下文太长、超出模型限制怎么办？

**答案：**
1. 限制召回数量：top_k 不宜太大
2. 选择性上下文：只选最相关的片段，不是整块文档
3. 摘要压缩：用 LLM 先对检索结果做摘要再送入最终生成
4. Parent-Document 检索：大块索引，但检索时先命中 chunk，再拉取对应的 parent doc

#### 问题3：如何评估 RAG 效果？

**答案：**
- 检索指标：Recall@K（召回率）、MRR（平均排名倒数）
- 生成指标：答案准确率、BLEU、ROUGE、答题完整性
- 端到端：人工评估 + A/B 测试

### 1.4 RAG 架构变体

| 类型 | 适用场景 | 你的项目对应 |
|------|----------|-------------|
| 基础 RAG | 简单问答 | `RAGChain` |
| 高级 RAG（加重排序） | 精度要求高 | `AdvancedRAGChain.query_with_rerank` |
| 检索式 RAG | 简历问答 | `ResumeQARetrievalChain` |

---

## 2. Agent 智能体

### 2.1 什么是 Agent

**Agent = LLM + 工具（Tools）+ 规划（Planning）+ 记忆（Memory）**

Agent 的核心区别是：LLM 不只是生成文字，而是能**做出决策**、**调用工具**、**完成多步骤任务**。

```
Agent = 大脑（LLM）+ 眼睛耳朵（工具）+ 手脚（执行）+ 记忆
```

### 2.2 Agent 的核心组件

#### Tools（工具）

Agent 能调用的外部能力：
- 搜索（Google、Wikipedia）
- 数据库查询
- API 调用（天气、股票）
- 文件读写
- 代码执行

**你的项目中的工具：**
面试流程中的状态转换节点，本质上就是一种工具化的 action。

#### Planning（规划）

Agent 需要把复杂任务拆解为多个步骤：
- 任务分解（Task Decomposition）：一次性规划所有步骤
- 逐步执行（Step-by-Step）：ReAct 模式，边做边想
- 自我反思（Reflection）：结果不好时重新规划

#### Memory（记忆）

- **短期记忆**：当前对话上下文（你在 `basic_chain.py` 用 `self.history` 实现的）
- **长期记忆**：持久化存储，跨会话使用（LangGraph 的 `MemorySaver`）
- **向量记忆**：把历史对话也向量化，检索相关内容

### 2.3 Agent 范式

#### ReAct（Reason + Act）

最经典的 Agent 范式，循环执行：
```
Thought（思考）→ Action（行动）→ Observation（观察）→ 重复直到完成
```

**你的项目面试流程中实际上实现了这个模式**，每个 `handle_xxx` 函数就是在做 Thought + Action。

#### Plan-and-Execute

先规划所有步骤，再按顺序执行。适合步骤固定的场景（如面试流程）。

#### MRKL（模块化推理知识系统）

不同类型的工具由不同专家处理，综合决策。

### 2.4 面试常问问题

**问题：什么时候用 Agent，什么时候用简单 Chain？**

| 场景 | 推荐方案 |
|------|----------|
| 固定流程、固定输出 | LCEL Chain（如简单问答） |
| 多步骤、需要判断下一步 | Agent（如面试流程） |
| 复杂多轮对话、有状态 | LangGraph（带状态机） |
| 需要外部工具调用 | Agent + Tools |

**问题：Agent 的局限性有哪些？**

1. LLM 推理不确定性 — 同样的输入可能产生不同的工具调用
2. 步数过多容易累积误差 — 需要限制最大步数
3. 工具调用成本高 — 每次工具调用都是一次 LLM 调用
4. 调试困难 — 决策链路不透明

---

## 3. LangChain 与 LangGraph

### 3.1 LangChain 架构分层

```
┌─────────────────────────────────────┐
│  Application Layer（应用层）          │
│  Chains、Agents、Memory、Tools        │
├─────────────────────────────────────┤
│  Model Layer（模型层）                │
│  Chat Models、Embeddings、LLMs       │
├─────────────────────────────────────┤
│  Integration Layer（集成层）          │
│  第三方 API、数据库、向量库            │
└─────────────────────────────────────┘
```

### 3.2 LCEL（LangChain Expression Language）

LCEL 是 LangChain 的链式调用语法，用 `|` 拼接组件：

```python
prompt | llm | output_parser
```

**优势：**
- 统一接口，所有组件可组合
- 内置流式支持、异步支持
- 自动处理并发、批处理
- 易于调试和扩展

**你的项目中的例子：**
```python
# rag_chain.py
chain = prompt | self.llm._llm | StrOutputParser()
answer = chain.invoke({"context": context, "question": question})
```

### 3.3 LangChain 核心概念

| 概念 | 说明 | 你的项目对应 |
|------|------|-------------|
| `ChatPromptTemplate` | 消息模板 | `RAGChain.query()` 中的 system+human prompt |
| `MessagesPlaceholder` | 动态注入消息历史 | `BasicChatChain` 的 history 注入 |
| `StrOutputParser` | 解析字符串输出 | 几乎所有 chain 的最后一环 |
| `RunnablePassthrough` | 透传输入 | 条件分支中转 |
| `RunnableLambda` | 把函数转成 Runnable | 自定义处理逻辑 |

### 3.4 LangGraph 核心概念

LangGraph 是 LangChain 的扩展，专门用于**有状态、多步骤的 Agent**。

#### State（状态）

状态是一个 dict，每个节点可以读写：

```python
class InterviewState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]  # 消息历史，增量累加
    current_step: str                                          # 当前步骤
    candidate_info: dict                                       # 候选人信息
    evaluation: dict                                           # 评估结果
    is_complete: bool                                          # 是否完成
```

#### Node（节点）

节点是一个函数，接收状态，返回状态更新：

```python
def handle_tech_eval(state: InterviewState) -> InterviewState:
    # 读取状态
    messages = state["messages"]
    
    # 处理逻辑...
    
    # 返回状态更新（增量更新，不是全量覆盖）
    return {
        "messages": state["messages"] + [new_message],
        "current_step": "project_discuss",
    }
```

#### Edge（边）

- **普通边**：`workflow.add_edge("start", "self_intro")` — 确定性的下一步
- **条件边**：`workflow.add_conditional_edges(...)` — 根据状态动态决定下一步

```python
def should_expand(state: InterviewState) -> str:
    score = state.get("evaluation", {}).get("tech_score", 0)
    return "full_review" if score >= 8 else "quick_review"

workflow.add_conditional_edges(
    "tech_eval",
    should_expand,
    {"full_review": "project_discuss", "quick_review": "behavioral"},
)
```

#### Checkpoint（检查点）

状态持久化，让图可以暂停和恢复：
```python
from langgraph.checkpoint.memory import MemorySaver
checkpointer = MemorySaver()
return workflow.compile(checkpointer=checkpointer)
```

### 3.5 LangChain vs LangGraph 选型

| 场景 | 推荐 |
|------|------|
| 简单问答、固定流程 | LangChain LCEL Chain |
| 多步骤、有分支、有循环 | LangGraph |
| 需要长期记忆、会话恢复 | LangGraph + Checkpoint |
| 需要并行处理多个任务 | LangGraph + Send（广播） |

---

## 4. 向量数据库与 Embedding

### 4.1 向量数据库核心概念

向量数据库存储高维向量，支持**近似最近邻（ANN）**检索。

**为什么不用精确搜索（KNN）？**
- 数据量大了以后，KNN 搜索成本 O(N)，无法扩展
- ANN 通过索引把搜索成本降到 O(log N) 或 O(1)

### 4.2 索引算法

| 算法 | 原理 | 适用场景 | 你的项目 |
|------|------|----------|----------|
| FLAT | 暴力精确搜索 | 小数据、精度优先 | 基准对比 |
| IVF（倒排索引） | 先聚类再搜索 | 中等规模 | 通用 |
| HNSW（导航小世界图） | 多层图快速扩展 | 大规模、高QPS | Milvus 默认 |
| PQ（乘积量化） | 向量压缩 | 内存受限场景 | 大规模数据 |

**HNSW 核心参数：**
- `M`：每层连接数。越大精度越高，但内存和插入成本也高
- `efConstruction`：构建时的动态列表大小。越大索引越精确，但构建越慢
- `efSearch`：搜索时的动态列表大小。越大召回率越高，但延迟也越高

### 4.3 距离度量

| 度量 | 适用场景 |
|------|----------|
| 余弦相似度（Cosine） | 文本嵌入、语义相似度（你的项目用这个） |
| 欧氏距离（L2） | 图像特征、推荐系统 |
| 内积（IP） | 归一化后的向量 |

### 4.4 Embedding 模型

**如何选择 Embedding 模型：**
- 中文任务：用中文模型或支持中文的模型
- 维度：维度越高精度通常越高，但存储和检索成本也高（常用 768、1024、1536）
- 序列长度：输入最大 token 数

**常见 Embedding 模型：**
- OpenAI：text-embedding-ada-002（1536维）、text-embedding-3-small（1536维）
- 国产：智谱 GLM-Embedding、硅基流动 Embedding
- 开源：moka-ai/m3e-base（中文）、BAAI/bge-large-zh（中文）

**你的项目用的是什么：**
`app/retrieval/embedder.py` → `sentence-transformers`（开源英文模型）

### 4.5 面试常问问题

**问题：如何提升向量检索的召回率？**

1. 换更好的 Embedding 模型（中文场景用中文模型）
2. 调整 top_k：先多召回再重排
3. 混合检索：向量 + BM25
4. 调整 HNSW 参数：增大 M 和 efSearch
5. 优化分块策略：保留更多上下文

**问题：向量数据库和传统数据库的区别？**

| | 传统数据库 | 向量数据库 |
|---|---|---|
| 存储内容 | 结构化数据 | 高维向量 |
| 搜索方式 | 精确匹配、索引 | 近似最近邻 |
| 典型场景 | CRUD、报表 | 语义检索、推荐 |

---

## 5. Prompt 工程与模型调优

### 5.1 Prompt 核心原则

1. **清晰具体**：任务描述要明确，不要让模型猜
2. **结构化输出**：用 XML、JSON、Markdown 结构化
3. **示例（Few-shot）**：给 1-3 个例子效果通常很好
4. **角色设定**：给 AI 一个身份（"你是一个资深HR"）

### 5.2 主流 Prompt 技巧

#### Zero-shot / Few-shot

```
Zero-shot：直接提问
"翻译：Hello world → "

Few-shot：给例子
"翻译：
Hello → 你好
Good morning → 早上好
Hello world → ?"
```

#### CoT（Chain of Thought）

让模型先推理再回答，提高复杂任务的准确性：

```
问题：小明有5个苹果，小红给了他3个，小明吃掉了2个，还剩几个？
推理：
1. 小明原有5个苹果
2. 小红给了3个，所以有 5+3=8 个
3. 吃掉了2个，所以有 8-2=6 个
答案：6 个
```

#### ReAct（Reason + Act）

结合推理和工具调用：
```
思考：我需要搜索这部电影的上映时间
行动：search_movie("电影名")
观察：结果显示是2023年
答案：这部电影是2023年上映的
```

#### Skeleton-of-Thought（骨架思维）

先让模型输出大纲，再逐步填充详细内容，可以加速生成：

```
第一步：输出文章大纲
第二步：按大纲逐节详细展开
```

### 5.3 Prompt 调试技巧

**问题：模型输出不稳定（幻觉、格式错误）**

1. 减少 temperature（0.1-0.3）
2. 更详细的指令
3. 增加输出格式约束（JSON Schema、regex）
4. 后处理：用程序校验和修正输出

**问题：模型不遵循指令**

1. 在 prompt 中加"如果无法回答，请说不知道"
2. 强化约束词（"必须"、"禁止"）
3. 用更强的模型

### 5.4 模型参数调优

| 参数 | 说明 | 建议 |
|------|------|------|
| temperature | 随机性。0=确定，1=最大随机 | 创意任务 0.7-0.9，精确任务 0.1-0.3 |
| top_p | 核采样。控制候选词范围 | 通常 0.9-0.95，与 temperature 二选一 |
| max_tokens | 最大生成 token 数 | 根据任务长度设置，避免浪费 |
| presence_penalty | 惩罚已出现过的词 | 增加多样性 |

---

## 6. 高频面试题汇总

### 6.1 RAG 相关

**Q1：RAG 的核心流程是什么？**
> 离线阶段：文档 → 分块 → Embedding → 向量数据库
> 在线阶段：用户问题 → Embedding → 检索 → 送入 LLM 生成

**Q2：分块策略有哪些？如何选择？**
> 固定大小（简单高效）、语义分块（按句子/段落）、结构分块（按标题）。根据文档结构和检索粒度需求选择。

**Q3：召回率低怎么排查？**
> 检查 Embedding 模型是否匹配中文场景 → 调整分块大小 → 尝试混合检索 → 加重排序 → 迭代检索。

**Q4：向量检索和关键词检索的区别？**
> 关键词（BM25）精确匹配，适合专业术语；向量检索语义匹配，适合同义词和语义理解。混合检索结合两者优点。

### 6.2 Agent 相关

**Q5：Agent 和 Chain 的区别？**
> Chain 是固定流程，Agent 可以动态决定下一步用什么工具、跳转到哪个节点。Agent 适合多步骤、有分支的场景。

**Q6：Agent 有什么局限性？**
> 推理不确定性、步数过多累积误差、工具调用成本高、调试困难。通常需要限制最大步数（max_iterations）。

**Q7：ReAct 范式的步骤？**
> Thought（思考当前情况）→ Action（执行工具）→ Observation（获取结果）→ 循环直到得到最终答案。

### 6.3 LangChain/LangGraph 相关

**Q8：LCEL 的 `|` 操作符是什么意思？**
> 把前一个 Runnable 的输出作为下一个 Runnable 的输入，形成管道。如 `prompt | llm | output_parser`。

**Q9：LangGraph 中 State 和 Node 的关系？**
> State 是共享状态字典，Node 是读写 State 的函数。每个 Node 返回对 State 的增量更新（不是全量覆盖）。

**Q10：什么场景用 LangGraph 而不是 LangChain？**
> 需要多步骤、有条件分支、有循环、有状态持久化（Checkpoint）时用 LangGraph。简单固定流程用 LangChain LCEL 就够了。

### 6.4 向量数据库相关

**Q11：HNSW 的 M 参数有什么影响？**
> M 越大，图的连接越密，召回率越高，但内存占用越大、插入速度越慢。通常 M=16-64。

**Q12：如何选择向量维度？**
> 维度越高精度越高，但存储和检索成本也高。text-embedding-3-small 是 1536 维，中等场景够用。追求精度可用 3072 维。

**Q13：余弦相似度和欧氏距离什么时候用？**
> 文本语义相似度通常用余弦（因为 Embedding 通常做了归一化）。图像特征、推荐系统常用欧氏距离。

### 6.5 Prompt 工程相关

**Q14：Few-shot 和 Zero-shot 的区别？**
> Zero-shot 直接提问，Few-shot 在 Prompt 中给 1-3 个示例。Few-shot 通常能显著提升准确性，尤其是对输出格式有要求时。

**Q15：如何减少 LLM 的幻觉（Hallucination）？**
> 1. 在 Prompt 中强调"如果不知道就说不知道" 2. 用 RAG 提供上下文 3. 减少 temperature 4. 增大 top_p 或降低 temperature

**Q16：temperature 和 top_p 的关系？**
> 都是控制随机性，通常二选一用。temperature=0 时是确定输出。生成代码、精确问答用低 temperature（0.1-0.3），创意写作用高 temperature（0.7-0.9）。

---

## 附录：项目代码对照索引

| 知识点 | 项目文件 | 关键代码 |
|--------|----------|----------|
| LCEL 链式调用 | `app/chains/basic_chain.py` | `prompt \| self.llm._llm \| StrOutputParser()` |
| 对话历史管理 | `app/chains/basic_chain.py` | `MessagesPlaceholder(variable_name="history")` |
| RAG 检索 | `app/chains/rag_chain.py` | `retriever.get_relevant_documents(question)` |
| RAG 重排序 | `app/chains/rag_chain.py` | `AdvancedRAGChain._simple_rerank()` |
| LangGraph 状态机 | `app/graph/interview_graph.py` | `class InterviewState(TypedDict)` |
| LangGraph 条件分支 | `app/graph/interview_graph.py` | `workflow.add_conditional_edges()` |
| LangGraph 状态持久化 | `app/graph/interview_graph.py` | `MemorySaver()` |
| LLM 调用封装 | `app/core/llm.py` | `class LLMClient` |
| 多 Provider 支持 | `app/core/llm.py` | `siliconflow` / `openai` |
| Embedding 模型 | `app/retrieval/embedder.py` | `sentence-transformers` |

---

*文档版本：v1.0 | 整理时间：2026-04-24*
