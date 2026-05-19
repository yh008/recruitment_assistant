# AI 应用开发刷题练习

> 每道题后附有参考答案，用于自我检验。

---

## 第一部分：选择题（单选/多选）

### RAG 基础

**Q1. RAG 的核心目的是什么？**
```
A. 让 LLM 生成更快
B. 减少 LLM 的幻觉，提供真实知识库中的信息
C. 降低 API 调用成本
D. 实现多轮对话
```
<details>
<summary>答案</summary> B。RAG（Retrieval Augmented Generation）通过检索真实文档给 LLM 提供上下文，减少幻觉。</details>

---

**Q2. RAG 离线阶段（索引）的正确流程是？**
```
A. 文档 → 分块 → LLM → 向量数据库
B. 文档 → 分块 → Embedding → 向量数据库
C. 文档 → LLM → 分块 → 向量数据库
D. 文档 → Embedding → 分块 → 向量数据库
```
<details>
<summary>答案</summary> B。正确流程是：文档→分块→Embedding模型→向量数据库。</details>

---

**Q3. 关于分块策略（Chunking），说法正确的是？**
```
A. chunk_size 越大越好，能保留更多上下文
B. chunk_size 越小越好，精度更高
C. overlap 通常设置为 chunk_size 的 10%-20%
D. 中文和英文应该用同样的分块策略
```
<details>
<summary>答案</summary> C。Overlap 太小丢失跨块上下文，太大则重复计算。中文建议按语义分段而非固定字符数。</details>

---

**Q4. 召回率低时，正确的排查顺序是？**
```
① 调整检索参数（nprobe、top_k）
② 换更好的 Embedding 模型
③ 检查分块策略是否合理
④ 增加重排序层

A. ①②③④
B. ③②①④
C. ②①③④
D. ③①②④
```
<details>
<summary>答案</summary> B。先检查数据层的分块是否合理（根本原因），再换模型，再调参，最后加重排序。</details>

---

### Agent

**Q5. Agent 和简单 Chain 的核心区别是？**
```
A. Agent 使用更大的模型
B. Agent 可以动态决定下一步操作
C. Agent 支持多轮对话
D. Agent 成本更低
```
<details>
<summary>答案</summary> B。Chain 是固定流程，Agent 能根据中间结果动态决定下一步（ReAct 循环）。</details>

---

**Q6. ReAct 范式的循环步骤是？**
```
A. Action → Thought → Observation
B. Thought → Action → Observation → Thought（循环）
C. Observation → Thought → Action
D. Thought → Observation → Action
```
<details>
<summary>答案</summary> B。ReAct = Reason + Act，循环：Thought（思考）→ Action（行动）→ Observation（观察）→ 重复直到完成。</details>

---

**Q7. LangGraph 中，节点返回状态时的正确写法是？**
```python
# 假设 state 是当前状态，new_msg 是新消息
def node(state):
    # A. 全量覆盖
    return {"messages": [new_msg]}

    # B. 增量更新（保留旧状态）
    return {"messages": state["messages"] + [new_msg]}

    # C. 替换整个 state
    return state

    # D. 只更新非 messages 字段
    return {"current_step": "next"}
```
<details>
<summary>答案</summary> B。必须增量更新消息（除非确实要清空）。A 会丢失历史，C 和 D 语义不对。</details>

---

**Q8. LangGraph 中 `operator.add` 的作用是？**
```python
messages: Annotated[Sequence[BaseMessage], operator.add]
```
```
A. 状态字段求和
B. 新节点返回的消息追加到历史，而不是覆盖
C. 两个状态合并
D. 条件判断
```
<details>
<summary>答案</summary> B。`operator.add` 告诉 LangGraph：新消息应该追加到现有消息列表，而不是替换。</details>

---

### LangChain / LCEL

**Q9. LCEL 表达式 `prompt | llm | output_parser` 的含义是？**
```
A. 并行执行三个组件
B. 将前一个组件的输出作为下一个组件的输入，形成管道
C. 先执行 llm，再执行 prompt，最后执行 output_parser
D. 三者同时作为 llm 的输入
```
<details>
<summary>答案</summary> B。`|` 是管道操作符，前者输出作为后者输入，类似 Unix 管道。</details>

---

**Q10. LangChain 中 `MessagesPlaceholder` 的作用是？**
```
A. 预留消息位置，运行时动态注入对话历史
B. 占位符，用于提示模型
C. 注释，不参与实际执行
D. 用于接收用户输入
```
<details>
<summary>答案</summary> A。用于在 Prompt 模板中动态注入历史消息列表，实现多轮对话。</details>

---

### 向量数据库

**Q11. HNSW 和 IVF_FLAT 的核心区别是？**
```
A. HNSW 是精确搜索，IVF_FLAT 是近似搜索
B. HNSW 是图索引，IVF_FLAT 是倒排索引
C. HNSW 适合小数据，IVF_FLAT 适合大数据
D. 两者没有本质区别
```
<details>
<summary>答案</summary> B。HNSW（分层可导航小世界图）和 IVF（倒排文件）是两种不同的 ANN 索引算法。</details>

---

**Q12. Milvus 中 `nprobe` 参数的作用是？**
```
A. 指定返回多少条结果
B. 搜索时检查多少个聚类中心
C. 索引构建时的聚类数量
D. 向量维度
```
<details>
<summary>答案</summary> B。`nprobe` 是 IVF 索引的搜索参数，表示搜索多少个最近的聚类。越大召回越高越慢。</details>

---

**Q13. 向量归一化后，L2 距离和 Cosine 相似度的关系是？**
```
A. L2 越小，Cosine 越大（单调递减）
B. L2 越大，Cosine 也越大
C. 两者没有关系
D. 归一化后 L2 等于 Cosine
```
<details>
<summary>答案</summary> A。归一化向量，L2 距离和 Cosine 相似度是单调递减关系。所以归一化后用 L2 计算更快。</details>

---

### Prompt 工程

**Q14. Few-shot 和 Zero-shot 的区别是？**
```
A. Few-shot 用更大的模型
B. Few-shot 在 Prompt 中提供示例
C. Few-shot 成本更低
D. Few-shot 不需要 LLM
```
<details>
<summary>答案</summary> B。Few-shot 提供 1-3 个输入-输出示例，帮助模型理解任务和格式。</details>

---

**Q15. temperature=0 时，LLM 的输出特点是？**
```
A. 完全随机
B. 确定性输出，相同输入必产生相同输出
C. 温度参数对输出没有影响
D. 输出长度最短
```
<details>
<summary>答案</summary> B。temperature=0 是贪婪解码，完全确定性。temperature 越高随机性越大。</details>

---

**Q16. 减少 LLM 幻觉（Hallucination）的方法，错误的是？**
```
A. 在 Prompt 中强调"不知道就说不知道"
B. 提高 temperature（如 0.9）
C. 使用 RAG 提供上下文
D. 降低 temperature（如 0.1）
```
<details>
<summary>答案</summary> B。高 temperature 会增加随机性和幻觉，应该用低 temperature。</details>

---

## 第二部分：问答题

### Q1. 画出 RAG 的完整流程图，并说明离线索引和在线检索的步骤。

<details>
<summary>参考答案</summary>

```
离线索引：
文档 → PDF/TXT → 分块（Chunking）→ Embedding模型 → 向量数据库

在线检索：
用户问题 → Embedding模型 → 向量检索（Top-K）→ 拼接上下文 → LLM生成 → 最终回答
```

</details>

---

### Q2. 什么场景用 LangChain LCEL，什么场景用 LangGraph？

<details>
<summary>参考答案</summary>

| 场景 | 推荐 |
|------|------|
| 简单固定流程（如 RAG 问答） | LCEL Chain |
| 多步骤、有分支、有循环 | LangGraph |
| 需要状态持久化（会话恢复） | LangGraph + Checkpoint |
| 需要动态决定下一步 | LangGraph（条件边） |
| 并行处理多个任务 | LangGraph + Send |

</details>

---

### Q3. LangGraph 的 Checkpoint 机制是什么？它解决了什么问题？

<details>
<summary>参考答案</summary>

Checkpoint 是 LangGraph 的状态持久化机制：
- 保存：当前状态快照 + 图执行位置
- 解决：对话中断恢复、多轮对话状态保持、并发会话隔离
- 实现：MemorySaver（内存）、SqliteSaver（单机）、PostgresSaver（生产）

</details>

---

### Q4. 如何排查 RAG 召回率低的问题？请列出排查步骤。

<details>
<summary>参考答案</summary>

排查路径（从数据层到算法层）：

1. **数据层**：检查分块策略
   - chunk_size 是否合适（太大丢失精度？太小丢失上下文？）
   - overlap 是否足够
   - 是否按语义分块（段落/标题）

2. **模型层**：检查 Embedding 模型
   - 是否匹配语言（中文场景用英文模型效果差）
   - 模型是否足够新/大

3. **检索层**：调整检索参数
   - top_k 是否太小（可以先多召回再重排）
   - IVF 的 nprobe 是否太小
   - 考虑换 HNSW 索引

4. **后处理**：加重排序
   - 用交叉编码器（如 bge-reranker）做精确排序
   - 向量检索 + BM25 混合检索

</details>

---

### Q5. 你在项目中遇到的最大技术挑战是什么？怎么解决的？

<details>
<summary>提示</summary>

可以从以下任一角度回答：

1. **LangGraph 状态机设计**：面试流程的步骤流转不是线性的，需要根据评分决定下一步
2. **简历分块策略**：固定大小分块会切断语义联系，按段落分块+重叠解决
3. **多 Provider 抽象**：国内模型和 OpenAI 接口不兼容，需要统一抽象层
4. **异步与同步混用**：LangChain 异步接口和 pymilvus 同步接口的适配

</details>

---

### Q6. 如果让你优化这个项目，你会怎么做？请按优先级排序。

<details>
<summary>参考答案（按优先级）</summary>

1. **Embedding 模型换成中文**：BAAI/bge-large-zh-v1.5 或 moka-ai/m3e-base
2. **实现真正的混合检索**：向量检索 + BM25 加权融合
3. **加重排序层**：BAAI/bge-reranker-base
4. **会话历史持久化**：从内存 dict 换成 Redis + TTL
5. **生产级部署**：Docker、Nginx、Prometheus 监控

</details>

---

### Q7. 向量数据库和传统关系型数据库的本质区别是什么？

<details>
<summary>参考答案</summary>

| 维度 | 传统数据库 | 向量数据库 |
|------|-----------|-----------|
| 存储内容 | 结构化数据（行、列） | 高维向量 |
| 搜索方式 | 精确匹配、B-tree 索引 | 近似最近邻（ANN） |
| 距离度量 | =、>、< | 余弦、欧氏距离、内积 |
| 典型场景 | CRUD、报表、事务 | 语义搜索、推荐、相似度匹配 |
| 数据规模 | 亿级行仍快 | 向量维度才是瓶颈 |

</details>

---

### Q8. 为什么向量搜索用近似（ANN）而不用精确搜索（KNN）？

<details>
<summary>参考答案</summary>

KNN 复杂度 O(N)，每条查询要和所有向量计算距离。

举例：
- 100 万向量，KNN 需要 100 万次距离计算
- HNSW（ef=50）只需要约 50-100 次距离计算

代价：ANN 是近似搜索，可能漏掉真正的最近点。但实际召回率可达 95-99%，对大多数场景足够。

</details>

---

### Q9. `normalize_embeddings=True` 是什么意思？为什么这样做？

<details>
<summary>参考答案</summary>

归一化：将向量除以它的 L2 范数，使向量长度为 1。

作用：
- 归一化后，L2 距离和 Cosine 相似度是单调递减关系
- L2 计算比 Cosine 更快
- 有些模型（如 text-embedding-3）输出向量本身已归一化

</details>

---

### Q10. LangChain 的 `RunnableWithMessageHistory` 和你自己实现的 `history` 列表有什么区别？

<details>
<summary>参考答案</summary>

自己实现的 `history` 列表：
- 简单直接，存在内存 dict 中
- 服务重启历史丢失
- 无法跨进程共享

`RunnableWithMessageHistory`（更优方案）：
- 抽象了会话存储（可以是 Redis、数据库、文件）
- 自动管理历史（读取、写入、裁剪）
- 支持多会话并发
- 可以设置历史长度限制（避免上下文膨胀）

</details>

---

## 第三部分：代码理解题

### 代码1：这段代码有什么问题？

```python
class InterviewAgent:
    def __init__(self):
        self.graph = create_interview_graph()

    def chat(self, user_input: str, history: list):
        history.append(HumanMessage(content=user_input))
        result = self.graph.invoke({"messages": history})
        return result["messages"]
```

<details>
<summary>提示</summary>

问题：
1. history 是外部传入的 list，直接修改它会导致副作用
2. 没有更新状态，LLM 看不到历史
3. 对话中断后无法恢复

</details>

---

### 代码2：为什么这里用 `operator.add`？

```python
class InterviewState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
```

<details>
<summary>提示</summary>

LangGraph 会浅合并节点返回值。如果不加 `operator.add`，新节点返回的消息会**覆盖**历史消息。加上后，新消息会**追加**到历史列表。</details>

---

### 代码3：这段 RAG 代码有什么可以优化的地方？

```python
def query(self, question: str):
    # 检索
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    docs = retriever.get_relevant_documents(question)

    # 直接拼接所有文档
    context = "\n\n".join([doc.page_content for doc in docs])

    # 生成
    prompt = ChatPromptTemplate.from_messages([
        ("system", "根据上下文回答"),
        ("human", f"上下文：\n{context}\n\n问题：{question}")
    ])
    return (prompt | self.llm._llm | StrOutputParser()).invoke({})
```

<details>
<summary>提示</summary>

可优化点：
1. top_k=5 可能太多/太少，可以先多召回再重排
2. 直接拼接所有文档，上下文可能超出 LLM 限制
3. 没有对检索结果做质量过滤
4. 没有处理文档间的冗余信息

</details>

---

*刷题完成！建议：先独立作答，再查看答案，不确定的可以回翻 AI_KNOWLEDGE_SYSTEM.md 和 INTERVIEW_DEEP_DIVE.md*
