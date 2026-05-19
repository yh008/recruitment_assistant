"""Prompt 工程模块 - 包含各类提示词模板"""
from typing import Optional
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


# ============== 基础 Prompt 模板 ==============

# 简单问答模板
SIMPLE_QA_TEMPLATE = """你是招聘助手，请回答用户的问题。

问题：{question}

回答："""

# 带上下文的问答模板（few-shot 示例）
CONTEXT_QA_TEMPLATE = """你是招聘助手，根据提供的内容回答问题。

内容：
{context}

问题：{question}

请根据内容准确回答，不要编造信息。"""


# ============== 高级 Prompt：CoT (Chain of Thought) ==============
COT_TEMPLATE = """你是一个专业的技术面试官。请仔细思考后回答问题。

问题：{question}

请按以下步骤思考：
1. 分析问题要求
2. 列出关键知识点
3. 给出具体回答

思考过程：
"""


# ============== 高级 Prompt：ReAct (Reasoning + Acting) ==============
REACT_TEMPLATE = """你是一个智能招聘助手，可以搜索和分析候选人信息。

目标：{task}

请按以下格式思考：

思考：你需要做什么？
行动：搜索 [关键词]
观察：从搜索结果中得到的信息
...（可多步）
最终答案：...
"""

# 带选择的 ReAct
REACT_WITH_OPTIONS_TEMPLATE = """你是一个专业的HR。

候选人信息：
{context}

问题：{question}

选项：
A. 适合 [理由]
B. 不太适合 [理由]
C. 需要更多信息

请先分析，然后给出建议。"""


# ============== 结构化输出 Parser ==============
class ResumeInfo(BaseModel):
    """简历解析输出模型"""
    model_config = {"extra": "allow"}  # 允许额外字段

    name: Optional[str] = Field(default="未知", description="候选人姓名")
    age: Optional[int] = Field(default=None, description="年龄")
    education: Optional[str] = Field(default="未知", description="学历")
    work_experience_years: Optional[int] = Field(default=0, description="工作年限")
    skills: Optional[list] = Field(default_factory=list, description="技能列表")
    current_company: Optional[str] = Field(default=None, description="当前公司")
    expected_position: Optional[str] = Field(default=None, description="期望职位")
    salary_expectation: Optional[str] = Field(default="面议", description="薪资期望")


class InterviewFeedback(BaseModel):
    """面试反馈模型"""
    score: int = Field(description="评分 1-10", ge=1, le=10)
    strengths: list[str] = Field(description="优点")
    weaknesses: list[str] = Field(description="不足")
    suggestion: str = Field(description="建议")
    next_topics: list[str] = Field(description="下一轮面试话题")


# 输出解析器
resume_parser = PydanticOutputParser(pydantic_object=ResumeInfo)
interview_feedback_parser = PydanticOutputParser(pydantic_object=InterviewFeedback)


from langchain_core.runnables import RunnableLambda


class MarkdownStripper(RunnableLambda):
    """去除 markdown 代码块包装的输出解析器"""

    def __init__(self, parser):
        super().__init__(self._parse)
        self.parser = parser

    def _parse(self, text: str):
        """去除 markdown 包装后再解析"""
        import re
        if hasattr(text, 'content'):
            text = text.content
        text = str(text)

        # 去除 thinking 标签及其内容
        text = re.sub(r'<think>.*?', '', text, flags=re.DOTALL)

        # 去除 ```json ... ``` 或 ``` ... ``` 包装
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        text = re.sub(r'\s*```', '', text)
        text = text.strip()

        # 提取 JSON 对象（处理可能出现在 JSON 后的其他内容）
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            text = json_match.group(0)

        return self.parser.parse(text)


# 包装后的解析器
stripped_resume_parser = MarkdownStripper(resume_parser)


# ============== LangChain Prompt Templates ==============

# 简历分析模板
RESUME_ANALYSIS_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的HR，擅长分析简历。请从简历中提取结构化信息。

【关键要求】
- 只输出纯JSON格式，不要包含任何内容
- 不要输出思考过程、解释或注释
- 不要使用markdown代码块包裹
- 直接输出JSON字符串

输出格式：
{{"name":"姓名","age":null,"education":"学历","work_experience_years":工作年限,"skills":["技能1"],"current_company":null,"expected_position":null,"salary_expectation":null}}"""),
    ("human", "请分析以下简历：\n{resume_text}")
])

# RAG 检索模板
RAG_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """你是一个技术面试助手。根据以下上下文回答问题。

如果上下文不足以回答，请明确说明，不要编造。
回答要专业、准确。"""),
    ("human", "上下文：\n{context}\n\n问题：{question}")
])

# 面试评估模板
INTERVIEW_EVAL_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """你是一个资深技术面试官。根据候选人的回答给出评估。

评分标准：
- 技术深度 (1-10)
- 沟通能力 (1-10)
- 问题解决能力 (1-10)

输出JSON格式，包含score(综合评分)、strengths(优点)、weaknesses(不足)、suggestion(建议)、next_topics(下一轮话题)。"""),
    ("human", "候选人回答：{answer}\n\n问题：{question}")
])


# ============== Prompt 优化函数 ==============

def optimize_prompt_for_length(prompt: str, max_tokens: int = 2000) -> str:
    """限制 Prompt 长度"""
    # 简单截断，实际项目中可以用更智能的方法
    if len(prompt) > max_tokens * 4:  # 约等于 token 数
        return prompt[:max_tokens * 4] + "\n...[内容已截断]"
    return prompt


def add_role_to_prompt(prompt: str, role: str) -> str:
    """给 Prompt 添加角色设定"""
    return f"你是一个{role}。\n\n{prompt}"


def add_constraint_to_prompt(prompt: str, constraint: str) -> str:
    """给 Prompt 添加约束条件"""
    return f"{prompt}\n\n约束条件：{constraint}"


# ============== 少样本示例 (Few-shot) ==============

FEWSHOT_EXAMPLES = [
    {"input": "5年经验Python工程师", "output": "技术能力强"},
    {"input": "3年经验，产品经理转开发", "output": "有产品思维，适合创新项目"},
]


def build_fewshot_prompt(question: str, examples: list[dict] = FEWSHOT_EXAMPLES) -> str:
    """构建 Few-shot Prompt"""
    example_text = "\n".join([f"输入：{e['input']}\n输出：{e['output']}" for e in examples])
    return f"""请根据以下示例判断候选人类型：

{example_text}

新输入：{question}

输出："""


# ============== 思维骨架 (Skeleton of Thought) ==============
SKELETON_TEMPLATE = """请按以下骨架回答问题：{question}

回答骨架：
1. 直接给出答案（1句话）
2. 解释原因（3-5句话）
3. 举例说明（1-2个例子）
4. 总结（1句话）

请严格按照这个格式回答。"""


def get_prompt_template(template_name: str) -> PromptTemplate:
    """根据名称获取 Prompt 模板"""
    templates = {
        "simple_qa": SIMPLE_QA_TEMPLATE,
        "context_qa": CONTEXT_QA_TEMPLATE,
        "cot": COT_TEMPLATE,
        "react": REACT_TEMPLATE,
        "skeleton": SKELETON_TEMPLATE,
    }
    return PromptTemplate.from_template(templates.get(template_name, SIMPLE_QA_TEMPLATE))