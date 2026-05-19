"""LangChain 对话链 - 使用 langchain-core + langgraph"""
from typing import List, Dict, Optional, Union
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.core.llm import get_llm
from app.core.prompt import add_role_to_prompt


class BasicChatChain:
    """基础对话链 - 使用 LCEL 表达式"""

    def __init__(self, role: str = "招聘助手", provider: str = "minimax"):
        self.llm = get_llm(provider)
        self.role = role
        self.history: List[Dict[str, str]] = []  # 简单内存实现
        self.chain = self._build_chain()

    def _build_chain(self):
        """构建对话链 - 使用 LCEL"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"你是一个专业的{self.role}。请用专业、友好的态度回答问题。"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ])

        return prompt | self.llm._llm | StrOutputParser()

    def chat(self, input_text: str) -> str:
        """对话"""
        # 构建历史消息 - 使用正确的消息对象
        history_messages = []
        for msg in self.history:
            if msg["role"] == "user":
                history_messages.append(HumanMessage(content=msg["content"]))
            else:
                history_messages.append(AIMessage(content=msg["content"]))

        try:
            response = self.chain.invoke({
                "input": input_text,
                "history": history_messages,
            })
        except Exception as e:
            # 调试错误
            print(f"[DEBUG] Chain invoke error: {e}")
            raise

        # 更新历史
        self.history.append({"role": "user", "content": input_text})
        self.history.append({"role": "ai", "content": response})

        return response

    async def achat(self, input_text: str) -> str:
        """异步对话"""
        history_messages = []
        for msg in self.history:
            if msg["role"] == "user":
                history_messages.append(HumanMessage(content=msg["content"]))
            else:
                history_messages.append(AIMessage(content=msg["content"]))

        response = await self.chain.ainvoke({
            "input": input_text,
            "history": history_messages,
        })

        self.history.append({"role": "user", "content": input_text})
        self.history.append({"role": "ai", "content": response})

        return response

    def clear_history(self):
        """清空对话历史"""
        self.history = []

    def get_history(self) -> List[Dict[str, str]]:
        """获取对话历史"""
        return self.history.copy()


class ResumeAnalysisChain:
    """简历分析链"""

    def __init__(self, provider: str = "minimax"):
        self.llm = get_llm(provider)

    def analyze(self, resume_text: str, focus: Optional[str] = None) -> str:
        """
        分析简历

        Args:
            resume_text: 简历文本
            focus: 分析重点（如"技能评估"、"职业规划"）
        """
        focus_hint = f"\n\n重点分析：{focus}" if focus else ""

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的HR，擅长简历评估和职业规划建议。
请从以下角度分析简历：
1. 教育背景与工作经历匹配度
2. 技能与岗位需求匹配度
3. 职业发展连贯性
4. 潜在风险点（如频繁跳槽、技能断层）
5. 总体评价与建议

输出结构化分析报告。"""),
            ("human", f"请分析以下简历：\n{resume_text}{focus_hint}"),
        ])

        chain = prompt | self.llm._llm | StrOutputParser()
        response = chain.invoke({})
        return response


class SkillMatchChain:
    """技能匹配链 - 评估候选人与岗位的匹配度"""

    def __init__(self, provider: str = "minimax"):
        self.llm = get_llm(provider)

    def evaluate(
        self,
        resume_text: str,
        job_requirements: List[str],
    ) -> Dict[str, any]:
        """
        评估简历与岗位的匹配度

        Args:
            resume_text: 简历文本
            job_requirements: 岗位要求列表

        Returns:
            Dict: 包含匹配分数、匹配技能、不匹配技能、建议
        """
        requirements_text = "\n".join([f"{i+1}. {req}" for i, req in enumerate(job_requirements)])

        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的招聘专家。请评估候选人与岗位的匹配度。

分析要点：
1. 明确列出候选人具备的技能（匹配项）
2. 明确列出岗位要求但候选人不具备的技能（差距项）
3. 给出 0-100 的匹配分数
4. 提供提升建议

输出 JSON 格式：
{{
  "match_score": 分数,
  "matched_skills": ["技能1", "技能2"],
  "missing_skills": ["缺失技能1"],
  "suggestions": ["建议1", "建议2"]
}}"""),
            ("human", f"""岗位要求：
{requirements_text}

简历内容：
{resume_text}"""),
        ])

        from pydantic import BaseModel, Field
        from typing import List

        class MatchResult(BaseModel):
            match_score: int = Field(description="匹配分数 0-100")
            matched_skills: List[str] = Field(description="匹配的技能")
            missing_skills: List[str] = Field(description="缺失的技能")
            suggestions: List[str] = Field(description="提升建议")

        from langchain_core.output_parsers import PydanticOutputParser
        parser = PydanticOutputParser(pydantic_object=MatchResult)

        chain = prompt | self.llm._llm | parser
        result = chain.invoke({})

        return result.model_dump()


# ============== 多链组合 ==============
class InterviewPreprocessChain:
    """面试前预处理链 - 组合多个子链"""

    def __init__(self, provider: str = "minimax"):
        self.resume_chain = ResumeAnalysisChain(provider)

    def prepare(self, resume_text: str, job_description: str) -> Dict[str, str]:
        """
        预处理准备

        Args:
            resume_text: 简历文本
            job_description: 岗位描述

        Returns:
            Dict: 包含分析结果
        """
        # 1. 分析简历
        analysis = self.resume_chain.analyze(resume_text)

        return {
            "resume_analysis": analysis,
            "job_description": job_description,
        }


# 使用示例
if __name__ == "__main__":
    # 基础对话
    chat = BasicChatChain(role="招聘助手")
    print("BasicChatChain 创建成功")

    # 简历分析
    analyzer = ResumeAnalysisChain()
    print("ResumeAnalysisChain 创建成功")

    # 技能匹配
    matcher = SkillMatchChain()
    print("SkillMatchChain 创建成功")

    print("\n所有 Chain 模块创建成功！")