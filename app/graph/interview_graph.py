"""LangGraph 面试流程图 - 复杂的多步骤 AI Agent"""
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import operator

from app.core.llm import get_llm
from app.core.prompt import REACT_TEMPLATE


# ============== 定义 Agent 状态 ==============
class InterviewState(TypedDict):
    """面试流程状态"""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    current_step: str
    candidate_info: dict
    evaluation: dict
    is_complete: bool


# ============== 定义节点函数 ==============
def start_interview(state: InterviewState) -> InterviewState:
    """开始面试"""
    candidate = state["candidate_info"]
    greeting = f"""你好 {candidate.get('name', '候选人')}！

我是AI面试助手，今天我们会进行一个结构化的技术面试。

面试流程：
1. 自我介绍
2. 技术能力评估
3. 项目经验探讨
4. 行为面试问题
5. 反向提问

准备好了吗？让我们从自我介绍开始吧。请介绍一下你的工作经历和核心技术能力。"""

    return {
        **state,
        "messages": [AIMessage(content=greeting)],
        "current_step": "self_intro",
    }


def handle_self_intro(state: InterviewState) -> InterviewState:
    """处理自我介绍"""
    # 获取用户最新消息（已在 messages 中）
    messages = state["messages"]
    last_message = messages[-1] if messages else ""

    # 更新候选人信息
    candidate_info = state["candidate_info"].copy()
    candidate_info["self_intro"] = str(last_message)

    return {
        **state,
        "candidate_info": candidate_info,
        "current_step": "tech_eval",
        "messages": state["messages"] + [
            AIMessage(content="谢谢你的介绍！接下来我想了解一下你的技术能力。\n\n请描述你最擅长的3个技术点，以及你在实际项目中如何应用它们？")
        ],
    }


def handle_tech_eval(state: InterviewState) -> InterviewState:
    """处理技术评估"""
    messages = state["messages"]
    candidate_info = state["candidate_info"].copy()
    evaluation = state.get("evaluation", {}).copy()

    # 简单评估回答质量（实际项目中用更复杂的分析）
    last_response = str(messages[-1]) if len(messages) > 1 else ""

    # 更新评估
    tech_score = min(10, len(last_response) // 50)  # 简单估算
    evaluation["tech_score"] = tech_score
    evaluation["tech_response"] = last_response[:200]

    return {
        **state,
        "candidate_info": candidate_info,
        "evaluation": evaluation,
        "current_step": "project_discuss",
        "messages": state["messages"] + [
            AIMessage(content="很好！接下来让我们聊聊你的项目经验。\n\n请介绍一个你主导过的项目，包括：项目背景、你的角色、遇到的挑战以及如何解决的？")
        ],
    }


def handle_project_discuss(state: InterviewState) -> InterviewState:
    """处理项目经验讨论"""
    messages = state["messages"]
    evaluation = state.get("evaluation", {}).copy()

    last_response = str(messages[-1]) if len(messages) > 1 else ""

    # 项目经验评分
    project_score = min(10, len(last_response) // 60)
    evaluation["project_score"] = project_score
    evaluation["project_response"] = last_response[:200]

    return {
        **state,
        "evaluation": evaluation,
        "current_step": "behavioral",
        "messages": state["messages"] + [
            AIMessage(content="了解了！现在是行为面试环节。\n\n请描述一次你在团队中解决冲突的经历，以及你是如何处理的？")
        ],
    }


def handle_behavioral(state: InterviewState) -> InterviewState:
    """处理行为面试"""
    messages = state["messages"]
    evaluation = state.get("evaluation", {}).copy()

    last_response = str(messages[-1]) if len(messages) > 1 else ""

    # 沟通能力评分
    behavioral_score = min(10, len(last_response) // 40)
    evaluation["behavioral_score"] = behavioral_score
    evaluation["behavioral_response"] = last_response[:200]

    # 计算综合评分
    total_score = (
        evaluation.get("tech_score", 5) * 0.4 +
        evaluation.get("project_score", 5) * 0.3 +
        evaluation.get("behavioral_score", 5) * 0.3
    )
    evaluation["overall_score"] = round(total_score, 1)

    return {
        **state,
        "evaluation": evaluation,
        "current_step": "final",
        "messages": state["messages"] + [
            AIMessage(content="很好！最后一个环节，你有什么问题想问我吗？关于团队、技术、或者工作内容都可以。")
        ],
    }


def handle_final(state: InterviewState) -> InterviewState:
    """结束面试"""
    evaluation = state.get("evaluation", {})
    score = evaluation.get("overall_score", 0)

    feedback = f"""面试结束！谢谢你的时间。

综合评估：
- 技术能力：{evaluation.get('tech_score', 0)}/10
- 项目经验：{evaluation.get('project_score', 0)}/10
- 沟通表达：{evaluation.get('behavioral_score', 0)}/10
- 综合评分：{score}/10

再见，祝你求职顺利！"""

    return {
        **state,
        "is_complete": True,
        "current_step": "completed",
        "messages": state["messages"] + [AIMessage(content=feedback)],
    }


# ============== 构建 LangGraph ==============
def create_interview_graph():
    """创建面试流程图"""

    # 创建状态图
    workflow = StateGraph(InterviewState)

    # 添加节点
    workflow.add_node("start", start_interview)
    workflow.add_node("self_intro", handle_self_intro)
    workflow.add_node("tech_eval", handle_tech_eval)
    workflow.add_node("project_discuss", handle_project_discuss)
    workflow.add_node("behavioral", handle_behavioral)
    workflow.add_node("final", handle_final)

    # 设置边
    workflow.add_edge("start", "self_intro")
    workflow.add_edge("self_intro", "tech_eval")
    workflow.add_edge("tech_eval", "project_discuss")
    workflow.add_edge("project_discuss", "behavioral")
    workflow.add_edge("behavioral", "final")
    workflow.add_edge("final", END)

    # 设置入口
    workflow.set_entry_point("start")

    return workflow.compile()


# ============== 带条件分支的面试图 ==============
def create_conditional_interview_graph():
    """创建带条件判断的面试图"""

    workflow = StateGraph(InterviewState)

    # 添加节点
    workflow.add_node("start", start_interview)
    workflow.add_node("self_intro", handle_self_intro)
    workflow.add_node("tech_eval", handle_tech_eval)
    workflow.add_node("project_discuss", handle_project_discuss)
    workflow.add_node("behavioral", handle_behavioral)
    workflow.add_node("final", handle_final)
    workflow.add_node("quick_review", lambda s: {**s, "messages": s["messages"] + [AIMessage(content="时间关系，我们快速过一下项目经验")]})
    workflow.add_node("full_review", lambda s: {**s, "messages": s["messages"] + [AIMessage(content="详细聊聊你的项目经验")]})

    # 边
    workflow.add_edge("start", "self_intro")
    workflow.add_edge("self_intro", "tech_eval")
    workflow.add_edge("tech_eval", "project_discuss")
    workflow.add_edge("project_discuss", "behavioral")

    # 条件边：根据评分决定是否详细问
    def should_expand(state: InterviewState) -> str:
        score = state.get("evaluation", {}).get("tech_score", 0)
        if score >= 8:
            return "full_review"
        return "quick_review"

    workflow.add_conditional_edges(
        "tech_eval",
        should_expand,
        {
            "full_review": "project_discuss",
            "quick_review": "behavioral",
        }
    )

    workflow.add_edge("behavioral", "final")
    workflow.add_edge("final", END)

    workflow.set_entry_point("start")

    return workflow.compile()


# ============== 带内存持久化的面试图 ==============
from langgraph.checkpoint.memory import MemorySaver

def create_persistent_interview_graph():
    """创建带内存持久化的面试图（可恢复）"""

    workflow = StateGraph(InterviewState)

    # 添加节点
    workflow.add_node("start", start_interview)
    workflow.add_node("self_intro", handle_self_intro)
    workflow.add_node("tech_eval", handle_tech_eval)
    workflow.add_node("project_discuss", handle_project_discuss)
    workflow.add_node("behavioral", handle_behavioral)
    workflow.add_node("final", handle_final)

    # 边
    workflow.add_edge("start", "self_intro")
    workflow.add_edge("self_intro", "tech_eval")
    workflow.add_edge("tech_eval", "project_discuss")
    workflow.add_edge("project_discuss", "behavioral")
    workflow.add_edge("behavioral", "final")
    workflow.add_edge("final", END)

    workflow.set_entry_point("start")

    # 使用 MemorySaver 进行状态持久化
    checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)


# ============== Agent 入口类 ==============
class InterviewAgent:
    """面试 Agent"""

    def __init__(self, use_persistence: bool = False, use_conditional: bool = False):
        if use_conditional:
            self.graph = create_conditional_interview_graph()
        elif use_persistence:
            self.graph = create_persistent_interview_graph()
        else:
            self.graph = create_interview_graph()

    def start(self, candidate_name: str = "候选人") -> str:
        """开始面试，返回初始消息"""
        initial_state = {
            "messages": [],
            "current_step": "init",
            "candidate_info": {"name": candidate_name},
            "evaluation": {},
            "is_complete": False,
        }

        result = self.graph.invoke(initial_state)
        return result["messages"][0].content

    def respond(self, state: dict, user_input: str) -> dict:
        """处理用户输入，返回更新后的状态"""
        # 添加用户消息
        state["messages"] = state["messages"] + [HumanMessage(content=user_input)]

        # 执行图
        result = self.graph.invoke(state)

        return result

    def get_messages(self, state: dict) -> list:
        """获取对话消息"""
        return [
            {"role": "human" if isinstance(m, HumanMessage) else "ai", "content": m.content}
            for m in state.get("messages", [])
        ]


# ============== 使用示例 ==============
if __name__ == "__main__":
    # 简单面试
    agent = InterviewAgent()

    print("=== 简单面试流程 ===")
    initial_msg = agent.start("张三")
    print(f"AI: {initial_msg}")

    # 模拟对话
    state = {
        "messages": [AIMessage(content=initial_msg)],
        "current_step": "self_intro",
        "candidate_info": {"name": "张三"},
        "evaluation": {},
        "is_complete": False,
    }

    # 第一轮回复
    state = agent.respond(state, "我叫张三，5年Python开发经验...")
    print(f"AI: {state['messages'][-1].content}")

    # 继续...
    print(f"\n当前状态：step={state['current_step']}, evaluation={state['evaluation']}")

    # 带持久化的面试
    print("\n=== 带持久化的面试 ===")
    persistent_agent = InterviewAgent(use_persistence=True)
    print(persistent_agent.start("李四"))