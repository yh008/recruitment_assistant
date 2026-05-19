"""简历解析器模块 - PyTorch + LLM 结构化输出"""
import re
from typing import Optional, TYPE_CHECKING
from app.core.llm import get_llm
from app.core.prompt import RESUME_ANALYSIS_TEMPLATE, stripped_resume_parser as resume_parser

# 检查 torch 是否可用
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False


class ResumeParser:
    """简历解析器"""

    def __init__(self, provider: str = "minimax"):
        self.llm = get_llm(provider)
        self.prompt_template = RESUME_ANALYSIS_TEMPLATE

    def parse(self, resume_text: str) -> dict:
        """
        解析简历文本，返回结构化信息

        Args:
            resume_text: 简历文本内容

        Returns:
            dict: 包含姓名、年龄、学历、技能等字段
        """
        print(f"[ResumeParser] 开始解析简历: {resume_text}")

        # 使用 LangChain + PydanticOutputParser 确保输出格式
        chain = self.prompt_template | self.llm._llm | resume_parser

        try:
            print(f"[ResumeParser] 调用 LLM...")
            result = chain.invoke({"resume_text": resume_text})
            print(f"[ResumeParser] LLM 返回成功: {result}")
            return result.model_dump()
        except Exception as e:
            print(f"[ResumeParser] LLM解析失败，回退到简单解析: {e}")
            # 如果结构化解析失败，回退到简单解析
            return self._fallback_parse(resume_text)

    async def aparse(self, resume_text: str) -> dict:
        """异步解析简历"""
        chain = self.prompt_template | self.llm._llm | resume_parser
        result = await chain.ainvoke({"resume_text": resume_text})
        return result.model_dump()

    def _fallback_parse(self, resume_text: str) -> dict:
        """简单解析（当 LLM 解析失败时）"""
        lines = resume_text.split("\n")

        result = {
            "name": "未知",
            "age": None,
            "education": "未知",
            "work_experience_years": 0,
            "skills": [],
            "current_company": None,
            "expected_position": None,
            "salary_expectation": "面议"
        }

        for line in lines:
            if "姓名" in line or "名字" in line:
                result["name"] = line.split("：")[-1].strip()
            elif "学历" in line or "教育" in line:
                result["education"] = line.split("：")[-1].strip()
            elif "公司" in line and not result["current_company"]:
                result["current_company"] = line.split("：")[-1].strip()

        return result


class InterviewFeedbackParser:
    """面试反馈解析器"""

    def __init__(self, provider: str = "minimax"):
        self.llm = get_llm(provider)

    def parse(self, question: str, answer: str) -> dict:
        """解析面试回答，给出反馈"""
        from app.core.prompt import INTERVIEW_EVAL_TEMPLATE, interview_feedback_parser

        chain = INTERVIEW_EVAL_TEMPLATE | self.llm._llm | interview_feedback_parser

        try:
            result = chain.invoke({"question": question, "answer": answer})
            return result.model_dump()
        except Exception:
            return self._simple_feedback(answer)

    def _simple_feedback(self, answer: str) -> dict:
        """简单反馈（备用）"""
        words = len(answer.split())
        return {
            "score": min(10, max(1, words // 20)),
            "strengths": ["回答较为详细" if words > 50 else "回答简洁"],
            "weaknesses": ["可以展开更多" if words < 50 else "注意控制长度"],
            "suggestion": "建议多结合实际项目经验",
            "next_topics": ["项目经验", "技术选型"]
        }


# ============== PyTorch 模型（可选，需要安装 torch）==============
if TORCH_AVAILABLE:
    class ResumeClassifier(nn.Module):
        """
        基于 PyTorch 的简历分类模型
        用于将简历分类为不同岗位方向
        """

        def __init__(self, vocab_size: int = 10000, embed_dim: int = 128, num_classes: int = 5):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim)
            self.lstm = nn.LSTM(embed_dim, 128, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(256, num_classes)
            self.softmax = nn.Softmax(dim=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            embedded = self.embedding(x)
            lstm_out, _ = self.lstm(embedded)
            last_hidden = lstm_out[:, -1, :]
            logits = self.fc(last_hidden)
            return self.softmax(logits)

        @classmethod
        def from_pretrained(cls, model_path: str) -> "ResumeClassifier":
            model = cls()
            state_dict = torch.load(model_path, map_location="cpu")
            model.load_state_dict(state_dict)
            model.eval()
            return model

    def classify_resume(text: str, model: ResumeClassifier) -> dict:
        categories = ["后端开发", "前端开发", "全栈开发", "AI/ML", "运维/DevOps"]
        tokens = text.split()[:100]
        token_ids = [hash(t) % 10000 for t in tokens]
        token_tensor = torch.tensor([token_ids], dtype=torch.long)

        with torch.no_grad():
            probs = model(token_tensor)

        predicted_class = categories[torch.argmax(probs, dim=1).item()]
        confidence = probs[0][torch.argmax(probs, dim=1)].item()

        return {
            "category": predicted_class,
            "confidence": f"{confidence:.2%}",
            "all_probabilities": {c: f"{p:.2%}" for c, p in zip(categories, probs[0].tolist())}
        }
else:
    # torch 不可用时的替代
    class ResumeClassifier:
        """PyTorch 不可用时的替代类"""
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch not available. Install with: pip install torch")
        def __new__(cls, *args, **kwargs):
            raise RuntimeError("PyTorch not available")

    def classify_resume(text: str, model) -> dict:
        raise RuntimeError("PyTorch not available")


# ============== 简历相似度计算 ==============
def calculate_resume_similarity(resume1: str, resume2: str, embedder) -> float:
    """
    计算两份简历的相似度
    """
    embedding1 = embedder.embed_text(resume1)
    embedding2 = embedder.embed_text(resume2)

    dot_product = sum(a * b for a, b in zip(embedding1, embedding2))
    norm1 = sum(a * a for a in embedding1) ** 0.5
    norm2 = sum(b * b for b in embedding2) ** 0.5

    similarity = dot_product / (norm1 * norm2) if (norm1 * norm2) > 0 else 0
    return similarity