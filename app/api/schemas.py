"""API 数据模型"""
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    message: str
    version: Optional[str] = None
    gpu_available: Optional[bool] = None


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    use_memory: bool = True


class ChatResponse(BaseModel):
    response: str
    session_id: str
    sources: Optional[List[Dict[str, Any]]] = None


class ResumeUploadRequest(BaseModel):
    """简历上传请求（实际使用 Form）"""
    pass


class ResumeParseRequest(BaseModel):
    """简历解析请求"""
    resume_text: str = Field(..., description="简历文本内容")


class ResumeParseResponse(BaseModel):
    """简历解析响应"""
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class SkillMatchRequest(BaseModel):
    """技能匹配请求"""
    resume_text: str = Field(..., description="简历文本")
    job_requirements: List[str] = Field(..., description="岗位要求列表")


class SkillMatchResponse(BaseModel):
    """技能匹配响应"""
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class RAGQueryRequest(BaseModel):
    """RAG 查询请求"""
    question: str = Field(..., description="查询问题")
    top_k: Optional[int] = Field(default=5, description="返回数量")


class RAGQueryResponse(BaseModel):
    """RAG 查询响应"""
    success: bool
    answer: Optional[str] = None
    sources: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None


class InterviewStartRequest(BaseModel):
    """开始面试请求"""
    candidate_name: str = Field(..., description="候选人姓名")
    candidate_info: Optional[Dict[str, Any]] = Field(default={}, description="候选人信息")


class InterviewStartResponse(BaseModel):
    """开始面试响应"""
    session_id: str
    initial_message: str


class InterviewRespondRequest(BaseModel):
    """面试对话请求"""
    session_id: str = Field(..., description="会话 ID")
    user_input: str = Field(..., description="用户输入")


class InterviewRespondResponse(BaseModel):
    """面试对话响应"""
    ai_message: str
    is_complete: bool
    evaluation: Optional[Dict[str, Any]] = None


class DocumentIndexRequest(BaseModel):
    """文档索引请求"""
    folder_path: Optional[str] = Field(default=None, description="PDF 文件夹路径")


class DocumentIndexResponse(BaseModel):
    """文档索引响应"""
    success: bool
    indexed_count: int = 0
    error: Optional[str] = None