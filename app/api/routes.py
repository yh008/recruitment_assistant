"""API 路由"""
from typing import Dict
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
import uuid

from app.api.schemas import (
    ChatRequest, ChatResponse,
    ResumeParseRequest, ResumeParseResponse,
    SkillMatchRequest, SkillMatchResponse,
    RAGQueryRequest, RAGQueryResponse,
    InterviewStartRequest, InterviewStartResponse,
    InterviewRespondRequest, InterviewRespondResponse,
    DocumentIndexRequest, DocumentIndexResponse,
)
from app.chains.basic_chain import BasicChatChain, ResumeAnalysisChain, SkillMatchChain
from app.chains.rag_chain import RAGChain, ResumeQARetrievalChain
from app.graph.interview_graph import InterviewAgent
from app.retrieval.pdf_processor import ResumePipeline
from app.core.parser import ResumeParser
from app.config import config


router = APIRouter()

# 全局实例管理
chat_chains: Dict[str, BasicChatChain] = {}
interview_agents: Dict[str, InterviewAgent] = {}


# ============== 对话接口 ==============

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """通用对话接口"""
    session_id = request.session_id or str(uuid.uuid4())

    # 获取或创建 chain
    if session_id not in chat_chains:
        chat_chains[session_id] = BasicChatChain(role="招聘助手")

    chain = chat_chains[session_id]

    try:
        response = await chain.achat(request.message)
        return ChatResponse(
            response=response,
            session_id=session_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """流式对话接口"""
    session_id = request.session_id or str(uuid.uuid4())

    if session_id not in chat_chains:
        chat_chains[session_id] = BasicChatChain(role="招聘助手")

    chain = chat_chains[session_id]

    async def generate():
        try:
            async for chunk in chain.llm.astream(
                [{"role": "user", "content": request.message}]
            ):
                yield f"data: {chunk}\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


# ============== 简历解析接口 ==============

@router.post("/resume/parse", response_model=ResumeParseResponse)
async def parse_resume(request: ResumeParseRequest):
    """解析简历文本"""
    try:
        parser = ResumeParser(provider="minimax")
        result = await parser.aparse(request.resume_text)
        return ResumeParseResponse(success=True, data=result)
    except Exception as e:
        return ResumeParseResponse(success=False, error=str(e))


@router.post("/resume/upload")
async def upload_resume(file: UploadFile = File(...)):
    """上传并解析简历 PDF"""
    import tempfile
    import os

    # 保存临时文件
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # 提取文本
        from app.retrieval.pdf_processor import PDFProcessor
        processor = PDFProcessor()
        text = processor.extract_text_from_pdf(tmp_path)

        if not text:
            return ResumeParseResponse(success=False, error="无法从 PDF 提取文本")

        # 解析
        parser = ResumeParser(provider="minimax")
        result = parser.parse(text)

        return ResumeParseResponse(success=True, data=result)
    except Exception as e:
        return ResumeParseResponse(success=False, error=str(e))
    finally:
        os.unlink(tmp_path)


# ============== 技能匹配接口 ==============

@router.post("/match/skills", response_model=SkillMatchResponse)
async def match_skills(request: SkillMatchRequest):
    """评估候选人与岗位的匹配度"""
    try:
        matcher = SkillMatchChain(provider="minimax")
        result = matcher.evaluate(request.resume_text, request.job_requirements)
        return SkillMatchResponse(success=True, data=result)
    except Exception as e:
        return SkillMatchResponse(success=False, error=str(e))


# ============== RAG 查询接口 ==============

@router.post("/rag/query", response_model=RAGQueryResponse)
async def rag_query(request: RAGQueryRequest):
    """RAG 检索问答"""
    try:
        rag_chain = RAGChain(provider="minimax")
        result = await rag_chain.aquery(request.question)
        return RAGQueryResponse(
            success=True,
            answer=result["answer"],
            sources=result.get("sources"),
        )
    except Exception as e:
        return RAGQueryResponse(success=False, error=str(e))


@router.post("/rag/index", response_model=DocumentIndexResponse)
async def index_documents(request: DocumentIndexRequest):
    """索引简历文档到 Milvus"""
    try:
        pipeline = ResumePipeline()
        result = pipeline.process_resumes(request.folder_path)

        # 插入 Milvus
        from app.retrieval.milvus_client import MilvusClient
        from app.retrieval.embedder import default_embedder

        client = MilvusClient()
        client.create_collection(dim=default_embedder.dimension)

        texts = [c["text"] for c in result["chunks"]]
        if texts:
            client.insert(
                texts=texts,
                embeddings=result["embeddings"],
                metadata=result["metadata"],
            )

        return DocumentIndexResponse(
            success=True,
            indexed_count=result["total_resumes"],
        )
    except Exception as e:
        return DocumentIndexResponse(success=False, error=str(e), indexed_count=0)


# ============== 面试 Agent 接口 ==============

@router.post("/interview/start", response_model=InterviewStartResponse)
async def start_interview(request: InterviewStartRequest):
    """开始面试"""
    session_id = str(uuid.uuid4())
    agent = InterviewAgent()
    initial_message = agent.start(request.candidate_name)

    interview_agents[session_id] = agent

    return InterviewStartResponse(
        session_id=session_id,
        initial_message=initial_message,
    )


@router.post("/interview/respond", response_model=InterviewRespondResponse)
async def respond_interview(request: InterviewRespondRequest):
    """面试对话"""
    if request.session_id not in interview_agents:
        raise HTTPException(status_code=404, detail="会话不存在")

    agent = interview_agents[request.session_id]

    # 获取当前状态
    if not hasattr(agent, "_current_state"):
        agent._current_state = {
            "messages": [],
            "current_step": "init",
            "candidate_info": {"name": ""},
            "evaluation": {},
            "is_complete": False,
        }

    state = agent.respond(agent._current_state, request.user_input)
    agent._current_state = state

    last_message = state["messages"][-1].content if state["messages"] else ""

    return InterviewRespondResponse(
        ai_message=last_message,
        is_complete=state.get("is_complete", False),
        evaluation=state.get("evaluation"),
    )


# ============== 批处理接口 ==============

@router.post("/batch/resume/analyze")
async def batch_analyze_resumes(files: list[UploadFile] = File(...)):
    """批量分析简历"""
    results = []

    for file in files:
        # 处理每个文件
        # ... (类似 upload_resume)
        results.append({"filename": file.filename, "status": "processed"})

    return {"results": results, "total": len(results)}


# ============== 系统接口 ==============

@router.get("/chains/list")
async def list_chains():
    """列出活跃的对话会话"""
    return {"active_sessions": list(chat_chains.keys())}


@router.delete("/chains/{session_id}")
async def delete_chain(session_id: str):
    """删除对话会话"""
    if session_id in chat_chains:
        del chat_chains[session_id]
    if session_id in interview_agents:
        del interview_agents[session_id]
    return {"status": "deleted"}