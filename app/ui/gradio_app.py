"""Gradio 前端界面"""
import os
from typing import Tuple, List, Any

import gradio as gr

# 导入核心模块
from app.chains.basic_chain import BasicChatChain, ResumeAnalysisChain, SkillMatchChain
from app.chains.rag_chain import RAGChain, ResumeQARetrievalChain
from app.graph.interview_graph import InterviewAgent
from app.retrieval.pdf_processor import PDFProcessor, TextChunker
from app.retrieval.milvus_client import MilvusClient
from app.retrieval.embedder import default_embedder
from app.core.parser import ResumeParser
from app.config import config


# ============== 全局状态管理 ==============
class AppState:
    def __init__(self):
        self.chat_chain = BasicChatChain(role="招聘助手")
        self.resume_parser = ResumeParser(provider="minimax")
        self.skill_matcher = SkillMatchChain(provider="minimax")
        self.rag_chain = None
        self.interview_agent = None
        self.interview_state = None
        self.interview_history = []

    def reset(self):
        self.chat_chain.clear_history()


app_state = AppState()


# ============== Chat 标签页函数 ==============
def chat_response(message: str, history: List) -> Tuple[str, List]:
    """处理对话"""
    if not message.strip():
        return "", history

    try:
        response = app_state.chat_chain.chat(message)
        # 确保是字符串格式
        message_str = str(message) if message else ""
        response_str = str(response) if response is not None else "无响应"
        # 使用字典格式确保兼容性
        history.append({"role": "user", "content": message_str})
        history.append({"role": "assistant", "content": response_str})
    except Exception as e:
        history.append({"role": "user", "content": str(message)})
        history.append({"role": "assistant", "content": f"错误: {str(e)}"})

    return "", history


def clear_chat() -> Tuple[str, List]:
    """清空对话"""
    app_state.reset()
    return "", []


# ============== 简历解析标签页函数 ==============
def parse_resume_from_text(text: str) -> str:
    """解析简历文本"""
    if not text.strip():
        return "请输入简历内容"

    try:
        print(f"[UI] 开始解析简历: {text}")
        result = app_state.resume_parser.parse(text)
        print(f"[UI] 解析结果: {result}")
        skills = result.get('skills', [])
        skills_str = ', '.join(skills) if skills else '无'
        output = f"""解析结果：

姓名：{result.get('name', '未知')}
年龄：{result.get('age', '未提供')}
学历：{result.get('education', '未知')}
工作年限：{result.get('work_experience_years', 0)} 年
当前公司：{result.get('current_company', '未提供')}
期望职位：{result.get('expected_position', '未提供')}
薪资期望：{result.get('salary_expectation', '面议')}

核心技能：
{skills_str}"""
        return output
    except Exception as e:
        import traceback
        print(f"[UI] 解析异常: {e}")
        traceback.print_exc()
        return f"解析失败: {str(e)}"


def parse_resume_from_file(file: Any) -> str:
    """从文件解析简历"""
    if file is None:
        return "请上传简历文件"

    try:
        # Gradio File 返回 NamedString，有 .name 属性指向临时文件路径
        pdf_path = file.name
        processor = PDFProcessor()
        text = processor.extract_text_from_pdf(pdf_path)

        result = app_state.resume_parser.parse(text)

        output = f"""解析结果：

姓名：{result.get('name', '未知')}
年龄：{result.get('age', '未提供')}
学历：{result.get('education', '未知')}
工作年限：{result.get('work_experience_years', 0)} 年
当前公司：{result.get('current_company', '未提供')}
期望职位：{result.get('expected_position', '未提供')}
薪资期望：{result.get('salary_expectation', '面议')}

核心技能：
{', '.join(result.get('skills', []))}
"""
        return output
    except Exception as e:
        return f"解析失败: {str(e)}"


# ============== 技能匹配标签页函数 ==============
def match_skills(resume_text: str, job_req: str) -> str:
    """技能匹配"""
    if not resume_text.strip() or not job_req.strip():
        return "请填写简历和岗位要求"

    try:
        requirements = [line.strip() for line in job_req.split("\n") if line.strip()]

        result = app_state.skill_matcher.evaluate(resume_text, requirements)

        output = f"""匹配评估结果：

匹配分数：{result['match_score']}/100

✅ 匹配技能：
{', '.join(result['matched_skills'])}

❌ 缺失技能：
{', '.join(result['missing_skills'])}

💡 提升建议：
{chr(10).join([f"{i+1}. {s}" for i, s in enumerate(result['suggestions'])])}
"""
        return output
    except Exception as e:
        return f"评估失败: {str(e)}"


# ============== RAG 问答标签页函数 ==============
def init_rag_chain():
    """初始化 RAG 链"""
    if app_state.rag_chain is None:
        try:
            app_state.rag_chain = RAGChain(provider="minimax")
        except Exception as e:
            return None, f"RAG 初始化失败: {str(e)}"
    return app_state.rag_chain, None


def rag_query(question: str, history: List) -> Tuple[str, List]:
    """RAG 问答"""
    if not question.strip():
        return "", history

    try:
        chain, err = init_rag_chain()
        if err:
            history.append({"role": "user", "content": str(question)})
            history.append({"role": "assistant", "content": err})
            return "", history

        result = chain.query(question)
        history.append({"role": "user", "content": str(question)})
        history.append({"role": "assistant", "content": str(result.get("answer", "无响应"))})
        return "", history
    except Exception as e:
        history.append({"role": "user", "content": str(question)})
        history.append({"role": "assistant", "content": f"查询失败: {str(e)}"})
        return "", history


def index_resumes(folder_path: str) -> str:
    """索引简历"""
    if not folder_path.strip():
        return "请输入简历文件夹路径"

    try:
        processor = PDFProcessor()
        chunker = TextChunker()

        # 提取 PDF 文本
        pdf_results = processor.extract_texts_from_folder(folder_path)
        if not pdf_results:
            return "未找到简历文件"

        # 处理并插入 Milvus
        all_chunks = []
        all_embeddings = []
        all_metadata = []

        for result in pdf_results:
            if not result["success"]:
                continue
            chunks = chunker.chunk_text(result["text"], result["filename"])
            texts = [c["text"] for c in chunks]
            embeddings = default_embedder.embed_texts(texts)
            all_chunks.extend(texts)
            all_embeddings.extend(embeddings)
            all_metadata.extend([{**c["metadata"], "filename": result["filename"]} for c in chunks])

        if not all_chunks:
            return "没有可索引的内容"

        # 插入 Milvus
        milvus_client = MilvusClient()
        milvus_client.create_collection(dim=default_embedder.dimension)
        milvus_client.insert(all_chunks, all_embeddings, all_metadata)
        milvus_client.close()

        return f"成功索引 {len(pdf_results)} 份简历，共 {len(all_chunks)} 个文本块"
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"索引失败: {str(e)}"


def upload_and_index_resumes(files: List[Any]) -> str:
    """上传并索引简历文件"""
    if not files:
        return "请上传简历文件"

    try:
        processor = PDFProcessor()
        chunker = TextChunker()

        all_chunks = []
        all_embeddings = []
        all_metadata = []

        for file in files:
            pdf_path = file.name
            text = processor.extract_text_from_pdf(pdf_path)
            chunks = chunker.chunk_text(text, os.path.basename(pdf_path))
            texts = [c["text"] for c in chunks]
            embeddings = default_embedder.embed_texts(texts)
            all_chunks.extend(texts)
            all_embeddings.extend(embeddings)
            all_metadata.extend([{**c["metadata"], "filename": os.path.basename(pdf_path)} for c in chunks])

        if not all_chunks:
            return "没有可索引的内容"

        # 插入 Milvus
        milvus_client = MilvusClient()
        milvus_client.create_collection(dim=default_embedder.dimension)
        milvus_client.insert(all_chunks, all_embeddings, all_metadata)
        milvus_client.close()

        return f"成功索引 {len(files)} 份简历，共 {len(all_chunks)} 个文本块"
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"索引失败: {str(e)}"


# ============== 模拟面试标签页函数 ==============
def start_interview(candidate_name: str) -> Tuple[str, str]:
    """开始面试"""
    if not candidate_name.strip():
        return "请输入候选人姓名", ""

    try:
        app_state.interview_agent = InterviewAgent()
        initial_message = app_state.interview_agent.start(candidate_name)

        app_state.interview_state = {
            "messages": [],
            "current_step": "init",
            "candidate_info": {"name": candidate_name},
            "evaluation": {},
            "is_complete": False,
        }
        app_state.interview_history = [("系统", initial_message)]

        return "", initial_message
    except Exception as e:
        return f"面试初始化失败: {str(e)}", ""


def interview_respond(user_input: str) -> Tuple[str, str]:
    """面试对话"""
    if app_state.interview_agent is None:
        return "请先开始面试", ""

    if not user_input.strip():
        return "", ""

    try:
        state = app_state.interview_agent.respond(app_state.interview_state, user_input)
        app_state.interview_state = state

        ai_response = state["messages"][-1].content if state["messages"] else ""

        # 更新历史
        app_state.interview_history.append((user_input, ai_response))

        # 构建显示文本
        history_text = ""
        for human, ai in app_state.interview_history:
            history_text += f"用户: {human}\n助手: {ai}\n\n"

        if state.get("is_complete"):
            evaluation = state.get("evaluation", {})
            summary = f"\n\n【面试完成】综合评分: {evaluation.get('overall_score', 0)}/10"
            history_text += f"系统: {summary}"

        return "", history_text
    except Exception as e:
        return f"回复失败: {str(e)}", ""


def end_interview() -> str:
    """结束面试"""
    if app_state.interview_state:
        evaluation = app_state.interview_state.get("evaluation", {})
        summary = f"""【面试评估报告】

技术能力：{evaluation.get('tech_score', 0)}/10
项目经验：{evaluation.get('project_score', 0)}/10
沟通表达：{evaluation.get('behavioral_score', 0)}/10
综合评分：{evaluation.get('overall_score', 0)}/10
"""
        app_state.interview_history.append(("系统", summary))
    else:
        summary = "暂无面试记录"

    app_state.interview_agent = None
    app_state.interview_state = None

    return summary


# ============== 构建 Gradio 界面 ==============
def create_gradio_app() -> gr.Blocks:
    """创建 Gradio 应用"""

    with gr.Blocks(title="招聘助手 AI 应用") as app:
        gr.Markdown("# 招聘助手 AI 应用\n\n基于 LangChain + LangGraph + Milvus + Gradio 的智能招聘系统")

        with gr.Tab("💬 智能对话"):
            gr.Markdown("### 对话助手")
            chatbot = gr.Chatbot(height=400)
            msg_input = gr.Textbox(label="输入消息", placeholder="请输入您的问题...", scale=4)
            with gr.Row():
                submit_btn = gr.Button("发送", variant="primary")
                clear_btn = gr.Button("清空对话")

            submit_btn.click(chat_response, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
            msg_input.submit(chat_response, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
            clear_btn.click(clear_chat, outputs=[msg_input, chatbot])

        with gr.Tab("📄 简历解析"):
            gr.Markdown("### 简历信息提取")
            with gr.Row():
                with gr.Column(scale=1):
                    resume_input = gr.Textbox(label="简历文本", lines=10, placeholder="粘贴简历内容...")
                    parse_text_btn = gr.Button("解析文本", variant="primary")
                with gr.Column(scale=1):
                    file_input = gr.File(label="或上传 PDF", file_types=[".pdf"])
                    parse_file_btn = gr.Button("解析文件", variant="primary")

            parse_result = gr.Textbox(label="解析结果", lines=12, interactive=False)

            parse_text_btn.click(parse_resume_from_text, inputs=[resume_input], outputs=[parse_result])
            parse_file_btn.click(parse_resume_from_file, inputs=[file_input], outputs=[parse_result])

        with gr.Tab("🎯 技能匹配"):
            gr.Markdown("### 候选人与岗位匹配度评估")
            resume_text = gr.Textbox(label="简历内容", lines=6, placeholder="粘贴简历内容...")
            job_requirements = gr.Textbox(
                label="岗位要求（每行一条）",
                lines=5,
                placeholder="Python 3年以上\n熟悉 Web 框架\n数据库经验\n异步编程",
            )
            match_btn = gr.Button("评估匹配度", variant="primary")
            match_result = gr.Textbox(label="匹配结果", lines=10, interactive=False)

            match_btn.click(match_skills, inputs=[resume_text, job_requirements], outputs=[match_result])

        with gr.Tab("📚 RAG 问答"):
            gr.Markdown("### 简历知识库问答")
            gr.Markdown("提示：先索引简历到 Milvus 向量库，再进行问答")
            with gr.Row():
                rag_question = gr.Textbox(label="问题", placeholder="例如：张三有什么技能？", scale=4)
                rag_btn = gr.Button("查询", variant="primary")

            rag_chatbot = gr.Chatbot(height=300)
            rag_btn.click(rag_query, inputs=[rag_question, rag_chatbot], outputs=[rag_question, rag_chatbot])
            rag_question.submit(rag_query, inputs=[rag_question, rag_chatbot], outputs=[rag_question, rag_chatbot])

            gr.Markdown("#### 索引管理")
            with gr.Row():
                with gr.Column(scale=1):
                    index_file_input = gr.Files(label="上传简历 PDF", file_types=[".pdf"])
                    upload_index_btn = gr.Button("上传并索引", variant="primary")
                with gr.Column(scale=1):
                    folder_input = gr.Textbox(label="或输入文件夹路径", placeholder="/path/to/resumes")
                    folder_index_btn = gr.Button("索引文件夹", variant="primary")

            index_status = gr.Textbox(label="状态", interactive=False)
            upload_index_btn.click(upload_and_index_resumes, inputs=[index_file_input], outputs=[index_status])
            folder_index_btn.click(index_resumes, inputs=[folder_input], outputs=[index_status])

        with gr.Tab("🎤 模拟面试"):
            gr.Markdown("### AI 模拟面试官")
            candidate_name = gr.Textbox(label="候选人姓名", placeholder="请输入姓名")
            start_btn = gr.Button("开始面试", variant="primary")

            interview_display = gr.Textbox(label="面试对话", lines=20, interactive=False)
            interview_input = gr.Textbox(label="候选人回答", placeholder="请输入回答内容...")
            interview_submit = gr.Button("提交回答", variant="primary")
            end_btn = gr.Button("结束面试")
            final_report = gr.Textbox(label="面试评估报告", lines=8, interactive=False)

            start_btn.click(start_interview, inputs=[candidate_name], outputs=[interview_input, interview_display])
            interview_submit.click(interview_respond, inputs=[interview_input], outputs=[interview_input, interview_display])
            end_btn.click(lambda: end_interview(), outputs=[final_report])

    return app


# ============== 启动函数 ==============
def launch_app(host: str = "0.0.0.0", port: int = None):
    """启动 Gradio 应用"""
    port = port or config.GRADIO_PORT

    app = create_gradio_app()
    app.launch(
        server_name=host,
        server_port=port,
        share=False,
    )


if __name__ == "__main__":
    launch_app()