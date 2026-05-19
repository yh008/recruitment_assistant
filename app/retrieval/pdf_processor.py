"""PDF 处理模块 - 简历解析与分块"""
import os
import re
from typing import List, Dict, Any, Optional
from pypdf import PdfReader
import asyncio
from concurrent.futures import ThreadPoolExecutor

from app.config import config
from app.retrieval.embedder import default_embedder


class PDFProcessor:
    """PDF 简历处理器"""

    def __init__(self, folder: str = config.PDF_FOLDER):
        self.folder = folder
        self.executor = ThreadPoolExecutor(max_workers=4)

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        从 PDF 提取文本内容

        Args:
            pdf_path: PDF 文件路径

        Returns:
            str: 提取的文本内容
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        reader = PdfReader(pdf_path)
        texts = []

        for page in reader.pages:
            text = page.extract_text()
            if text:
                texts.append(text)

        return "\n".join(texts)

    def extract_texts_from_folder(self, folder: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        从文件夹提取所有 PDF 的文本

        Args:
            folder: 文件夹路径，默认使用配置的文件夹

        Returns:
            List[Dict]: 包含文件名和文本的列表
        """
        folder = folder or self.folder
        if not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)
            return []

        results = []
        for filename in os.listdir(folder):
            if filename.lower().endswith(".pdf"):
                pdf_path = os.path.join(folder, filename)
                try:
                    text = self.extract_text_from_pdf(pdf_path)
                    results.append({
                        "filename": filename,
                        "path": pdf_path,
                        "text": text,
                        "success": True,
                    })
                except Exception as e:
                    results.append({
                        "filename": filename,
                        "path": pdf_path,
                        "text": "",
                        "success": False,
                        "error": str(e),
                    })

        return results

    async def aextract_texts_from_folder(self, folder: Optional[str] = None) -> List[Dict[str, Any]]:
        """异步版本"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self.extract_texts_from_folder, folder)


class TextChunker:
    """文本分块器 - RAG 必备"""

    def __init__(self, chunk_size: int = config.CHUNK_SIZE, chunk_overlap: int = config.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, filename: str = "") -> List[Dict[str, Any]]:
        """
        将文本分块

        Args:
            text: 原始文本
            filename: 文件名（用于元数据）

        Returns:
            List[Dict]: 分块列表，每块包含文本和元数据
        """
        # 简单分块：按段落分割
        paragraphs = self._split_into_paragraphs(text)

        chunks = []
        current_chunk = []
        current_size = 0

        for para in paragraphs:
            para_size = len(para)

            # 如果单个段落超过 chunk_size，切分句子
            if para_size > self.chunk_size:
                # 先保存当前 chunk
                if current_chunk:
                    chunks.append(self._create_chunk(current_chunk, filename))
                    current_chunk = []
                    current_size = 0

                # 切分长段落
                sentences = self._split_sentences(para)
                for sentence in sentences:
                    if current_size + len(sentence) > self.chunk_size and current_chunk:
                        chunks.append(self._create_chunk(current_chunk, filename))
                        # 带 overlap 的下一个 chunk
                        overlap_text = " ".join(current_chunk[-2:]) if len(current_chunk) >= 2 else ""
                        current_chunk = [overlap_text, sentence]
                        current_size = len(overlap_text) + len(sentence)
                    else:
                        current_chunk.append(sentence)
                        current_size += len(sentence)
            else:
                if current_size + para_size > self.chunk_size and current_chunk:
                    chunks.append(self._create_chunk(current_chunk, filename))
                    # overlap
                    overlap_text = " ".join(current_chunk[-2:]) if len(current_chunk) >= 2 else ""
                    current_chunk = [overlap_text, para]
                    current_size = len(overlap_text) + para_size
                else:
                    current_chunk.append(para)
                    current_size += para_size

        # 处理最后一个 chunk
        if current_chunk:
            chunks.append(self._create_chunk(current_chunk, filename))

        return chunks

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """按空行分割成段落"""
        return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    def _split_sentences(self, text: str) -> List[str]:
        """简单句子分割（中文/英文）"""
        # 中文句号，英文句号+问号+感叹号
        sentences = re.split(r'(?<=[。！？.?!])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _create_chunk(self, lines: List[str], filename: str) -> Dict[str, Any]:
        """创建 chunk 字典"""
        text = " ".join(lines)
        return {
            "text": text,
            "metadata": {
                "source": filename,
                "char_count": len(text),
                "line_count": len(lines),
            }
        }


# ============== 简历文档处理管道 ==============
class ResumePipeline:
    """简历处理完整管道"""

    def __init__(self):
        self.pdf_processor = PDFProcessor()
        self.chunker = TextChunker()
        self.embedder = default_embedder

    def process_resumes(self, folder: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        处理文件夹中的所有简历

        Returns:
            List[Dict]: 处理结果，包含 chunks 和 embeddings
        """
        # 1. 提取 PDF 文本
        pdf_results = self.pdf_processor.extract_texts_from_folder(folder)

        all_chunks = []
        all_embeddings = []
        metadata = []

        for result in pdf_results:
            if not result["success"]:
                continue

            # 2. 分块
            chunks = self.chunker.chunk_text(result["text"], result["filename"])

            # 3. 嵌入
            texts = [c["text"] for c in chunks]
            embeddings = self.embedder.embed_texts(texts)

            all_chunks.extend(chunks)
            all_embeddings.extend(embeddings)
            metadata.extend([{**c["metadata"], "filename": result["filename"]} for c in chunks])

        return {
            "chunks": all_chunks,
            "embeddings": all_embeddings,
            "metadata": metadata,
            "total_resumes": len([r for r in pdf_results if r["success"]]),
        }

    async def aprocess_resumes(self, folder: Optional[str] = None) -> Dict[str, Any]:
        """异步处理"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self.process_resumes, folder)


# 使用示例
if __name__ == "__main__":
    pipeline = ResumePipeline()

    # 处理简历
    result = pipeline.process_resumes()

    print(f"处理了 {result['total_resumes']} 份简历")
    print(f"总 chunks: {len(result['chunks'])}")

    # 插入 Milvus
    if result["chunks"]:
        from app.retrieval.milvus_client import MilvusClient

        client = MilvusClient()
        client.create_collection(dim=default_embedder.dimension)

        texts = [c["text"] for c in result["chunks"]]
        client.insert(
            texts=texts,
            embeddings=result["embeddings"],
            metadata=result["metadata"]
        )
        print(f"已插入 Milvus")

        # 搜索测试
        search_results = client.search(result["embeddings"][0], top_k=3)
        print(f"搜索结果: {len(search_results)} 条")

        client.close()