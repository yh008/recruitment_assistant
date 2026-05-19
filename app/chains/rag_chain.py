"""RAG 检索增强生成链 - 使用 langchain-core"""
from typing import List, Dict, Optional, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.llm import get_llm
from app.core.prompt import RAG_TEMPLATE, CONTEXT_QA_TEMPLATE
from app.config import config


class RAGChain:
    """RAG 检索链（简化版，不依赖 Milvus）"""

    def __init__(
        self,
        collection_name: str = config.MILVUS_COLLECTION,
        provider: str = "minimax",
        top_k: int = 5,
    ):
        self.provider = provider
        self.top_k = top_k
        self.llm = get_llm(provider)
        self.collection_name = collection_name

        # 注意：完整 RAG 需要 Milvus，这里提供基础实现
        self._vectorstore = None

    def _init_vectorstore(self):
        """延迟初始化向量存储"""
        if self._vectorstore is None:
            try:
                from app.retrieval.milvus_client import create_milvus_vectorstore
                from app.retrieval.embedder import default_embedder
                self._vectorstore = create_milvus_vectorstore(
                    embedding_model=default_embedder.embeddings,
                    collection_name=self.collection_name,
                )
            except Exception as e:
                print(f"向量存储初始化失败: {e}")
                self._vectorstore = None
        return self._vectorstore

    def query(self, question: str) -> Dict[str, Any]:
        """
        查询

        Returns:
            Dict: 包含 answer 和 sources
        """
        try:
            from app.retrieval.milvus_client import MilvusClient
            from app.retrieval.embedder import default_embedder

            # 直接使用 MilvusClient 进行检索
            milvus_client = MilvusClient()
            query_embedding = default_embedder.embed_text(question)
            results = milvus_client.search(query_embedding, top_k=self.top_k)
            milvus_client.close()

            if not results:
                return {
                    "answer": "未找到相关简历内容",
                    "sources": [],
                }

            # 构建上下文
            context = "\n\n".join([r["text"] for r in results])

            # 生成答案
            prompt = ChatPromptTemplate.from_messages([
                ("system", """你是一个技术面试助手，根据提供的简历内容回答问题。

如果上下文中没有相关信息，请明确说明"我没有找到相关内容"。
不要编造信息，不要回答简历内容之外的问题。"""),
                ("human", "简历内容：\n{context}\n\n问题：{question}"),
            ])

            chain = prompt | self.llm._llm | StrOutputParser()
            answer = chain.invoke({"context": context, "question": question})

            return {
                "answer": answer,
                "sources": [
                    {
                        "content": r["text"][:200] + "..." if len(r["text"]) > 200 else r["text"],
                        "metadata": r["metadata"],
                    }
                    for r in results
                ],
            }
        except Exception as e:
            return {
                "answer": f"查询出错: {str(e)}",
                "sources": [],
            }

    async def aquery(self, question: str) -> Dict[str, Any]:
        """异步查询"""
        return self.query(question)


class AdvancedRAGChain:
    """高级 RAG 链 - 包含多种优化策略"""

    def __init__(
        self,
        collection_name: str = config.MILVUS_COLLECTION,
        provider: str = "minimax",
    ):
        self.llm = get_llm(provider)
        self.collection_name = collection_name
        self._vectorstore = None

    def _init_vectorstore(self):
        if self._vectorstore is None:
            try:
                from app.retrieval.milvus_client import create_milvus_vectorstore
                from app.retrieval.embedder import default_embedder
                self._vectorstore = create_milvus_vectorstore(
                    embedding_model=default_embedder.embeddings,
                    collection_name=self.collection_name,
                )
            except Exception:
                self._vectorstore = None
        return self._vectorstore

    def query_with_rerank(self, question: str) -> Dict[str, Any]:
        """
        查询 + 重排序

        实际项目中可以加一个重排序模型（如 BAAI/bge-reranker-base）
        """
        vectorstore = self._init_vectorstore()
        if vectorstore is None:
            return {"answer": "向量存储未初始化", "sources": []}

        try:
            # 检索更多候选
            retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
            docs = retriever.get_relevant_documents(question)

            # 简单重排序（实际用模型）
            reranked = self._simple_rerank(question, docs)

            # 构建上下文
            context = "\n\n".join([doc.page_content for doc in reranked[:3]])

            prompt = ChatPromptTemplate.from_messages([
                ("system", "你是一个技术面试助手，根据上下文回答问题。"),
                ("human", "上下文：\n{context}\n\n问题：{question}"),
            ])

            chain = prompt | self.llm._llm | StrOutputParser()
            answer = chain.invoke({"context": context, "question": question})

            return {
                "answer": answer,
                "sources": reranked[:3],
            }
        except Exception as e:
            return {"answer": f"查询出错: {str(e)}", "sources": []}

    def _simple_rerank(self, query: str, docs: List) -> List:
        """简单重排序（实际用模型）"""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        if not docs:
            return []

        texts = [doc.page_content for doc in docs]
        all_texts = [query] + texts

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(all_texts)

        similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0]

        # 按相似度排序
        sorted_indices = similarities.argsort()[::-1]
        return [docs[i] for i in sorted_indices]

    def query_with_expansion(self, question: str) -> Dict[str, Any]:
        """
        查询扩展 - 改写问题获取更好的检索结果
        """
        # 扩展问题
        expansion_prompt = f"""请将这个问题改写成3个不同的表达方式，保持意思不变：

原问题：{question}

输出格式（每行一个）：
1. ...
2. ...
3. ..."""

        messages = [{"role": "user", "content": expansion_prompt}]
        expansions = self.llm.invoke(messages)

        # 简单处理：只用原问题
        return self.query_with_rerank(question)


class ResumeQARetrievalChain:
    """简历问答 RAG 链 - 针对简历场景优化"""

    def __init__(self, provider: str = "minimax"):
        self.llm = get_llm(provider)

    def answer(
        self,
        question: str,
        resume_text: str,
        use_rag: bool = False,
        retrieved_docs: Optional[List] = None,
    ) -> Dict[str, Any]:
        """
        回答关于简历的问题

        Args:
            question: 问题
            resume_text: 简历全文（用于直接问答或作为 RAG 上下文）
            use_rag: 是否使用 RAG
            retrieved_docs: RAG 检索到的文档
        """
        if use_rag and retrieved_docs:
            context = "\n\n".join([doc.page_content for doc in retrieved_docs])
            prompt = f"""根据以下简历内容回答问题。

简历内容：
{context}

问题：{question}

请给出准确、专业的回答。"""
        else:
            prompt = CONTEXT_QA_TEMPLATE.format(context=resume_text, question=question)

        messages = [{"role": "user", "content": prompt}]
        answer = self.llm.invoke(messages)

        return {
            "answer": answer,
            "method": "rag" if use_rag else "direct",
        }

    def batch_answer(
        self,
        questions: List[str],
        resume_text: str,
    ) -> List[Dict[str, Any]]:
        """批量回答问题"""
        results = []
        for q in questions:
            result = self.answer(q, resume_text)
            results.append(result)
        return results


# 使用示例
if __name__ == "__main__":
    # 简历问答
    resume_qa = ResumeQARetrievalChain()
    result = resume_qa.answer(
        question="这个候选人的优势是什么？",
        resume_text="张三，5年Python经验，熟悉Django、FastAPI、Redis",
    )
    print(f"简历问答：{result['answer']}")
    print(f"方法：{result['method']}")

    print("\nRAG Chain 模块加载成功！")