"""Milvus 向量数据库客户端"""
from typing import List, Optional, Dict, Any
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
from pymilvus.exceptions import CollectionNotExistException

from app.config import config


class MilvusClient:
    """Milvus 向量库客户端"""

    def __init__(
        self,
        host: str = config.MILVUS_HOST,
        port: int = config.MILVUS_PORT,
        collection_name: str = config.MILVUS_COLLECTION,
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.collection: Optional[Collection] = None
        self._connect()

    def _connect(self):
        """连接 Milvus"""
        try:
            connections.connect(host=self.host, port=self.port)
            self.alias = "default"
        except Exception:
            self.alias = "default"

    def _create_collection_if_not_exists(self, dim: int = 384):
        """创建 Collection（如果不存在）"""
        try:
            if utility.has_collection(self.collection_name):
                self.collection = Collection(self.collection_name)
                return
        except Exception:
            pass

        # 定义字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="resume_text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=1000),  # JSON 字符串
        ]

        schema = CollectionSchema(fields=fields, description="简历向量库")
        self.collection = Collection(name=self.collection_name, schema=schema)

        # 创建索引
        index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "L2",
            "params": {"nlist": 128},
        }
        self.collection.create_index(field_name="embedding", index_params=index_params)

    def create_collection(self, dim: int = 384):
        """显式创建 Collection"""
        self._create_collection_if_not_exists(dim)

    def insert(
        self, texts: List[str], embeddings: List[List[float]], metadata: List[Dict[str, Any]]
    ) -> List[int]:
        """
        插入向量数据

        Args:
            texts: 文本列表
            embeddings: 向量列表
            metadata: 元数据列表

        Returns:
            List[int]: 插入的 ID 列表
        """
        if not self.collection:
            self._create_collection_if_not_exists()

        import json

        data = [
            texts,
            embeddings,
            [json.dumps(m) for m in metadata],
        ]

        result = self.collection.insert(data)
        self.collection.flush()
        return result.primary_keys

    def search(
        self, query_embedding: List[float], top_k: int = 5, filters: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        向量检索

        Args:
            query_embedding: 查询向量
            top_k: 返回数量
            filters: 过滤条件（Milvus 表达式）

        Returns:
            List[Dict]: 检索结果
        """
        if not self.collection:
            self._create_collection_if_not_exists()

        search_params = {"metric_type": "L2", "params": {"nprobe": 10}}

        results = self.collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=filters,
            output_fields=["id", "resume_text", "metadata"],
        )

        import json

        parsed_results = []
        for hits in results:
            for hit in hits:
                parsed_results.append({
                    "id": hit.id,
                    "distance": hit.distance,
                    "text": hit.entity.get("resume_text"),
                    "metadata": json.loads(hit.entity.get("metadata", "{}")),
                })

        return parsed_results

    def delete_by_ids(self, ids: List[int]):
        """删除指定 ID 的记录"""
        if not self.collection:
            return
        self.collection.delete(f"id in {ids}")
        self.collection.flush()

    def drop_collection(self):
        """删除整个 Collection"""
        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            self.collection = None

    def get_collection_info(self) -> Dict[str, Any]:
        """获取 Collection 信息"""
        if not self.collection:
            return {"status": "not_connected"}

        import json

        return {
            "name": self.collection_name,
            "num_entities": self.collection.num_entities,
            "description": self.collection.description,
        }

    def close(self):
        """关闭连接"""
        connections.disconnect(alias="default")


# ============== Milvus + LangChain 集成 ==============
from langchain_community.vectorstores import Milvus
from langchain_huggingface import HuggingFaceEmbeddings


def create_milvus_vectorstore(
    embedding_model: HuggingFaceEmbeddings,
    collection_name: str = config.MILVUS_COLLECTION,
) -> Milvus:
    """创建 LangChain + Milvus 向量存储"""

    return Milvus(
        embedding_function=embedding_model,
        collection_name=collection_name,
        connection_args={
            "host": config.MILVUS_HOST,
            "port": config.MILVUS_PORT,
        },
        drop_old=False,  # 不删除已存在的 collection
    )


# ============== 使用示例 ==============
if __name__ == "__main__":
    # 简单测试
    client = MilvusClient()

    # 确保 collection 存在
    client.create_collection(dim=384)

    # 插入测试数据
    test_texts = ["Python工程师 5年经验", "Java后端开发 3年经验"]
    test_embeddings = [[0.1] * 384, [0.2] * 384]  # 简化示例
    test_metadata = [{"name": "张三"}, {"name": "李四"}]

    ids = client.insert(test_texts, test_embeddings, test_metadata)
    print(f"Inserted IDs: {ids}")

    # 搜索
    results = client.search([0.1] * 384, top_k=1)
    print(f"Search results: {results}")

    client.close()