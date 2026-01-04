from langchain_chroma import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.documents import Document


class VectorStore:
    """ChromaDB vector store wrapper with Azure OpenAI embeddings."""
    
    def __init__(
        self,
        azure_endpoint: str,
        azure_api_key: str,
        azure_deployment: str,
        api_version: str = "2024-02-15-preview",
        persist_directory: str = "./chroma_db",
        collection_name: str = "rag_documents",
    ):
        # Azure OpenAI Embeddings
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
            azure_deployment=azure_deployment,
            api_version=api_version,
        )
        
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self._vectorstore: Chroma | None = None
    
    @property
    def vectorstore(self) -> Chroma:
        """Lazy initialization of vector store."""
        if self._vectorstore is None:
            self._vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
            )
        return self._vectorstore
    
    def add_documents(self, documents: list[Document]) -> list[str]:
        """Add documents to the vector store. Returns document IDs."""
        if not documents:
            return []
        return self.vectorstore.add_documents(documents)
    
    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[tuple[Document, float]]:
        """Search for similar documents with scores."""
        results = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=top_k
        )
        if score_threshold is not None:
            results = [(doc, score) for doc, score in results if score >= score_threshold]
        return results
    
    def get_retriever(self, top_k: int = 5):
        """Get a LangChain retriever interface."""
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )
    
    def delete_collection(self):
        """Delete the entire collection."""
        self.vectorstore.delete_collection()
        self._vectorstore = None
    
    def get_collection_stats(self) -> dict:
        """Get collection statistics."""
        collection = self.vectorstore._collection
        return {
            "name": self.collection_name,
            "count": collection.count(),
        }