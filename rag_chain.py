from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

from vector_store import VectorStore

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.

Instructions:
- Answer the question using ONLY the information from the context below
- If the context doesn't contain enough information, say "I don't have enough information to answer this question based on the provided documents"
- Be concise and accurate
- Cite your sources by mentioning which document the information came from

Context:
{context}"""

USER_PROMPT = """Question: {question}

Answer:"""


class RAGChain:
    """RAG chain using LangChain with Ollama (local LLM)."""
    
    def __init__(
        self,
        vector_store: VectorStore,
        model: str = "llama3.2",
        temperature: float = 0.1,
        top_k: int = 5,
    ):
        self.vector_store = vector_store
        self.top_k = top_k
        
        # Initialize Ollama (local, no API key needed)
        self.llm = ChatOllama(
            model=model,
            temperature=temperature,
        )
        
        # Build prompt template
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", USER_PROMPT),
        ])
        
        # Output parser
        self.output_parser = StrOutputParser()
    
    def _format_docs(self, docs: list[Document]) -> str:
        """Format retrieved documents into context string."""
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            formatted.append(f"[Document {i} - {source}]:\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)
    
    def retrieve(self, query: str) -> list[tuple[Document, float]]:
        """Retrieve relevant documents with scores."""
        return self.vector_store.similarity_search(query, top_k=self.top_k)
    
    def generate(self, query: str, contexts: list[Document]) -> str:
        """Generate answer from query and contexts."""
        context_str = self._format_docs(contexts)
        
        chain = self.prompt | self.llm | self.output_parser
        
        return chain.invoke({
            "context": context_str,
            "question": query,
        })
    
    def query(self, question: str) -> dict:
        """Full RAG pipeline: retrieve + generate."""
        # Retrieve
        results = self.retrieve(question)
        documents = [doc for doc, _ in results]
        scores = [score for _, score in results]
        
        # Generate
        answer = self.generate(question, documents)
        
        # Build response
        sources = [
            {
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "relevance_score": round(score, 4),
            }
            for doc, score in zip(documents, scores)
        ]
        
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "num_sources": len(sources),
        }
    
    def build_chain(self):
        """Build a LangChain LCEL chain for the full RAG pipeline."""
        retriever = self.vector_store.get_retriever(top_k=self.top_k)
        
        chain = (
            {"context": retriever | self._format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | self.output_parser
        )
        return chain