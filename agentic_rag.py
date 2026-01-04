from typing import TypedDict, Literal
from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
import json

from vector_store import VectorStore


class AgentState(TypedDict):
    """State that flows through the agent graph."""
    question: str
    retrieved_docs: list[dict]
    retrieval_queries: list[str]
    critique: str
    needs_more_context: bool
    iteration: int
    final_answer: str
    max_iterations: int



RETRIEVER_QUERY_PROMPT = """You are a search query optimizer. Given a user question and optionally previous queries that didn't yield good results, generate an optimal search query.

User Question: {question}

Previous Queries Tried: {previous_queries}

Critic Feedback: {critique}

Generate a single, focused search query that will help find relevant information. Output ONLY the search query, nothing else."""


CRITIC_PROMPT = """You are a critical evaluator for a RAG system. Your job is to assess whether the retrieved context is sufficient to answer the user's question.

User Question: {question}

Retrieved Context:
{context}

Evaluate the context and respond with a JSON object:
{{
    "is_sufficient": true/false,
    "reasoning": "Brief explanation of your assessment",
    "missing_information": "What information is missing (if any)",
    "suggested_query": "A better search query if more retrieval is needed"
}}

Be strict but fair. The context is sufficient if it contains the key information needed to answer the question accurately."""


GENERATOR_PROMPT = """You are a helpful assistant that answers questions based on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer based ONLY on the provided context
- If the context doesn't fully answer the question, acknowledge the limitations
- Be concise and accurate
- Cite which document(s) the information came from using [Source: filename]

Answer:"""



class AgenticRAG:
    """Agentic RAG system with Azure OpenAI."""
    
    def __init__(
        self,
        vector_store: VectorStore,
        azure_endpoint: str,
        azure_api_key: str,
        azure_deployment: str,
        api_version: str = "2024-02-15-preview",
        temperature: float = 0.1,
        top_k: int = 5,
        max_iterations: int = 3,
    ):
        self.vector_store = vector_store
        self.top_k = top_k
        self.max_iterations = max_iterations
        
        # Initialize Azure OpenAI LLM
        self.llm = AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
            azure_deployment=azure_deployment,
            api_version=api_version,
            temperature=temperature,
        )
        
        # Build the agent graph
        self.graph = self._build_graph()
    
    def _format_docs(self, docs: list[dict]) -> str:
        """Format retrieved documents for context."""
        if not docs:
            return "No documents retrieved."
        
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.get("source", "Unknown")
            content = doc.get("content", "")
            formatted.append(f"[Document {i} - {source}]:\n{content}")
        return "\n\n---\n\n".join(formatted)
    
    # ---------- Node: Retrieve ----------
    def retrieve_node(self, state: AgentState) -> AgentState:
        """Tool: Retrieve relevant documents from vector store."""
        print(f"🔍 Retrieving documents (iteration {state['iteration'] + 1})...")
        
        # Generate optimized query
        if state["iteration"] == 0:
            query = state["question"]
        else:
            query_prompt = RETRIEVER_QUERY_PROMPT.format(
                question=state["question"],
                previous_queries=", ".join(state["retrieval_queries"]),
                critique=state.get("critique", "No critique yet"),
            )
            query = self.llm.invoke(query_prompt).content.strip()
        
        print(f"   Query: {query}")
        
        # Retrieve documents
        results = self.vector_store.similarity_search(query, top_k=self.top_k)
        
        # Format results
        new_docs = [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "score": round(score, 4),
            }
            for doc, score in results
        ]
        
        # Merge with existing docs (deduplicate)
        existing_contents = {d["content"] for d in state["retrieved_docs"]}
        for doc in new_docs:
            if doc["content"] not in existing_contents:
                state["retrieved_docs"].append(doc)
                existing_contents.add(doc["content"])
        
        state["retrieval_queries"].append(query)
        state["iteration"] += 1
        
        print(f"   Retrieved {len(new_docs)} docs, total: {len(state['retrieved_docs'])}")
        
        return state
    
    # ---------- Node: Critic ----------
    def critic_node(self, state: AgentState) -> AgentState:
        """Self-reflection: Evaluate if retrieved context is sufficient."""
        print("🤔 Critic evaluating context...")
        
        context = self._format_docs(state["retrieved_docs"])
        
        critic_prompt = CRITIC_PROMPT.format(
            question=state["question"],
            context=context,
        )
        
        response = self.llm.invoke(critic_prompt).content
        
        # Parse critic response
        try:
            json_start = response.find("{")
            json_end = response.rfind("}") + 1
            if json_start != -1 and json_end > json_start:
                critique_json = json.loads(response[json_start:json_end])
                is_sufficient = critique_json.get("is_sufficient", True)
                reasoning = critique_json.get("reasoning", "")
                state["critique"] = f"{reasoning}. Missing: {critique_json.get('missing_information', 'None')}"
            else:
                is_sufficient = True
                state["critique"] = response
        except json.JSONDecodeError:
            is_sufficient = "sufficient" in response.lower() and "not sufficient" not in response.lower()
            state["critique"] = response
        
        # Check iteration limit
        if state["iteration"] >= state["max_iterations"]:
            print(f"   Max iterations ({state['max_iterations']}) reached, proceeding to generate")
            is_sufficient = True
        
        state["needs_more_context"] = not is_sufficient
        
        print(f"   Sufficient: {is_sufficient}")
        if not is_sufficient:
            print(f"   Critique: {state['critique'][:100]}...")
        
        return state
    
    # ---------- Node: Generate ----------
    def generate_node(self, state: AgentState) -> AgentState:
        """Generate final answer based on retrieved context."""
        print("✍️  Generating final answer...")
        
        context = self._format_docs(state["retrieved_docs"])
        
        generator_prompt = GENERATOR_PROMPT.format(
            context=context,
            question=state["question"],
        )
        
        response = self.llm.invoke(generator_prompt).content
        state["final_answer"] = response
        
        print("✅ Answer generated")
        
        return state
    
    # ---------- Routing ----------
    def should_continue(self, state: AgentState) -> Literal["retrieve", "generate"]:
        """Decide whether to retrieve more or generate answer."""
        if state["needs_more_context"]:
            return "retrieve"
        return "generate"
    
    # ---------- Build Graph ----------
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph agent graph."""
        
        workflow = StateGraph(AgentState)
        
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("critic", self.critic_node)
        workflow.add_node("generate", self.generate_node)
        
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "critic")
        workflow.add_conditional_edges(
            "critic",
            self.should_continue,
            {
                "retrieve": "retrieve",
                "generate": "generate",
            }
        )
        workflow.add_edge("generate", END)
        
        return workflow.compile()
    
    # ---------- Public Interface ----------
    def query(self, question: str) -> dict:
        """Run the agentic RAG pipeline."""
        print(f"\n{'='*50}")
        print(f"Question: {question}")
        print('='*50)
        
        initial_state: AgentState = {
            "question": question,
            "retrieved_docs": [],
            "retrieval_queries": [],
            "critique": "",
            "needs_more_context": True,
            "iteration": 0,
            "final_answer": "",
            "max_iterations": self.max_iterations,
        }
        
        final_state = self.graph.invoke(initial_state)
        
        return {
            "question": question,
            "answer": final_state["final_answer"],
            "sources": final_state["retrieved_docs"],
            "num_sources": len(final_state["retrieved_docs"]),
            "iterations": final_state["iteration"],
            "queries_used": final_state["retrieval_queries"],
        }


# ============== Simple RAG (Non-Agentic Fallback) ==============

class SimpleRAGChain:
    """Simple RAG without agentic behavior."""
    
    def __init__(
        self,
        vector_store: VectorStore,
        azure_endpoint: str,
        azure_api_key: str,
        azure_deployment: str,
        api_version: str = "2024-02-15-preview",
        temperature: float = 0.1,
        top_k: int = 5,
    ):
        self.vector_store = vector_store
        self.top_k = top_k
        
        self.llm = AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
            azure_deployment=azure_deployment,
            api_version=api_version,
            temperature=temperature,
        )
    
    def _format_docs(self, docs: list[tuple[Document, float]]) -> str:
        formatted = []
        for i, (doc, score) in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            formatted.append(f"[Document {i} - {source}]:\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)
    
    def query(self, question: str) -> dict:
        results = self.vector_store.similarity_search(question, top_k=self.top_k)
        
        context = self._format_docs(results)
        prompt = GENERATOR_PROMPT.format(context=context, question=question)
        answer = self.llm.invoke(prompt).content
        
        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "score": round(score, 4),
                }
                for doc, score in results
            ],
            "num_sources": len(results),
            "iterations": 1,
            "queries_used": [question],
        }