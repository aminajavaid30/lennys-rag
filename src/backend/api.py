"""
FastAPI backend server for Lenny's RAG Frontend.
Wraps the CLI commands to provide REST API endpoints.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import uuid
from pathlib import Path
import time

# Add parent directory to path to import backend modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config
from pipeline import RAGPipeline, RAGPipelineConfig
from utils import InterviewIndexer

# Initialize FastAPI app
app = FastAPI(title="Lenny's RAG API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
rag_pipeline = None
conversation_sessions = {}


# Pydantic models
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[str]
    retrieved_chunks: List[dict]
    confidence: float
    response_time: float  # Response time in seconds
    session_id: Optional[str] = None


class SessionStartResponse(BaseModel):
    session_id: str


class SessionEndResponse(BaseModel):
    message: str


class StatusResponse(BaseModel):
    embeddings_count: int
    status: str


class InterviewsListResponse(BaseModel):
    interviews: List[str]
    total: int


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the RAG pipeline on startup."""
    global rag_pipeline
    try:
        Config.validate()
        print("✅ Configuration validated")
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        print("Please set the following environment variables:")
        print("  - OPENAI_API_KEY")
        print("  - SUPABASE_URL")
        print("  - SUPABASE_KEY")
        return

    config = RAGPipelineConfig(
        use_sample_data=False,  # Use full data directory (not sample)
        clear_db_on_start=False,
    )
    rag_pipeline = RAGPipeline(config=config)
    print("✅ RAG Pipeline initialized")


# Health check endpoint
@app.get("/api/status", response_model=StatusResponse)
async def get_status():
    """Get the current status of the RAG system."""
    if not rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not initialized"
        )

    embedding_count = rag_pipeline.get_embeddings_count()
    return StatusResponse(
        embeddings_count=embedding_count,
        status="ready" if embedding_count > 0 else "no_data"
    )


# Single query endpoint
@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process a single query."""
    start_time = time.time()
    
    if not rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not initialized"
        )

    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty"
        )

    embedding_count = rag_pipeline.get_embeddings_count()
    if embedding_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No embeddings in database. Run ingestion first."
        )

    try:
        response = rag_pipeline.query(request.query)
        retrieved_chunks_dicts = [chunk.to_dict() for chunk in response.retrieved_chunks]
        
        # Extract sources from retrieved_chunks (source of truth)
        sources = []
        if retrieved_chunks_dicts and retrieved_chunks_dicts:  # Only if we have chunks
            source_files = set()
            for chunk in retrieved_chunks_dicts:
                source_file = chunk.get("source_file", "")
                if source_file:
                    source_files.add(source_file)
            sources = sorted(list(source_files))
        
        # If confidence is 0 (no context found), ensure sources and chunks are empty
        if response.confidence == 0.0:
            print(f"DEBUG (API): Confidence is 0.0, clearing sources and chunks")
            sources = []
            retrieved_chunks_dicts = []
        
        response_time = time.time() - start_time
        
        return QueryResponse(
            query=response.query,
            answer=response.answer,
            sources=sources,
            retrieved_chunks=retrieved_chunks_dicts,
            confidence=response.confidence,
            response_time=response_time,
        )
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"❌ Query error: {str(e)}")
        print(error_trace)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


# Session management endpoints
@app.post("/api/session/start", response_model=SessionStartResponse)
async def start_session():
    """Start a new conversation session."""
    if not rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not initialized"
        )

    embedding_count = rag_pipeline.get_embeddings_count()
    if embedding_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No embeddings in database. Run ingestion first."
        )

    try:
        session_id = rag_pipeline.start_session()
        conversation_sessions[session_id] = {
            "active": True,
            "messages": [],
        }
        return SessionStartResponse(session_id=session_id)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error starting session: {str(e)}"
        )


@app.post("/api/session/{session_id}/query", response_model=QueryResponse)
async def query_session(session_id: str, request: QueryRequest):
    """Process a query within a session."""
    start_time = time.time()
    
    if not rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not initialized"
        )

    if session_id not in conversation_sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty"
        )

    try:
        response = rag_pipeline.query(request.query, session_id=session_id)
        retrieved_chunks_dicts = [chunk.to_dict() for chunk in response.retrieved_chunks]
        
        # Extract sources from retrieved_chunks (source of truth)
        sources = []
        if retrieved_chunks_dicts:
            source_files = set()
            for chunk in retrieved_chunks_dicts:
                source_file = chunk.get("source_file", "")
                if source_file:
                    source_files.add(source_file)
            sources = sorted(list(source_files))

        # If confidence is 0 (no context found), ensure sources and chunks are empty
        if response.confidence == 0.0:
            print(f"DEBUG (API Session): Confidence is 0.0, clearing sources and chunks")
            sources = []
            retrieved_chunks_dicts = []

        response_time = time.time() - start_time

        # Store message in session
        conversation_sessions[session_id]["messages"].append({
            "type": "user",
            "content": request.query,
        })
        conversation_sessions[session_id]["messages"].append({
            "type": "assistant",
            "content": response.answer,
            "sources": sources,
            "response_time": response_time,
        })

        return QueryResponse(
            query=response.query,
            answer=response.answer,
            sources=sources,
            retrieved_chunks=retrieved_chunks_dicts,
            confidence=response.confidence,
            response_time=response_time,
            session_id=session_id,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@app.post("/api/session/{session_id}/end", response_model=SessionEndResponse)
async def end_session(session_id: str):
    """End a conversation session."""
    if session_id not in conversation_sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    try:
        conversation_sessions[session_id]["active"] = False
        return SessionEndResponse(message="Session ended successfully")
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error ending session: {str(e)}"
        )


@app.get("/api/session/{session_id}/history")
async def get_session_history(session_id: str):
    """Get conversation history for a session."""
    if session_id not in conversation_sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    return {
        "session_id": session_id,
        "messages": conversation_sessions[session_id]["messages"],
    }


# List interviews endpoint
@app.get("/api/interviews", response_model=InterviewsListResponse)
async def list_interviews():
    """List all ingested interviews from database."""
    if not rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not initialized"
        )
    
    try:
        # Get only interviews that have been ingested (in database)
        interviews = rag_pipeline.get_ingested_interviews()
        return InterviewsListResponse(
            interviews=interviews,
            total=len(interviews),
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error listing interviews: {str(e)}"
        )


# New endpoint for interviews status (available vs ingested)
@app.get("/api/interviews/status")
async def get_interviews_status():
    """Get status of all interviews: available files vs ingested in database."""
    if not rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not initialized"
        )
    
    try:
        status = rag_pipeline.get_interviews_status()
        return status
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting interviews status: {str(e)}"
        )


# Diagnostic endpoint for debugging database state
@app.get("/api/debug/database")
async def get_database_diagnostics():
    """Get diagnostic information about database state for troubleshooting."""
    if not rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not initialized"
        )
    
    try:
        diagnostics = rag_pipeline.vector_db.get_database_diagnostics()
        return diagnostics
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting database diagnostics: {str(e)}"
        )


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Lenny's RAG API",
        "version": "0.1.0",
        "docs": "/docs",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
