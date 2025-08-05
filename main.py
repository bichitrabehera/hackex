from fastapi import FastAPI, HTTPException, Header, Request
from pydantic import BaseModel
from typing import List
from vector import create_retriever_from_url
from llm_chain import answer_question
import os
import time
from dotenv import load_dotenv

# ✅ Add missing imports
import asyncio
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

# Load environment variables
load_dotenv()

app = FastAPI(title="HackRx LLM API", root_path="/api/v1")
API_KEY = os.getenv("API_KEY")

class QueryRequest(BaseModel):
    documents: str
    questions: List[str]

class QueryResponse(BaseModel):
    answers: List[str]

# ✅ Cached retriever (avoids recomputation for same doc URL)
@lru_cache(maxsize=128)
def cached_create_retriever(url: str):
    return create_retriever_from_url(url)

@app.post("/hackrx/run", response_model=QueryResponse)
async def run_query(request: Request, payload: QueryRequest, authorization: str = Header(None)):
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    if len(payload.questions) > 10:
        raise HTTPException(status_code=400, detail="Max 10 questions allowed.")

    start = time.time()

    # ✅ Create retriever from cached function
    try:
        t0 = time.time()
        retriever = cached_create_retriever(payload.documents)
        print(f"Retriever creation time: {time.time() - t0:.2f} seconds")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # ✅ Answer questions in parallel using ThreadPoolExecutor
    try:
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor() as pool:
            tasks = [loop.run_in_executor(pool, answer_question, q, retriever) for q in payload.questions]
            answers = await asyncio.gather(*tasks)
    except Exception as e:
        answers = [f"Error answering questions: {str(e)}"]

    print(f"Total processing time: {time.time() - start:.2f} seconds")
    return {"answers": answers}
