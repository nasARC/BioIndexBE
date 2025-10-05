"""
Main Agent:
POST /sessions/create

POST /chat
Parameters: message, session_id

Sidebar Agent:
POST /sidebar_session/create
Paramters: article_id

POST /sidebar/chat
Parameters: message, session_id

POST /search
Parameters: search_term

Title, Abstract, Conclusion

summarize + find papers

"""
import os
import traceback
from pprint import pprint

from dotenv import load_dotenv
from fastapi import FastAPI
import string
import random

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, MatchValue, FieldCondition

from agent.bio_bot import main, create_sessions
from agent.sidebar_bot import sidebar, create_sidebar_session
from fastapi.responses import StreamingResponse
from typing import AsyncGenerator

from embedding.embed_article import embed_article_safe
from embedding.embedding_test import get_subdirectories
from embedding.embedding_utils import check_pmid_exits
from models.article_model import read_from_json_file, make_model
from search_engine.query import SearchResponse, query_articles
from search_engine.summary import erenzeytun
from pydantic import BaseModel
from autofill.autofill import autocomplete
from starlette.middleware.cors import CORSMiddleware
from search_engine.article import get_article_data

load_dotenv()

def id_generator(size=6, chars=string.ascii_uppercase + string.digits):
    return ''.join(random.choice(chars) for _ in range(size))

app = FastAPI(root_path="/api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sessions = {}
sidebar_sessions = {}

autofill_cache: dict[str, list[str]] = {}


@app.get("/script/first200")
def first200():
    count = 0

    for article in get_subdirectories("data"):
        count += 1

        embed_article_safe(read_from_json_file(f"data/{article}/article_data.json"))

        print(f"=== just embedded article: {count}")

        if 200 < count:
            return
        # if (count >= 10):
        #     return


@app.get("/script/last200")
def last200():
    count = 0

    for article in get_subdirectories("data"):
        count += 1

        while (200 > count):
            continue

        embed_article_safe(read_from_json_file(f"data/{article}/article_data.json"))

        print(f"=== just embedded article: {count}")

        # if (count >= 10):
        #     return


@app.get("/script/missing")
def missing():
    count = 0

    for article in get_subdirectories("data"):
        count += 1

        status = check_pmid_exits(article)

        print(f"status for article {article}: {status}")

        if status == article:
            print(f"article {article} exists")
            continue
        print(f"article {article} doesn't exist")

        # embed_article_safe(read_from_json_file(f"data/{article}/article_data.json"))

        print(f"=== just embedded article: {count}")


@app.post("/sessions/create", operation_id="create_session")
def create_session() -> str:
    id = id_generator()
    session = create_sessions(id)
    sessions[id] = session
    return id


@app.post("/chat", operation_id="chat")
async def chat(message: str, session_id: str) -> StreamingResponse:
    session = sessions.get(session_id)
    print(session)

    async def event_stream() -> AsyncGenerator:
        async for event in main(message, session):
            yield event.json() + "\n"

    return StreamingResponse(event_stream())


@app.post("/sidebar_session/create", operation_id="sidebar_session")
def sidebar_session() -> str:
    id = id_generator()
    session = create_sidebar_session(id)
    sidebar_sessions[id] = session
    return id


@app.post("/sidebar/chat", operation_id="sidebar_chat")
def sidebar_chat(message: str, session_id: str, article_id: int) -> StreamingResponse:
    session = sidebar_sessions.get(session_id)

    async def event_stream() -> AsyncGenerator:
        async for event in sidebar(message, session, article_id):
            yield event.json() + "\n"

    return StreamingResponse(event_stream())


@app.post("/search", operation_id="search")
def search(search_term: str, page_num: int, filter: str) -> list[SearchResponse]:
    try:
        articles = query_articles(search_term, page_num, filter)
        # return articles
        return articles
    except:
        print(traceback.format_exc())
        return []


@app.post("/summary", operation_id="summary")
async def summary(prompt: str) -> str:
    try:
        result = await erenzeytun(prompt)
        return result
    except:
        print(traceback.format_exc())
        return "Mars is a cold planet."


@app.post("/autofill", operation_id="autofill")
def autofill(query: str) -> list[str]:
    if query in autofill_cache:
        return autofill_cache[query]
    else:
        answers = autocomplete(query)
        autofill_cache[query] = answers
        return answers


@app.get('/article', operation_id="/article")
def article(article_id: int) -> dict | None:
    data = get_article_data(article_id)

    if not data:
        return {}

    return data


