import json

from agents import Agent, Runner, function_tool, SQLiteSession
from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.responses import ResponseTextDeltaEvent
from pydantic import BaseModel
import traceback
import os

from prompts import SEARCH_AUTOCOMPLETE

load_dotenv()

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    https=False
)

llm = ChatOpenAI(openai_api_key=os.getenv("OPENAI_API_KEY"), model="gpt-5-nano")

openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def get_keywords(embeddings: list[float]):
    search_result = client.query_points(
        collection_name="keywords",
        query=embeddings,
        limit=30
    )

    out = ""

    for result in search_result.points:
        out += result.payload["text"]
        out += ",\n"

    return out


def get_titles(embeddings: list[float]):
    search_result = client.query_points(
        collection_name="title",
        query=embeddings,
        limit=10
    )

    out = ""

    for result in search_result.points:
        out += result.payload["text"]
        out += ",\n"

    return out


def autocomplete(partial_query: str) -> list[str]:
    try:
        response = openai.embeddings.create(
            input=str(partial_query),
            model="text-embedding-3-small"
        )
        embeddings = response.data[0].embedding

        prompt = SEARCH_AUTOCOMPLETE(partial_query, get_keywords(embeddings), get_titles(embeddings))
        response_json = json.loads(llm.invoke(prompt).content)

        queries = response_json["completions"]

        return queries
    except:
        print(traceback.format_exc())
        return []
