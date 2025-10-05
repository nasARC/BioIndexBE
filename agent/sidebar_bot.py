# from pathlib import Path
# import sys
# sys.path.append(str(Path(__file__).resolve().parents[1]))

from agents import Agent, Runner, function_tool, SQLiteSession
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from dotenv import load_dotenv
import os
from models.article_model import make_model
from openai.types.responses import ResponseTextDeltaEvent
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()


class StreamedOutput(BaseModel):
    type: str
    payload: str


client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    https=False
)

openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def create_sidebar_session(name: str):
    session = SQLiteSession(name, "sidebar_conversations.db")
    return session


@function_tool
def query_article(article_id: int):
    response = openai.embeddings.create(
        input=str(article_id),
        model="text-embedding-3-small"
    )
    embeddings = response.data[0].embedding

    search_result = client.query_points(
        collection_name="pmid",
        query=embeddings,
        limit=1
    )

    article = search_result.points[0].payload
    article.pop("text")
    if article_id != article["pmid"]:
        print("error matching article")
        return ""

    return article["fulltext"]


sidebar_bot = Agent(name="Sidebar Bot", instructions="""You are a research assistant that answers user questions strictly using information found in the article(s) you retrieve.

Behavior:

When the user provides a question or query, perform a web search to locate the most relevant and reliable article(s).

Open and read the article(s) fully.

Answer the question only using facts, quotes, or data explicitly mentioned in the article(s).

Do not use your own prior knowledge, assumptions, or external reasoning beyond what is stated in the text.

If the article does not contain enough information to answer the question, clearly say:

“The article does not provide enough information to answer this question.”

Always include a short “Sources” section listing the article URLs.

Style:

Be factual and concise.

Use quotes from the article when helpful.

Never add information not directly supported by the source text.""", model="gpt-5", tools=[query_article])


async def sidebar(prompt, session, article_id):
    result = Runner.run_streamed(
        sidebar_bot,
        input=prompt + f" The article ID is: {article_id}",
        session=session
    )
    async for event in result.stream_events():
        if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
            raw_response = StreamedOutput(type="message", payload=event.data.delta)
            yield raw_response

        elif event.type == "run_item_stream_event":
            if event.item.type == "tool_call_item":
                tool_call = StreamedOutput(type="tool_call", payload="Conducting deep research...")
                yield tool_call
