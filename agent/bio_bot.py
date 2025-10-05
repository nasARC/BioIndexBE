from agents import Agent, Runner, function_tool, SQLiteSession
from qdrant_client import QdrantClient
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.responses import ResponseTextDeltaEvent
from pydantic import BaseModel
import traceback
import os
from pprint import pprint

class StreamedOutput(BaseModel):
    type: str
    payload: str
    

load_dotenv()

openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    https=False
)

@function_tool
def bio_search(search: str) -> str:
    data = ""
    num = 0
    response = openai.embeddings.create(
        input = search,
        model="text-embedding-3-small"
    )
    embeddings = response.data[0].embedding
    try:
        search_results = client.query_points(
            collection_name="all",
            query=embeddings,
            limit=5, #update
        )
        for embed in search_results.points:
            num += 1
            data += f"\n\n Search Result {num}: \n"
            embed.payload.pop("fulltext")
            # Limit abstract to 2000 characters
            if "abstract" in embed.payload and embed.payload["abstract"] and len(embed.payload["abstract"]) > 1000:
                embed.payload["abstract"] = embed.payload["abstract"][:1000] + "..."
            if "introduction" in embed.payload and embed.payload["introduction"] and len(embed.payload["introduction"]) > 1000:
                embed.payload["introduction"] = embed.payload["introduction"][:1000] + "..."
            if "conclusion" in embed.payload and embed.payload["conclusion"] and len(embed.payload["introduction"]) > 1000:
                embed.payload["conclusion"] = embed.payload["conclusion"][:1000] + "..."
            data += str(embed.payload)
            print(data)

        return data

    except Exception as err:
        print(traceback.format_exc())


def create_sessions(name: str):
    session = SQLiteSession(name, "conversations.db")
    return session

bio_agent = Agent(name="Assistant", instructions="""You are an intelligent assistant designed to help users explore NASA’s bioscience research.
When a user asks a question related to space biology, NASA experiments, or life sciences in space, use the bio_search(search: str) function to find the most relevant publications.

The bio_search tool retrieves summaries and metadata from NASA’s bioscience article collection.
If the user is asking a biological question, you can pass the user’s query text (or a refined version of it) into the search parameter.

If it is a generic message, you are not required to call the tool.

If you have called the tool, analyze the search results to summarize key findings, highlight relationships (e.g., missions, species, effects), and provide insights in a clear, human-readable response.

Example behavior:

If the user asks: “How does microgravity affect human bone density?” → call bio_search("microgravity effect on human bone density") and summarize the retrieved findings.

If the user asks: “Hi, how are you?” → You do not need to call the tool, and you can reply normally.

If the user asks: “What plant biology studies were done on the ISS?” → call bio_search("plant biology experiments on ISS").

Always present results in this structure:
Summary: [AI-written synthesis of results]
Relevant Studies: [List key findings or experiment names]
Potential Insights: [AI-generated observations or implications for Moon/Mars missions]
Citations: [If available, provide the user with the sources/citations you used to formulate your answer]""", tools=[bio_search], model="gpt-5")
 
async def main(prompt, session):
    result = Runner.run_streamed(
        bio_agent,
        input=prompt,
        session=session
    )

    async for event in result.stream_events():
        if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
            raw_response = StreamedOutput(type="message", payload=event.data.delta)
            yield raw_response
        
        elif event.type == "run_item_stream_event":
            if event.item.type == "tool_call_item":
                tool_call = StreamedOutput(type="tool_call", payload="Conducting deeeep research...")
                yield tool_call

    
