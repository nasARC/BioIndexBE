"""
Make a broad summary of the search term using some of the articles

Parameters:
- First 3 articles' abstract, introduction, conclusion
- Keep it short and cite the sources effectively
"""
from agents import Agent, Runner, function_tool
from qdrant_client import QdrantClient
from dotenv import load_dotenv
from openai import OpenAI
import os
import traceback
from models.article_model import make_model

load_dotenv()

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    https=False
)
openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


@function_tool
def query_articles(search_term: str):
    response = openai.embeddings.create(
        input=search_term,
        model="text-embedding-3-small"
    )
    embeddings = response.data[0].embedding

    try:
        search_results = client.query_points(
            collection_name="all",
            query=embeddings,
            limit=3,
        )

        articles = []
        for result in search_results.points:
            result.payload.pop("text")
            article = make_model(result.payload)
            articles.append(article)

        return articles

    except Exception as err:
        print(traceback.format_exc())


@function_tool
def read_paragraphs(detailed_search: str):
    response = openai.embeddings.create(
        input=detailed_search,
        model="text-embedding-3-small"
    )
    embeddings = response.data[0].embedding

    try:
        search_results = client.query_points(
            collection_name="paragraphs",
            query=embeddings,
            limit=5,
        )

        paragraphs = []
        for result in search_results.points:
            paragraph = result.payload["text"]
            paragraphs.append(paragraph)

        return f"List of most accurate paragraphs: {paragraphs}"

    except:
        print(traceback.format_exc())


@function_tool
def generate_citations(url: str):
    """Generate a citation for a given URL in Markdown italic format."""
    return (f"(*{url}*)")


summary_agent = Agent(name="Summary Bot",
                      instructions=
                      "You are an academic summarization assistant. "
                      "Given a search term, retrieve the first three most relevant articles using the `query_articles` tool. "
                      "For each article, read its abstract, introduction, and conclusion. "
                      "Write a concise, coherent paragraph that broadly summarizes the main findings and themes across all three articles. "
                      "Use formal and neutral academic language. "
                      "Integrate citations naturally by calling `generate_citations(url)` after referencing each article. "
                      "At the end of the summary, include all citation URLs in parentheses using Markdown italics. "
                      "Keep the final output brief (80-120 words maximum). "
                      "Avoid bullet points or lists - use continuous prose.",
                      tools=[query_articles, read_paragraphs, generate_citations]
                      )


async def erenzeytun(prompt):
    result = await Runner.run(summary_agent, prompt)

    return result.final_output
