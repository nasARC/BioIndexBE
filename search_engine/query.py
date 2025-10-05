"""
Query the closest articles using Qdrant client.

Return:
-URL
-Name
-Title
-Date
-Description
-Icon
"""

from qdrant_client import QdrantClient
from dotenv import load_dotenv
from pydantic import BaseModel
import os
from openai import OpenAI
import traceback

load_dotenv()

class SearchResponse(BaseModel):
    url: str
    name: str
    title: str
    date: int # more like year
    description: str

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    https=False
)
openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
def query_articles(search_term: str, page_num: int, filter: str) -> list[SearchResponse]:
    # Query for 12 articles
    #title, abstract, conclusion
    
    search_vector = openai.embeddings.create(input=search_term, model="text-embedding-3-small")
    embeddings = search_vector.data[0].embedding

    collection_name = "all"
    if filter == "abstract":
        collection_name = "abstract"
    # elif filter == "conclusion":
    #     collection_name = "conclusion"

    articles = []

    try:
        search_result = client.query_points(
            collection_name=collection_name,
            query=embeddings,
            limit=12,
            offset=12*page_num)

        
        for result in search_result.points:
            print(result)
            article = SearchResponse(
                url="/article?id="+str(result.payload.get("pmid")),
                title=result.payload.get("title"),
                name=result.payload.get("title"),
                date=result.payload.get("year"),
                description=result.payload.get("abstract")
            )
            articles.append(article)

    except Exception as err:
        print(traceback.format_exc())

    return articles