from qdrant_client import QdrantClient
from dotenv import load_dotenv
import os
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from openai import OpenAI
import traceback
from metapub import PubMedFetcher, FindIt

load_dotenv()

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    https=False
)

openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def find_article_pdf(pmid):
    fetch = PubMedFetcher()
    try:
        # article = fetch.article_by_pmid(pmid)
        src = FindIt(pmid)
        
        if src.url:
            return src.url
        else:
            return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}"

    except Exception as e:
        print(traceback.format_exc())
        print(f"Error finding {pmid}: {e}")

def get_article_data(article_id: int):
    # get the article data
    response = openai.embeddings.create(
        input = str(article_id),
        model="text-embedding-3-small"
    )
    embeddings = response.data[0].embedding
    try:
        results = client.query_points(
            collection_name="all",
            query=embeddings,
            limit=1,
            query_filter=Filter(
            must=[
                FieldCondition(
                    key="pmid",
                    match=MatchValue(value=article_id)
                )
            ]
            ),
        )

        print(results)
        result = results.points[0].payload
        pmid = int(result.get('pmid')) if result.get('pmid') else article_id
        pdf_url = find_article_pdf(pmid)
        data = {
            "pmid": pmid,
            "title": result.get('title'),
            "journal": result.get('journal'),
            "year": result.get('year'),
            "abstract": result.get('abstract'),
            "url": pdf_url
        }

        return data
    
    except Exception as err:
        print(traceback.format_exc())
        return {}