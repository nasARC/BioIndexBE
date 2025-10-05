import os
import time

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, models

load_dotenv()


qd_client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)


def create_qd_collection(collection_name):
    # qd_client.delete_collection(collection_name=collection_name)

    qd_client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE),
    )

    print("Successfully created collection: " + collection_name)


def create_all_collections():
    collections = [
        "pmid",
        "title",
        "abstract",
        "introduction",
        "conclusion",
        "fulltext",
        "keywords",
        "paragraphs",
        "questions",

        "optimised", # abstract, paragraphs, intro, outro, keywords, questions (not pmid, title, fulltext)
        "all"  # all points collections
    ]

    for collection in collections:
        try:
            create_qd_collection(collection)
        except:
            pass

def main():
    # create_all_collections()
    # return
    collection_name = input("Enter collection name: ")

    create_qd_collection(collection_name)


if __name__ == "__main__":
    main()
