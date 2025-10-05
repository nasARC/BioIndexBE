import json
import os
import traceback
from pprint import pprint

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from embedding.embedding_utils import create_qdrant_point_article
from models.article_model import ArticleModel, generate_missing_fields
from models.qdrant_points import QdrantPoints, upload_points
from prompts import GENERATE_ARTICLE_QUESTIONS
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

chat_openai = ChatOpenAI(openai_api_key=os.getenv("OPENAI_API_KEY"), model_name="gpt-5-mini", temperature=0.2)

text_splitter = RecursiveCharacterTextSplitter(
    # Set a really small chunk size, just to show.
    chunk_size=2000,
    chunk_overlap=300,
    length_function=len,
    is_separator_regex=False,
)


def _embed_article(article_model: ArticleModel):
    """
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

            "article"  # all points collections
        ]
        """

    print(f"generating missing fields for {article_model.pmid}")

    generate_missing_fields(article_model)

    # pprint(article_model)

    print(f"generating embeddings for {article_model.pmid}")

    qdrant_points = QdrantPoints()

    qdrant_points.pmid_points.append(create_qdrant_point_article("pmid", str(article_model.pmid), article_model))
    qdrant_points.title_points.append(create_qdrant_point_article("title", article_model.title, article_model))

    qdrant_points.abstract_points.append(create_qdrant_point_article("abstract", article_model.abstract, article_model))


    # qdrant_points.fulltext_points.append(create_qdrant_point_article("fulltext", article_model.fulltext, article_model))

    for keyword in article_model.keywords:
        qdrant_points.keywords_points.append(create_qdrant_point_article("keywords", keyword, article_model))

    print(f"generating questions for {article_model.pmid}")

    questions: list[str] = []
    try:
        questions.extend(
            json.loads(chat_openai.invoke(GENERATE_ARTICLE_QUESTIONS(article_model.abstract)).content)["questions"])
    except:
        pass

    try:
        if article_model.introduction is not None and article_model.introduction != "":
            qdrant_points.introduction_points.append(
                create_qdrant_point_article("introduction", article_model.introduction, article_model))

            questions.extend(
                json.loads(chat_openai.invoke(GENERATE_ARTICLE_QUESTIONS(article_model.introduction)).content)["questions"])
    except:
        pass

    try:
        if article_model.conclusion is not None and article_model.conclusion != "":
            questions.extend(
                json.loads(chat_openai.invoke(GENERATE_ARTICLE_QUESTIONS(article_model.conclusion)).content)["questions"])

            qdrant_points.conclusion_points.append(
                create_qdrant_point_article("conclusion", article_model.conclusion, article_model))
    except:
        pass

    for q in questions:
        qdrant_points.questions_points.append(create_qdrant_point_article("questions", q, article_model))

    print(f"splitting texts for {article_model.pmid}")

    texts = text_splitter.split_text(article_model.fulltext)

    for text in texts:
        qdrant_points.paragraphs_points.append(create_qdrant_point_article("paragraphs", text, article_model))


    print(f"uploading points for {article_model.pmid}")

    upload_points(qdrant_points)

    print(f"completed {article_model.pmid}")


def embed_article_safe(article_model: ArticleModel):
    """with error handling"""
    try:
        _embed_article(article_model)
    except:
        print(traceback.format_exc())
