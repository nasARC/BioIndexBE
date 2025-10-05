import os
import traceback

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import json

from prompts import GET_ARTICLE_INTRODUCTION, GET_ARTICLE_CONCLUSION, GET_ARTICLE_KEYWORDS

load_dotenv()

llm = ChatOpenAI(openai_api_key=os.getenv("OPENAI_API_KEY"), model="gpt-5-nano", temperature=0.2)


class Image(BaseModel):
    filename: str
    caption: str


class ArticleModel(BaseModel):
    pmid: int
    title: str
    journal: str
    year: int
    abstract: str
    introduction: str | None = None
    conclusion: str | None = None
    fulltext: str | None = None
    images: list[Image] = []
    keywords: list[str] = []


def make_json(article_model: ArticleModel) -> str:
    article_json = article_model.model_dump_json(indent=4)
    # print(article_json)
    return article_json


def make_model(raw_data: dict) -> ArticleModel:
    article = ArticleModel(
        pmid=int(raw_data.get("pmid", 0)),
        title=str(raw_data.get("title", "")),
        journal=str(raw_data.get("journal", "")),
        year=int(raw_data.get("year", 0)),
        abstract=str(raw_data.get("abstract", "")),
        introduction=raw_data.get("introduction"),
        conclusion=raw_data.get("conclusion"),
        fulltext=raw_data.get("full_text"),
        images=raw_data.get("images", []),
        keywords=raw_data.get("keywords", [])
    )
    return article


def read_from_json_file(file_name: str) -> ArticleModel:
    with open(file_name, "r") as f:
        raw_article = json.load(f)[0]
        return make_model(raw_article)


def write_to_json_file(file_name: str, article_model: ArticleModel):
    with open(file_name, "wx") as f:
        f.write(make_json(article_model))


def generate_missing_fields(article_model: ArticleModel):
    try:
        half_size = int(len(article_model.fulltext) / 2)

        if article_model.introduction is None or article_model.introduction == "":
            # out = llm.invoke(GET_ARTICLE_INTRODUCTION(article_model.title, article_model.fulltext[:half_size]))
            # article_model.introduction = out.content
            pass

        if article_model.conclusion is None or article_model.conclusion == "":
            # out = llm.invoke(GET_ARTICLE_CONCLUSION(article_model.title, article_model.fulltext[-half_size:]))
            # article_model.conclusion = out.content
            pass

        if len(article_model.keywords) == 0:
            out = llm.invoke(GET_ARTICLE_KEYWORDS(article_model))
            keywords = out.content.split(",")
            article_model.keywords.extend(keywords)
    except Exception as e:
        print(traceback.format_exc())
