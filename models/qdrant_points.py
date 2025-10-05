from pydantic import BaseModel
from qdrant_client.http.models import PointStruct

from embedding.embedding_utils import upload_qdrant_points_retry


class QdrantPoints(BaseModel):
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
    pmid_points: list[PointStruct] = []
    title_points: list[PointStruct] = []
    abstract_points: list[PointStruct] = []
    introduction_points: list[PointStruct] = []
    conclusion_points: list[PointStruct] = []
    fulltext_points: list[PointStruct] = []
    keywords_points: list[PointStruct] = []

    paragraphs_points: list[PointStruct] = []
    questions_points: list[PointStruct] = []

    all_points: list[PointStruct] = []


unoptimised = ["pmid", "title", "fulltext"]


def _upload_points_dual_collections(collection_name: str, points: list[PointStruct]):
    upload_qdrant_points_retry(collection_name, points)
    upload_qdrant_points_retry("all", points)

    if collection_name not in unoptimised:
        upload_qdrant_points_retry("optimised", points)


def upload_points(qdrant_points: QdrantPoints):
    _upload_points_dual_collections("pmid", qdrant_points.pmid_points)
    _upload_points_dual_collections("title", qdrant_points.title_points)
    _upload_points_dual_collections("abstract", qdrant_points.abstract_points)
    _upload_points_dual_collections("introduction", qdrant_points.introduction_points)
    _upload_points_dual_collections("conclusion", qdrant_points.conclusion_points)
    _upload_points_dual_collections("fulltext", qdrant_points.fulltext_points)
    _upload_points_dual_collections("keywords", qdrant_points.keywords_points)

    _upload_points_dual_collections("paragraphs", qdrant_points.paragraphs_points)
    _upload_points_dual_collections("questions", qdrant_points.questions_points)
