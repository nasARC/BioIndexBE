import base64
import io
import os
import traceback
import uuid
from contextlib import suppress

import anthropic
import openai
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, Filter, FieldCondition, MatchValue
from openai import OpenAI


#from config.constants import jpeg_media_type, png_media_type
from models.article_model import ArticleModel
from prompts import IMAGE_EXTRACT_CAPTION_QUERY, IMAGE_EXTRACT_QUERY, IMAGE_EXTRACT_SYSTEM

load_dotenv()

jpeg_media_type = "image/jpeg"
png_media_type = "image/png"

chat_openai = ChatOpenAI(openai_api_key=os.getenv("OPENAI_API_KEY"), model_name="gpt-4o-mini", temperature=0.2)
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

qd_client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)


def create_qdrant_point(text: str, payload) -> PointStruct:
    response = openai.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )

    embeddings = response.data[0].embedding
    return PointStruct(
        id=str(uuid.uuid4()),
        vector=embeddings,
        payload=payload
    )


def create_qdrant_point_article(point_type: str, text: str, article_model: ArticleModel):

    article_payload = article_model.model_dump()
    article_payload["point_type"] = point_type
    article_payload["text"] = text

    try:
        return create_qdrant_point(text, article_payload)
    except:
        # return create_qdrant_point(text, article_payload)
        pass


def _upload_qdrant_points(collection_name: str, points: list[PointStruct]):
    operation_info = qd_client.upsert(
        collection_name=collection_name,
        wait=True,
        points=points
    )


def upload_qdrant_points_retry(collection_name: str, points: list[PointStruct]):
    if len(points) == 0:
        return

    try:
        _upload_qdrant_points(collection_name, points)
    except:
        try:
            # _upload_qdrant_points(collection_name, points)
            pass
        except:
            print(traceback.format_exc())
            print("ikinci defa failledi sağlık olsun")

def _textualise_image(path: str, instruction: str, caption: str | None = ""):
    """
    Do not call on its own

    :param path:
    :param instruction:
    :param caption:
    :return:
    """
    print("\n\n\nattempting to textualise image: " + path)

    if caption is None:
        caption = ""

    prompt = IMAGE_EXTRACT_CAPTION_QUERY(instruction, caption) if len(
        caption) > 0 else IMAGE_EXTRACT_QUERY

    with open(path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")
    try:
        if path.endswith(".jpg"):

            out = get_image_description(prompt, jpeg_media_type, image_data)
        elif path.endswith(".png"):

            out = get_image_description(prompt, png_media_type, image_data)
        elif path.endswith(".svg"):

            # output = io.BytesIO()
            # cairosvg.svg2png(url=path, write_to=output)

            # image_data = base64.b64encode(output.getvalue()).decode("utf-8")

            # out = get_image_description(prompt, png_media_type, image_data)
            out = ""

            output.close()
        else:
            # raise Exception(f"error textualising {path}, invalid image type")
            out = "Image description not available"
    except Exception as e:
        print(traceback.format_exc())
        out = "Image description not available"

    print("textualised image: " + path)
    print(out)

    return out


def get_image_description(prompt: str, media_type: str, image_data: str):
    """
    You may call this on its own

    :param prompt:
    :param media_type:
    :param image_data:
    :return:
    """
    message = anthropic_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        temperature=0.1,
        system=IMAGE_EXTRACT_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data,
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ],
            }
        ]
    )

    return message.content[0].text


def check_pmid_exits(pmid: str) -> str:
    try:
        response = openai.embeddings.create(
            input=str(pmid),
            model="text-embedding-3-small"
        )
        embeddings = response.data[0].embedding

        search_result = qd_client.query_points(
            collection_name="pmid",
            query_vector=embeddings,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="pmid",
                        match=MatchValue(value=pmid)
                    )
                ]
            ),
            limit=1
        )

        return search_result.points[0].payload["pmid"]
    except:
        return "false"