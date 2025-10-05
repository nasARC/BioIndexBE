import os
from pprint import pprint



from models.article_model import ArticleModel, read_from_json_file
from embedding.embed_article import embed_article_safe


def get_subdirectories(path: str) -> list[str]:
    return [
        name for name in os.listdir(path)
        if os.path.isdir(os.path.join(path, name))
    ]


def embed():
    article_pmid = "20034665"

    count = 0

    for article in get_subdirectories("../data"):
        count += 1

        embed_article_safe(read_from_json_file(f"../data/{article}/article_data.json"))

        print(f"=== just embedded article: {count}")

        if (count >= 10):
            return


# embed()

# embed_article_safe(read_from_json_file("../data/20034665/article_data.json"))
# embed_article_safe(read_from_json_file("../data/20140519/article_data.json"))
# embed_article_safe(read_from_json_file("../data/20155736/article_data.json"))
# embed_article_safe(read_from_json_file("../data/20647369/article_data.json"))
# embed_article_safe(read_from_json_file("../data/20034665/article_data.json"))
