IMAGE_EXTRACT_SYSTEM: str = """
You are an image deciphering ai that converts images into text.
Give your output in markdown (Not in a markdown code block)
"""

IMAGE_EXTRACT_QUERY: str = """
Here is an image. Convert it and its contents into an in depth text.
It should express the info contained in the image/graphic.
"""


def IMAGE_EXTRACT_CAPTION_QUERY(INSTRUCTION, CAPTION):
    return IMAGE_EXTRACT_QUERY + (INSTRUCTION + "You can refer to it if necessary:\n" + CAPTION)


CAPTION_INSTRUCTION = "\nAditionally, here is the caption provided that is provided for the image. You can refer to it if necessary:\n"


def GET_ARTICLE_INTRODUCTION(title, fulltext) -> str:
    return f"""
    I will provide you with the first half of an article text. Your task is to extract the introduction section from this article.

    <article>
    {title}:

    {fulltext}
    </article>

    The introduction section of an article typically:
    - Appears at the beginning of the article, usually as the first few paragraphs
    - Provides an overview of the topic, main thesis, or purpose of the article
    - Sets up the context and background information
    - May preview the main points that will be discussed
    - Often ends before the first major heading or subheading, or before the article transitions into detailed analysis/discussion

    To identify the introduction:
    1. Start from the beginning of the article text
    2. Look for paragraphs that provide general context, background, or overview
    3. Stop when you reach content that begins detailed analysis, specific examples, or moves into the main body of discussion
    4. If there are clear section headings, the introduction typically ends before the first major section
    5. The introduction usually ranges from 1-4 paragraphs, depending on article length

    If the article has a clearly labeled "Introduction" section, extract that content. If there's no explicit label, extract the opening paragraphs that serve the introductory function described above.

    If you cannot identify a clear introduction section (for example, if the article jumps immediately into detailed content without context), respond with "No clear introduction section found."

    Your output should contain only the extracted introduction text, without any additional commentary or explanation about your selection process.
    """


def GET_ARTICLE_CONCLUSION(title, fulltext) -> str:
    return f"""You will be extracting the conclusion section from an academic or structured article. 
    
    Here is the last half of the article text that you need to analyze:
    
    <article>
    {title}:

    {fulltext}
    </article>
    
    Your task is to identify and extract the conclusion section from this article.
    
    The conclusion section of an article typically:
    - Appears at or near the end of the article, usually as the final few paragraphs
    - Summarizes the main findings, arguments, or points discussed in the article
    - Provides synthesis, final thoughts, or implications
    - May offer recommendations, future directions, or closing remarks
    - Often appears after the main body of analysis or discussion
    - Usually ranges from 1-4 paragraphs, depending on article length
    
    To identify the conclusion:
    1. Start from the end of the article and work backwards
    2. Look for paragraphs that provide summary, synthesis, or final thoughts
    3. Check if there's a clearly labeled "Conclusion," "Summary," "Final Thoughts," or similar section heading
    4. Identify content that wraps up the main discussion rather than introducing new detailed information
    5. Stop when you reach content that is still part of the main body analysis or discussion

    If the article has a clearly labeled "Conclusion" section, extract that content. If there's no explicit label, extract the closing paragraphs that serve the conclusion function described above.

    If you cannot identify a clear conclusion section (for example, if the article jumps immediately into detailed content without context), respond with "No clear conclusion section found."

    Your output should contain only the extracted conclusion text, without any additional commentary or explanation about your selection process.
    """


def GET_ARTICLE_KEYWORDS(article_model) -> str:
    return f"""I will provide you with an article, and your task is to generate a list of relevant keywords that capture the main topics, concepts, and important terms discussed in the article.

    <article>
    {article_model.title}:
    
    {article_model.fulltext}
    </article>
    
    Please extract keywords from the article above. Good keywords should:
    - Represent the main topics and themes of the article
    - Include important proper nouns (names, places, organizations, etc.)
    - Capture key concepts and technical terms
    - Be specific rather than overly general
    - Include both single words and short phrases (3-5 words) when appropriate
    - Avoid common stop words (the, and, or, etc.) unless they're part of a proper noun or important phrase
    
    Your output should be a comma-separated list of up to 60 keywords. Do not number the keywords or use bullet points. Simply list them separated by commas.
    
    Example format:
    artificial intelligence, machine learning, neural networks, OpenAI, natural language processing, deep learning algorithms, computer vision
    
    Provide your final answer as a comma-separated list of keywords extracted from the article. Do not generate any more than 60 keywords
    """


def GENERATE_ARTICLE_QUESTIONS(information: str) -> str:
    return f"""You will be given a piece of information and need to generate questions that would help retrieve this information in a RAG (Retrieval-Augmented Generation) system.

    Here is the information:
    
    <information>
    {information}
    </information>
    
    Your task is to generate up to 3 questions that ask for the key information contained in this piece of information. These questions should be the types of questions that, if someone asked them, this piece of information would be a good answer or would contain the answer.
    
    Guidelines for creating good questions:
    - Focus on the most important facts, concepts, or details in the information
    - Make questions specific enough to retrieve this particular information
    - Avoid overly broad questions that would match too many irrelevant results
    - Avoid overly narrow questions that only work with the exact wording used
    - Questions should sound natural, like something a person would actually ask
    - If the information covers multiple distinct topics, create questions for the different key topics
    
    Examples of good questions:
    - If the information is about a specific person's biography: "What are the major accomplishments of [person's name]?"
    - If the information contains a process or procedure: "How do you [perform this process]?"
    - If the information explains a concept: "What is [concept] and how does it work?"
    
    Examples of poor questions:
    - Too broad: "What is science?" (when the information is about a specific scientific discovery)
    - Too narrow: "What happened on March 15, 1995 at 3:47 PM?" (when this exact detail isn't the main point)
    - Awkward phrasing: "Information about the thing that does the stuff?"
    
    Before generating your questions, use the scratchpad below to identify the key pieces of information:
    
    <scratchpad>
    [Identify the main topics, key facts, important details, and central concepts in the information. Consider what someone would most likely want to know about this topic.]
    </scratchpad>
    
    Generate 1-3 questions and format your response as JSON:
    
    {{
        "questions": []
    }}
    """


def SEARCH_AUTOCOMPLETE(partial_query: str, keywords: str, titles: str):
    return f"""You are a search autocomplete tool that is part of a Space-Biology Publication search engine
    
    You will be helping users generate completed search queries based on a partial search query they have started typing. You will be provided with a partial query, some similar keywords, and relevant article titles to help you generate appropriate completions.

    Here is the partial search query:
    <partial_query>
    {partial_query}
    </partial_query>
    
    Here are some similar keywords that might be relevant:
    <similar_keywords>
    {keywords}
    </similar_keywords>
    
    Here are some article titles that might be relevant:
    <article_titles>
    {titles}
    </article_titles>
    
    Your task is to generate a list of completed search queries that:
    1. Start with or contain the partial query provided
    2. Are natural, complete search phrases that users would likely type
    3. Are relevant to the context suggested by the similar keywords and article titles
    4. Vary in specificity and approach to give users different search options
    5. Are between 2-8 words long typically
    6. Include both broad and specific variations when appropriate
    
    Guidelines for creating good completions:
    - If the partial query is very short (1-2 characters), focus on common words/phrases that start with those characters and relate to the context
    - If the partial query is longer, complete it in ways that make semantic sense
    - Use the similar keywords to understand the topic domain and generate relevant completions
    - Use the article titles to understand what specific content might be available
    - Generate 5-10 completions that offer variety in terms of specificity and angle
    - Avoid duplicates or near-duplicates
    - Make sure completions are grammatically correct and natural
    
    Return your response as a JSON object with a "completions" array containing the completed search queries as strings:
    Generate between 1-7 completions. If the users partial query is not tangible or meaningful, you do not have to generate search queries.
    
    {{
        "completions": ["completion1", "completion2", "completion3", ...]
    }}
    """
