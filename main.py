import os
from typing import Annotated, Dict, List

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import SecretStr
from pymongo import MongoClient
from typing_extensions import TypedDict
from voyageai.client import Client as voyageai_Client

def init_mongodb():
    """
    Initiate mongoDb client and collection
    returns:
        tuple:MongoDB client, vector search collection, full documents collection.
    """
    mongo_uri = os.getenv("MONGO_URI")
    if not mongo_uri:
        raise ValueError("MONGO_URI environment variable is not set")

    mongodb_client = MongoClient(mongo_uri)

    DB_NAME = "ai_agents"
    vs_collection = mongodb_client[DB_NAME]["chunked_docs"]
    full_collection = mongodb_client[DB_NAME]["full_docs"]

    return mongodb_client, vs_collection, full_collection


def generate_embedding(text: str) -> List[float]:
    """
    generate embedding from a piece of text.
    Args:
        text(str): The text to embed.
        embedding_model (voyage-3-lite): The embedding model.

    Returns:
        List[float]: the embedding of text
    """
    voyage_key = os.getenv("VOYAGE_API_KEY")
    if not voyage_key:
        raise ValueError("VOYAGE_API_KEY environment variable is not set")

    embedding_model = voyageai_Client(api_key=voyage_key)
    embedding = embedding_model.embed(
        texts=[text], model="voyage-3-lite", input_type="query"
    ).embeddings[0]

    return [float(value) for value in embedding]


@tool
def get_information_for_question_answering(user_query: str) -> str:
    """
    Retrieve relevant documents for a user query using vector search.
    args:
        user_query(str): The user's query.
    returns:
        str: The retrieved documents as a string.
    """
    query_embedding = generate_embedding(user_query)
    vs_collection = init_mongodb()[1]

    pipeline = [
        {
            # Use vector search to find similar documents
            "$vectorSearch": {
                "index": "vector_index",  # Name of the vector index
                "path": "embedding",  # Field containing the embeddings
                "queryVector": query_embedding,  # The query embedding to compare against
                "numCandidates": 150,  # Consider 150 candidates (wider search)
                "limit": 5,  # Return only top 5 matches
            }
        },
        {
            # Project only the fields we need
            "$project": {
                "_id": 0,  # Exclude document ID
                "body": 1,  # Include the document body
                "score": {"$meta": "vectorSearchScore"},  # Include the similarity score
            }
        },
    ]

    results = vs_collection.aggregate(pipeline)
    context = "\n\n".join(doc.get("body", "") for doc in results)

    return context


@tool
def get_page_content_for_summarization(user_query: str) -> str:
    """
    Retrieve the content of a documentation page for summarization.

    Args:
        user_query (str): The user's query (title of the documentation page).

    Returns:
        str: The content of the documentation page.
    """
    full_collection = init_mongodb()[2]

    query = {"title": user_query}
    projection = {"_id": 0, "body": 1}
    document = full_collection.find_one(query, projection)

    if document:
        return document["body"]
    else:
        return "Document not found"

# Define the graph state type with messages that can accumulate
class GraphState(TypedDict):
    messages: Annotated[list, add_messages]


def main():
    """
    Main function to initialize and execute the graph.
    """
    # Initialize MongoDB connections
    mongodb_client, vs_collection, full_collection = init_mongodb()

    # Initialize the ChatOpenAI model with API key
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set")


    tools = [
        get_information_for_question_answering,
        get_page_content_for_summarization,
    ]
    llm = ChatOpenAI(api_key=SecretStr(openai_api_key), temperature=0, model="gpt-4o")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI assistant."
                " You are provided with tools to answer questions and summarize technical documentation related to MongoDB."
                " Think step-by-step and use these tools to get the information required to answer the user query."
                " Do not re-run tools unless absolutely necessary."
                " If you are not able to get enough information using the tools, reply with I DON'T KNOW."
                " You have access to the following tools: {tool_names}.",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
    bind_tools = llm.bind_tools(tools)

    llm_with_tools = prompt | bind_tools
    response = llm_with_tools.invoke(
        {"messages": ["What are some best practices for data backups in MongoDB?"]}
    )
    tool_call_check = response.tool_calls if isinstance(response, AIMessage) else []
    print("Tool call check:")
    print(tool_call_check)

# Execute main function when script is run directly
if __name__ == "__main__":
    main()
