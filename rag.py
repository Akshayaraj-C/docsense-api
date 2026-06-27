from dotenv import load_dotenv
import os

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

# Function to set up the RAG system
def setup_rag_system():
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is missing!")

    # Load the document
    loader = TextLoader('data/my_document.txt')
    documents = loader.load()

    # Split the document into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    document_chunks = splitter.split_documents(documents)

    # Initialize embeddings with Google API key
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=google_api_key)

    # Create FAISS vector store from document chunks and embeddings
    vector_store = FAISS.from_documents(document_chunks, embeddings)

    # Return the retriever for document retrieval with specified search_type
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )
    return retriever

# Function to get the response from the RAG system
async def get_rag_response(query: str):
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is missing!")

    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=google_api_key)
    retriever = setup_rag_system()

    # Retrieve the relevant documents using 'invoke' method
    retrieved_docs = retriever.invoke(query)

    # Prepare the input for the LLM
    context = "\n".join([doc.page_content for doc in retrieved_docs])
    prompt = f"Use the following information to answer the question:\n\n{context}\n\nQuestion: {query}"

    # Generate the final response using Gemini
    response = await llm.ainvoke(prompt)
    return response.content

