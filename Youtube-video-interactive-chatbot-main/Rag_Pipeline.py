import os
import re
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from pytube import YouTube  # ✅ Added fallback import
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFaceHub


# -----------------------------
# 🧠 Load Environment Variables
# -----------------------------
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not hf_token:
    raise ValueError("❌ HUGGINGFACEHUB_API_TOKEN not found. Please add it to your .env file.")

print("✅ Hugging Face token loaded successfully from .env")


# -----------------------------
# 🧩 Helper Function: Transcript Fetcher
# -----------------------------
def fetch_transcript(video_url: str) -> str:
    """Fetch transcript from YouTube, with fallback to pytube captions."""
    # Extract video ID
    video_id_match = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", video_url)
    if not video_id_match:
        raise ValueError("❌ Invalid YouTube link.")
    video_id = video_id_match.group(1)
    print(f"🔗 Video ID extracted: {video_id}")

    # Try YouTubeTranscriptApi first
    try:
        print("🔍 Trying YouTubeTranscriptApi...")
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en", "en-US", "en-GB"])
        transcript = " ".join(chunk["text"] for chunk in transcript_list)
        if transcript.strip():
            print("✅ Transcript successfully fetched via YouTubeTranscriptApi.")
            return transcript
    except (TranscriptsDisabled, NoTranscriptFound):
        print("⚠️ Captions disabled or not found. Trying pytube fallback...")
    except Exception as e:
        print(f"⚠️ YouTubeTranscriptApi error: {e}")

    # Fallback to pytube captions
    try:
        print("🎬 Trying pytube auto-captions...")
        yt = YouTube(video_url)
        captions = yt.captions.get_by_language_code("en") or yt.captions.get_by_language_code("a.en")
        if captions:
            caption_text = captions.generate_srt_captions()
            transcript = " ".join(line for line in caption_text.splitlines() if not re.match(r"^\d+$|\d+:\d+:\d+", line))
            print("✅ Transcript fetched successfully using pytube.")
            return transcript
        else:
            print("⚠️ No captions found in pytube either.")
    except Exception as e:
        print(f"❌ pytube failed: {e}")

    print("🚫 No transcript available for this video.")
    return ""


# -----------------------------
# 🧠 Step 1: Get User Input
# -----------------------------
video_link = input("🎥 Enter YouTube video link: ").strip()
question = input("❓ Enter your question: ").strip()

# -----------------------------
# 📜 Step 2: Fetch Transcript
# -----------------------------
transcript = fetch_transcript(video_link)

if not transcript.strip():
    print("❌ No transcript available — cannot continue with RAG pipeline.")
    exit()

# -----------------------------
# ✂️ Step 3: Split Transcript
# -----------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])

# -----------------------------
# 🧬 Step 4: Create Embeddings + Vector Store
# -----------------------------
embedding_model_name = "BAAI/bge-small-en-v1.5"
embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
vector_store = FAISS.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# -----------------------------
# 🧩 Step 5: Setup LLM
# -----------------------------
llm = HuggingFaceHub(
    repo_id="google/gemma-2b-it",
    huggingfacehub_api_token=hf_token,
    model_kwargs={"temperature": 0.3, "max_new_tokens": 512}
)

# -----------------------------
# 💬 Step 6: Chat Prompt Template
# -----------------------------
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that answers only using the provided YouTube transcript context. "
               "If the answer is not found in the transcript, reply with: 'I don't know based on the transcript.'"),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
])

# -----------------------------
# ⚙️ Step 7: Define RAG Chain
# -----------------------------
def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

parser = StrOutputParser()
main_chain = parallel_chain | chat_prompt | llm | parser

# -----------------------------
# 🚀 Step 8: Generate Response
# -----------------------------
response = main_chain.invoke(question)

print("\n--- 🎯 Model Response ---\n")
print(response)
