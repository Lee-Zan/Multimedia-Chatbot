import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

from google import genai
from google.genai import types

from HTML_Templates import css, bot_template, user_template

from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse
import csv
import uuid
import os
import tempfile
import time


TEXT_TYPES = {
    "pdf", "docx", "xlsx", "pptx", "txt", "md", "csv"
}

IMAGE_TYPES = {
    "png", "jpg", "jpeg", "webp"
}

VIDEO_TYPES = {
    "mp4", "mov", "webm"
}

SUPPORTED_TYPES = sorted(
    TEXT_TYPES | IMAGE_TYPES | VIDEO_TYPES
)


def get_client():
    return genai.Client(
        api_key=os.getenv("GOOGLE_API_KEY")
    )


def get_pdf_text(file):

    reader = PdfReader(BytesIO(file.getvalue()))

    text = ""

    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"

    return text


def get_word_text(file):

    document = Document(BytesIO(file.getvalue()))

    parts = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text)

    for table in document.tables:
        for row in table.rows:
            parts.append(
                " | ".join(cell.text for cell in row.cells)
            )

    return "\n".join(parts)


def get_excel_text(file):

    workbook = load_workbook(
        BytesIO(file.getvalue()),
        read_only=True,
        data_only=True
    )

    parts = []

    try:
        for sheet in workbook.worksheets:

            parts.append("Worksheet: " + sheet.title)

            for row in sheet.iter_rows(values_only=True):

                values = [
                    str(value) if value is not None else ""
                    for value in row
                ]

                if any(values):
                    parts.append(" | ".join(values))

    finally:
        workbook.close()

    return "\n".join(parts)


def get_powerpoint_text(file):

    presentation = Presentation(
        BytesIO(file.getvalue())
    )

    parts = []

    for number, slide in enumerate(
        presentation.slides, start=1
    ):

        parts.append("Slide " + str(number))

        for shape in slide.shapes:

            if shape.has_text_frame:
                parts.append(shape.text)

            if shape.has_table:
                for row in shape.table.rows:
                    parts.append(
                        " | ".join(
                            cell.text for cell in row.cells
                        )
                    )

    return "\n".join(parts)


def get_csv_text(file):

    content = file.getvalue().decode(
        "utf-8-sig", errors="replace"
    )

    reader = csv.reader(content.splitlines())

    return "\n".join(
        " | ".join(row) for row in reader
    )


def get_text_file(file):

    return file.getvalue().decode(
        "utf-8-sig", errors="replace"
    )


def analyze_image(file):

    client = get_client()

    extension = Path(file.name).suffix.lower()

    mime_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp"
    }

    image = types.Part.from_bytes(
        data=file.getvalue(),
        mime_type=mime_types[extension]
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            image,
            """
            Analyze this image carefully.

            Describe all important visible information.
            Extract readable text.
            Explain diagrams, charts, and tables.
            Preserve important numbers and labels.

            Do not invent information.
            """
        ]
    )

    return response.text or ""


def analyze_video(file):

    client = get_client()

    suffix = Path(file.name).suffix.lower()

    temporary_path = None
    uploaded_file = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temporary:

            temporary.write(file.getvalue())
            temporary_path = temporary.name

        uploaded_file = client.files.upload(
            file=temporary_path
        )

        for attempt in range(60):

            uploaded_file = client.files.get(
                name=uploaded_file.name
            )

            state = getattr(
                uploaded_file.state, "name", ""
            )

            if state == "ACTIVE":
                break

            if state == "FAILED":
                raise RuntimeError(
                    "Video processing failed."
                )

            time.sleep(2)

        else:
            raise RuntimeError(
                "Video is not ready for analysis."
            )

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                uploaded_file,
                """
                Analyze this video carefully.

                Provide:
                1. A detailed summary.
                2. Important events and topics.
                3. Spoken information when available.
                4. Important visible text.
                5. Relevant timestamps when possible.

                Do not invent information.
                """
            ]
        )

        return response.text or ""

    finally:

        if uploaded_file is not None:
            try:
                client.files.delete(
                    name=uploaded_file.name
                )
            except Exception:
                pass

        if temporary_path and os.path.exists(
            temporary_path
        ):
            os.remove(temporary_path)


def valid_youtube_url(url):

    parsed = urlparse(url.strip())

    return (
        parsed.scheme in ("http", "https")
        and parsed.hostname in (
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com",
            "youtu.be"
        )
    )


def analyze_youtube(url):

    client = get_client()

    response = client.interactions.create(
        model="gemini-3.8-flash",
        input=[
            {
                "type": "text",
                "text": (
                    "Analyze this YouTube video. "
                    "Provide a detailed factual summary, "
                    "important topics, spoken information, "
                    "visible text, and timestamps when possible. "
                    "Do not invent information."
                )
            },
            {
                "type": "video",
                "uri": url
            }
        ]
    )

    return response.output_text or ""


def extract_file_text(file):

    extension = Path(file.name).suffix.lower().lstrip(".")

    if extension == "pdf":
        return get_pdf_text(file)

    if extension == "docx":
        return get_word_text(file)

    if extension == "xlsx":
        return get_excel_text(file)

    if extension == "pptx":
        return get_powerpoint_text(file)

    if extension == "csv":
        return get_csv_text(file)

    if extension in ("txt", "md"):
        return get_text_file(file)

    if extension in IMAGE_TYPES:
        return analyze_image(file)

    if extension in VIDEO_TYPES:
        return analyze_video(file)

    raise ValueError(
        "Unsupported file type: " + extension
    )


def get_text_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    return splitter.split_text(text)


def get_vectorstore(text_chunks):

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    collection_name = "documents_" + uuid.uuid4().hex

    return Chroma.from_texts(
        texts=text_chunks,
        embedding=embeddings,
        collection_name=collection_name
    )


def get_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.3
    )


def get_relevant_documents(question):

    return st.session_state.vectorstore.similarity_search(
        question,
        k=4
    )


def generate_answer(question, documents):

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    history = ""

    for message in st.session_state.chat_history[-20:]:

        if isinstance(message, HumanMessage):
            history += "User: " + str(message.content) + "\n"

        elif isinstance(message, AIMessage):
            history += "Assistant: " + str(message.content) + "\n"

    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful AI assistant.

Answer questions using the information extracted
from uploaded documents, images, videos,
and YouTube videos.

Use previous conversation history to understand
follow-up questions.

Answer clearly using simple language.

If the information is unavailable in the context,
say that it was not found in the uploaded sources.

Do not invent facts.

Previous Conversation:
{history}

Source Information:
{context}

Question:
{question}

Answer:
"""
    )

    chain = prompt | st.session_state.llm

    response = chain.invoke({
        "history": history,
        "context": context,
        "question": question
    })

    if isinstance(response.content, str):
        return response.content

    if isinstance(response.content, list):
        return "\n".join(
            block.get("text", "")
            for block in response.content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    return str(response.content)


def handle_userinput(question):

    try:
        with st.spinner("Generating answer..."):

            documents = get_relevant_documents(
                question
            )

            answer = generate_answer(
                question,
                documents
            )

        st.session_state.chat_history.append(
            HumanMessage(content=question)
        )

        st.session_state.chat_history.append(
            AIMessage(content=answer)
        )

    except Exception as e:

        print("Chatbot error:", repr(e))

        st.error(
            "Unable to answer this question. "
            "Your processed documents and chat history "
            "are still available."
        )


def display_chat_history():

    for message in st.session_state.chat_history:

        content = escape(str(message.content))
        content = content.replace("\n", "<br>")

        if isinstance(message, HumanMessage):

            st.markdown(
                user_template.replace(
                    "{{MSG}}", content
                ),
                unsafe_allow_html=True
            )

        elif isinstance(message, AIMessage):

            st.markdown(
                bot_template.replace(
                    "{{MSG}}", content
                ),
                unsafe_allow_html=True
            )


def initialize_session():

    defaults = {
        "vectorstore": None,
        "llm": None,
        "chat_history": [],
        "processed": False,
        "total_chunks": 0,
        "source_names": []
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


def clear_session():

    st.session_state.vectorstore = None
    st.session_state.llm = None
    st.session_state.chat_history = []
    st.session_state.processed = False
    st.session_state.total_chunks = 0
    st.session_state.source_names = []


def main():

    load_dotenv()

    st.set_page_config(
        page_title="Multi-Document AI Chat",
        page_icon="📚",
        layout="wide"
    )

    st.markdown(css, unsafe_allow_html=True)

    initialize_session()

    st.header("Multi-Document AI Chat 📚")

    st.caption(
        "Chat with PDFs, Word, Excel, PowerPoint, "
        "images, videos, and YouTube content."
    )

    with st.sidebar:

        st.subheader("Upload Your Files")

        uploaded_files = st.file_uploader(
            "Choose your files",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True
        )

        youtube_input = st.text_area(
            "YouTube video links",
            placeholder="Enter one YouTube URL per line"
        )

        if st.button(
            "Run",
            use_container_width=True
        ):

            youtube_urls = [
                url.strip()
                for url in youtube_input.splitlines()
                if url.strip()
            ]

            if not uploaded_files and not youtube_urls:

                st.warning(
                    "Please upload files or enter a YouTube URL."
                )

            else:

                all_text = []
                source_names = []
                errors = []

                with st.spinner("Processing sources..."):

                    for file in uploaded_files:

                        try:

                            text = extract_file_text(file)

                            if text.strip():

                                all_text.append(
                                    "Source: " + file.name
                                    + "\n" + text
                                )

                                source_names.append(file.name)

                            else:
                                errors.append(
                                    file.name + ": No readable content."
                                )

                        except Exception as e:

                            print(
                                "File processing error:",
                                file.name,
                                repr(e)
                            )

                            errors.append(
                                file.name + ": Processing failed."
                            )

                    for url in youtube_urls:

                        if not valid_youtube_url(url):

                            errors.append(
                                "Invalid YouTube URL: " + url
                            )

                            continue

                        try:

                            text = analyze_youtube(url)

                            if text.strip():

                                all_text.append(
                                    "Source: " + url
                                    + "\n" + text
                                )

                                source_names.append(url)

                            else:
                                errors.append(
                                    "No content returned for: " + url
                                )

                        except Exception as e:

                            print(
                                "YouTube processing error:",
                                repr(e)
                            )

                            errors.append(
                                "YouTube analysis failed: " + url
                            )

                    if all_text:

                        combined_text = "\n\n".join(
                            all_text
                        )

                        chunks = get_text_chunks(
                            combined_text
                        )

                        try:

                            vectorstore = get_vectorstore(
                                chunks
                            )

                            llm = get_llm()

                            st.session_state.vectorstore = vectorstore
                            st.session_state.llm = llm
                            st.session_state.chat_history = []
                            st.session_state.processed = True
                            st.session_state.total_chunks = len(
                                chunks
                            )
                            st.session_state.source_names = source_names

                            st.success(
                                "Sources processed successfully!"
                            )

                        except Exception as e:

                            print(
                                "Vector store error:",
                                repr(e)
                            )

                            st.error(
                                "Unable to create the vector store."
                            )

                    else:

                        st.error(
                            "No readable information was extracted."
                        )

                for error in errors:
                    st.warning(error)

        if st.session_state.processed:

            st.success("Your sources are ready!")

            st.write(
                "Total chunks:",
                st.session_state.total_chunks
            )

            st.write("Processed sources:")

            for name in st.session_state.source_names:
                st.write("• " + name)

            if st.button(
                "Clear Chat History",
                use_container_width=True
            ):

                st.session_state.chat_history = []
                st.rerun()

            if st.button(
                "Clear All Sources",
                use_container_width=True
            ):

                clear_session()
                st.rerun()

    if st.session_state.vectorstore is not None:

        question = st.chat_input(
            "Ask anything about your uploaded content..."
        )

        if question:
            handle_userinput(question)

        display_chat_history()

    else:

        st.info(
            "Upload files or add YouTube links, "
            "then click Run to start chatting."
        )


if __name__ == "__main__":
    main()