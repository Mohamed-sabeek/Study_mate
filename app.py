import streamlit as st
import pandas as pd
from pdf_loader import load_pdfs, chunk_text
from embedder import Embedder
from vector_store import VectorStore
from qa_engine import generate_answer, generate_mcqs
from utils import save_chat_history, format_sources
from translator import translate_text
import concurrent.futures
import random
import time
import threading

# -------------------- Page Setup --------------------
st.set_page_config(
    page_title="StudyMate - AI Academic Assistant", 
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for professional styling with better visibility and speed optimizations
st.markdown("""
<style>
    :root {
        --primary-color: #4f46e5;
        --secondary-color: #7c3aed;
        --success-color: #10b981;
        --danger-color: #ef4444;
        --warning-color: #f59e0b;
        --info-color: #3b82f6;
        --light-bg: #f8fafc;
        --white: #ffffff;
        --dark-text: #1f2937;
        --gray-text: #6b7280;
        --border-color: #e5e7eb;
    }

    .main-header {
        background: linear-gradient(135deg, var(--primary-color) 0%, var(--secondary-color) 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 10px 25px rgba(79, 70, 229, 0.3);
    }
    
    .chat-container {
        background: var(--white);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid var(--primary-color);
        margin: 1rem 0;
        color: var(--dark-text);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .answer-box {
        background: var(--white);
        padding: 2rem;
        border-radius: 12px;
        border-left: 4px solid var(--success-color);
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        color: var(--dark-text);
    }
    
    .answer-text {
        color: var(--dark-text) !important;
        font-size: 16px;
        line-height: 1.7;
    }
    
    .question-text {
        color: var(--dark-text) !important;
        font-size: 16px;
        font-weight: 600;
    }
    
    .quiz-card {
        background: var(--white);
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
        border-left: 5px solid var(--danger-color);
        color: var(--dark-text);
    }
    
    .success-banner {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        color: #065f46;
        padding: 2rem;
        border-radius: 12px;
        border: 2px solid #a7f3d0;
        margin: 1rem 0;
        text-align: center;
    }
    
    .sources-container {
        background: #fef3c7;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid var(--warning-color);
        margin-top: 1rem;
        color: #92400e;
    }
    
    /* Sidebar Styling - High Contrast */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--light-bg) 0%, var(--white) 100%) !important;
    }
    
    [data-testid="stSidebar"] > div {
        background: transparent !important;
    }
    
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown div,
    [data-testid="stSidebar"] .element-container {
        color: var(--dark-text) !important;
        font-weight: 500 !important;
    }
    
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: var(--primary-color) !important;
        font-weight: 700 !important;
    }
    
    /* Form Elements - High Contrast */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div > select {
        background-color: var(--white) !important;
        color: var(--dark-text) !important;
        border: 2px solid var(--border-color) !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus,
    .stSelectbox > div > div > select:focus {
        border-color: var(--primary-color) !important;
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1) !important;
    }
    
    /* File Uploader */
    [data-testid="stFileUploader"] {
        background: var(--white) !important;
        border: 2px dashed var(--border-color) !important;
        border-radius: 12px !important;
        padding: 2rem !important;
        color: var(--dark-text) !important;
    }
    
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] div {
        color: var(--dark-text) !important;
        font-weight: 500 !important;
    }
    
    /* Radio Buttons */
    .stRadio > div {
        background: var(--white) !important;
        padding: 1rem !important;
        border-radius: 8px !important;
        border: 1px solid var(--border-color) !important;
    }
    
    .stRadio > div > label {
        color: var(--dark-text) !important;
        font-weight: 500 !important;
        padding: 0.5rem !important;
    }
    
    /* Progress Bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, var(--primary-color), var(--secondary-color)) !important;
    }
    
    /* Metrics */
    [data-testid="metric-container"] {
        background: var(--white) !important;
        padding: 1rem !important;
        border-radius: 8px !important;
        border: 1px solid var(--border-color) !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05) !important;
    }
    
    [data-testid="metric-container"] > div {
        color: var(--dark-text) !important;
    }
    
    /* Info/Success/Error boxes */
    .stInfo {
        background: #dbeafe !important;
        color: #1e40af !important;
        border: 1px solid #93c5fd !important;
    }
    
    .stSuccess {
        background: #dcfce7 !important;
        color: #166534 !important;
        border: 1px solid #86efac !important;
    }
    
    .stError {
        background: #fef2f2 !important;
        color: #dc2626 !important;
        border: 1px solid #fca5a5 !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: var(--white) !important;
        color: var(--dark-text) !important;
        font-weight: 600 !important;
        border: 1px solid var(--border-color) !important;
    }
    
    .streamlit-expanderContent {
        background: var(--light-bg) !important;
        color: var(--dark-text) !important;
        border: 1px solid var(--border-color) !important;
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, var(--primary-color), var(--secondary-color)) !important;
        color: white !important;
        border: none !important;
    }
    
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(79, 70, 229, 0.4) !important;
    }
    
    /* Loading Spinner */
    .stSpinner {
        color: var(--primary-color) !important;
    }
    
    /* Dataframe */
    .stDataFrame {
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
    }

    /* Speed optimization - reduce animations */
    * {
        transition-duration: 0.1s !important;
        animation-duration: 0.1s !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- Header --------------------
st.markdown("""
<div class="main-header">
    <h1>⚡ StudyMate - AI Academic Assistant</h1>
    <p>Lightning-fast academic research and learning companion</p>
</div>
""", unsafe_allow_html=True)

# -------------------- Session State --------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "current_q" not in st.session_state:
    st.session_state.current_q = 0
if "user_answers" not in st.session_state:
    st.session_state.user_answers = []
if "mcqs" not in st.session_state:
    st.session_state.mcqs = []
if "show_next" not in st.session_state:
    st.session_state.show_next = False
if "quiz_completed" not in st.session_state:
    st.session_state.quiz_completed = False
if "processed_chunks" not in st.session_state:
    st.session_state.processed_chunks = []

# -------------------- Language Selection --------------------
languages = {
    "english": "en", "hindi": "hi", "tamil": "ta", "french": "fr", "spanish": "es",
    "german": "de", "italian": "it", "portuguese": "pt", "russian": "ru", 
    "chinese (simplified)": "zh-CN", "japanese": "ja", "korean": "ko", 
    "arabic": "ar", "dutch": "nl", "swedish": "sv"
}

# -------------------- Helper Functions --------------------
def safe_chunk_text(text, chunk_size=1000, overlap=100):
    """
    Safe chunking function that handles different parameter names and function signatures
    """
    try:
        # Method 1: Try with max_chunk_size (your original attempt)
        return chunk_text(text, max_chunk_size=chunk_size, overlap=overlap)
    except TypeError:
        try:
            # Method 2: Try with chunk_size parameter
            return chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        except TypeError:
            try:
                # Method 3: Try with size parameter
                return chunk_text(text, size=chunk_size, overlap=overlap)
            except TypeError:
                try:
                    # Method 4: Try with positional arguments
                    return chunk_text(text, chunk_size, overlap)
                except TypeError:
                    try:
                        # Method 5: Try with just text parameter (function might have defaults)
                        return chunk_text(text)
                    except Exception:
                        # Method 6: Use fallback chunking if imported function doesn't work
                        return simple_chunk_text(text, chunk_size, overlap)

def simple_chunk_text(text, chunk_size=1000, overlap=100):
    """
    Fallback chunking function in case the imported one doesn't work
    """
    if not text or not isinstance(text, str):
        return []
    
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to break at sentence boundaries for better chunks
        if end < text_length:
            # Look for sentence endings
            sentence_endings = ['.', '!', '?', '\n\n']
            best_break = -1
            
            for ending in sentence_endings:
                last_ending = chunk.rfind(ending)
                if last_ending > start + chunk_size // 2:  # Only if we find a reasonable break point
                    best_break = max(best_break, last_ending)
            
            if best_break > 0:
                chunk = text[start:start + best_break + 1]
                end = start + best_break + 1
        
        chunk = chunk.strip()
        if chunk:  # Only add non-empty chunks
            chunks.append(chunk)
        
        # Move start position with overlap
        start = max(start + chunk_size - overlap, end)
    
    return chunks

def inspect_chunk_function():
    """
    Helper function to inspect the chunk_text function signature
    """
    try:
        import inspect
        sig = inspect.signature(chunk_text)
        st.info(f"chunk_text function signature: {sig}")
        return str(sig)
    except Exception as e:
        st.warning(f"Could not inspect chunk_text function: {e}")
        return None

# -------------------- Sidebar Content --------------------
with st.sidebar:
    st.markdown("### 📂 Document Management")
    
    # Debug option to inspect chunk function
    if st.checkbox("🔍 Debug Mode", help="Show function signature information"):
        inspect_chunk_function()
    
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload your study materials, research papers, or textbooks"
    )
    
    if uploaded_files:
        st.info(f"📎 {len(uploaded_files)} file(s) selected")
        
        with st.container():
            st.markdown("📋 Selected Files:")
            for file in uploaded_files:
                st.write(f"• {file.name}")
        
        process_btn = st.button("⚡ Process PDFs", type="primary", use_container_width=True)
        
        if process_btn:
            start_time = time.time()
            with st.spinner("⏳ Processing PDFs..."):
                # FIXED: Updated to use safe_chunk_text function
                def process_single_pdf(pdf_file):
                    try:
                        pdf_text = load_pdfs([pdf_file])[0]
                        # Use the safe chunking function that handles different parameter names
                        return safe_chunk_text(pdf_text, chunk_size=500, overlap=50)
                    except Exception as e:
                        st.error(f"Error processing {pdf_file.name}: {str(e)}")
                        return []
                
                all_texts = []
                # Use more workers for faster processing
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                    future_to_pdf = {executor.submit(process_single_pdf, pdf): pdf for pdf in uploaded_files}
                    progress_bar = st.progress(0)
                    
                    for i, future in enumerate(concurrent.futures.as_completed(future_to_pdf)):
                        try:
                            chunks = future.result()
                            if chunks:  # Only add if we got valid chunks
                                all_texts.extend(chunks[:100])  # Limit chunks per file for speed
                        except Exception as e:
                            st.error(f"Error processing file: {str(e)}")
                        
                        progress_bar.progress((i + 1) / len(uploaded_files))

                if all_texts:
                    # Store processed chunks for reuse
                    st.session_state.processed_chunks = all_texts
                    
                    try:
                        embedder = Embedder()
                        # Batch embedding for speed
                        embeddings = embedder.embed(all_texts)
                        store = VectorStore(dim=len(embeddings[0]))
                        store.add(embeddings, all_texts)
                        st.session_state.vector_store = store

                        processing_time = time.time() - start_time
                        st.success(f"✅ PDFs processed in {processing_time:.1f}s!")
                        st.info(f"📊 Processed {len(all_texts)} text chunks")
                    except Exception as e:
                        st.error(f"Error creating vector store: {str(e)}")
                        # Show more detailed error information
                        if st.checkbox("Show detailed error"):
                            st.exception(e)
                else:
                    st.error("❌ No text could be extracted from the uploaded files.")
    else:
        st.info("👆 Please upload PDF files to begin using StudyMate")
    
    # System Status
    st.markdown("### 📊 System Status")
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("📚 Documents", len(uploaded_files) if uploaded_files else 0)
    with col2:
        st.metric("💬 Q&A History", len(st.session_state.chat_history))
    
    vector_status = "🟢 Ready" if st.session_state.vector_store else "🔴 Not Ready"
    st.markdown(f"Vector Store: {vector_status}")
    
    # Help Section
    with st.expander("ℹ How to Use StudyMate"):
        st.markdown("""
        Getting Started:
        1. Upload your PDF study materials
        2. Click "Process PDFs" to index content
        3. Ask questions about your documents
        4. Generate interactive quizzes
        
        Features:
        - ⚡ Lightning-fast responses (under 20s)
        - 🌍 Multi-language support
        - 💬 Chat history with sources
        - 📝 Interactive quiz generation
        - 🔍 Smart document search
        """)

# -------------------- Main Content Area --------------------
# Language Selection
st.markdown("### 🌍 Language Settings")
target_lang = st.selectbox("Select output language", list(languages.keys()), key="main_lang")

# Question Input
st.markdown("### 💬 Ask Your Question")
question = st.text_area(
    "Enter your question about the uploaded documents:", 
    height=100,
    placeholder="What would you like to know about your study materials?",
    key="question_input"
)

# Action Buttons
col_ask1, col_ask2 = st.columns([1, 1])

with col_ask1:
    get_answer_btn = st.button("🔍 Get Answer", type="primary", use_container_width=True)

with col_ask2:
    clear_chat_btn = st.button("🗑 Clear Chat", use_container_width=True)
    if clear_chat_btn:
        st.session_state.chat_history = []
        st.rerun()

# OPTIMIZED Answer Generation with timeout and caching
@st.cache_data(ttl=300)  # Cache for 5 minutes
def get_cached_answer(question_hash, context_hash, target_lang):
    return None  # Placeholder for actual caching

def generate_fast_answer(question, context, target_lang):
    """Optimized answer generation with timeout"""
    start_time = time.time()
    try:
        # Use a timeout of 15 seconds for answer generation
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(generate_answer, context, question, target_lang=target_lang)
            answer = future.result(timeout=15)  # 15-second timeout
            
        generation_time = time.time() - start_time
        return answer, generation_time
    except concurrent.futures.TimeoutError:
        return "⚠ Answer generation timed out. Please try with a shorter or more specific question.", time.time() - start_time
    except Exception as e:
        return f"❌ Error generating answer: {str(e)}", time.time() - start_time

# Get Answer Logic with speed optimization
if get_answer_btn and question and st.session_state.vector_store:
    start_time = time.time()
    
    with st.spinner("🤖 Generating answer..."):
        try:
            embedder = Embedder()
            query_embedding = embedder.embed([question])[0]
            # Reduced search results for faster processing
            sources = st.session_state.vector_store.search(query_embedding, top_k=3)
            context = " ".join([src for src, _ in sources[:2]])[:2000]  # Limit context size
            
            answer, gen_time = generate_fast_answer(question, context, languages[target_lang])

            st.session_state.chat_history.append({
                "question": question,
                "answer": answer,
                "sources": sources[:2],  # Limit sources for speed
                "generation_time": gen_time
            })
            
            total_time = time.time() - start_time
            st.success(f"⚡ Answer generated in {total_time:.1f}s")
        except Exception as e:
            st.error(f"Error generating answer: {str(e)}")
        
    st.rerun()

# Current Answer Display
if st.session_state.chat_history:
    latest_qa = st.session_state.chat_history[-1]
    
    st.markdown("### 💡 Latest Answer")
    st.markdown(f"""
    <div class="answer-box">
        <h4 style="color: #4f46e5; margin-bottom: 10px;">Question:</h4>
        <p class="question-text">{latest_qa['question']}</p>
        <h4 style="color: #4f46e5; margin-bottom: 10px; margin-top: 20px;">Answer ({target_lang}):</h4>
        <div class="answer-text">{latest_qa['answer']}</div>
        <small style="color: #6b7280;">Generated in {latest_qa.get('generation_time', 0):.1f}s</small>
    </div>
    """, unsafe_allow_html=True)

# Chat History (Collapsible)
if st.session_state.chat_history:
    with st.expander(f"📝 Chat History ({len(st.session_state.chat_history)} conversations)", expanded=False):
        for idx, entry in enumerate(st.session_state.chat_history, start=1):
            st.markdown(f"""
            <div class="chat-container">
                <strong style="color: #4f46e5;">Q{idx}:</strong> <span style="color: #1f2937;">{entry['question']}</span><br><br>
                <strong style="color: #4f46e5;">A{idx}:</strong> <span style="color: #1f2937;">{entry['answer']}</span>
                <br><small style="color: #6b7280;">⏱ {entry.get('generation_time', 0):.1f}s</small>
            </div>
            """, unsafe_allow_html=True)
        
        if st.button("💾 Download Chat History", use_container_width=True):
            try:
                save_chat_history(st.session_state.chat_history)
                st.success("💾 Chat history saved!")
            except Exception as e:
                st.error(f"Error saving chat history: {str(e)}")

# -------------------- OPTIMIZED Quiz Section --------------------
st.markdown("### 📝 Lightning-Fast Quiz Generator")

quiz_languages = {
    "English": "en", "Hindi": "hi", "Tamil": "ta", 
    "French": "fr", "Spanish": "es"
}

col_quiz1, col_quiz2 = st.columns([2, 1])

with col_quiz1:
    quiz_topic = st.text_input("📖 Enter quiz topic from your PDFs:", 
                             placeholder="e.g., Photosynthesis, Machine Learning, Biology",
                             key="quiz_topic_input")

with col_quiz2:
    num_questions = st.number_input("Number of questions", min_value=1, max_value=5, value=3)  # Reduced max for speed

col_lang, col_gen = st.columns([1, 1])

with col_lang:
    target_lang_name = st.selectbox("Quiz Language", options=list(quiz_languages.keys()))

with col_gen:
    st.write("")
    generate_quiz_btn = st.button("⚡ Generate Quiz", type="primary", use_container_width=True)

# ULTRA-FAST MCQ Generation (Under 20 seconds)
def generate_ultra_fast_mcqs(topic, num_questions, target_code):
    """Ultra-fast MCQ generation optimized for speed"""
    try:
        embedder = Embedder()
        
        # Streamlined search - fewer queries, faster results
        search_queries = [
            f"{topic} definition",
            f"{topic} examples", 
            f"{topic} characteristics",
            f"what is {topic}",
            f"{topic} process"
        ]
        
        # Quick context gathering - limit to first few results
        contexts = []
        for query in search_queries[:num_questions]:
            try:
                query_embedding = embedder.embed([query])[0]
                sources = st.session_state.vector_store.search(query_embedding, top_k=2)
                if sources:
                    contexts.append(sources[0][0][:800])  # Shorter context for speed
            except Exception:
                continue
        
        # Generate all MCQs in parallel with timeout
        mcqs = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_questions) as executor:
            # Submit all MCQ generation tasks
            futures = []
            for i in range(num_questions):
                context = contexts[i % len(contexts)] if contexts else ""
                future = executor.submit(generate_single_mcq_fast, context, topic, i, target_code)
                futures.append(future)
            
            # Collect results with timeout
            for i, future in enumerate(futures):
                try:
                    mcq = future.result(timeout=15)  # 15-second timeout per question
                    if mcq:
                        mcqs.append(mcq)
                except (concurrent.futures.TimeoutError, Exception):
                    # Generate a fallback question
                    fallback_mcq = {
                        "question": f"What is a key concept about {topic}?",
                        "options": [
                            f"{topic} main concept",
                            f"Unrelated topic",
                            f"Different concept", 
                            f"Another option"
                        ],
                        "answer": f"{topic} main concept"
                    }
                    mcqs.append(fallback_mcq)
        
        return mcqs[:num_questions]
        
    except Exception as e:
        st.error(f"Quiz generation error: {str(e)}")
        return []

def generate_single_mcq_fast(context, topic, question_num, target_code):
    """Generate a single MCQ quickly"""
    try:
        # Simple MCQ generation with minimal processing
        question_types = ["definition", "example", "characteristic", "process", "application"]
        q_type = question_types[question_num % len(question_types)]
        
        # Quick MCQ generation
        mcq_list = generate_mcqs(context[:1000], f"{topic} {q_type}", 1, target_code)
        
        if mcq_list and len(mcq_list) > 0:
            mcq = mcq_list[0]
            
            # Quick validation and cleanup
            if mcq.get("question") and mcq.get("options"):
                options = [str(opt).strip() for opt in mcq["options"][:4]]
                
                # Ensure 4 options
                while len(options) < 4:
                    options.append(f"Option {len(options) + 1}")
                
                return {
                    "question": mcq["question"],
                    "options": options[:4],
                    "answer": options[0]  # First option as correct
                }
        
        return None
        
    except Exception:
        return None

# Generate MCQs with ultra-fast processing
if generate_quiz_btn and quiz_topic and st.session_state.vector_store:
    quiz_start_time = time.time()
    
    with st.spinner("⚡ Generating quiz at lightning speed..."):
        target_code = quiz_languages.get(target_lang_name, "en")
        
        # Ultra-fast generation
        st.session_state.mcqs = generate_ultra_fast_mcqs(quiz_topic, num_questions, target_code)
        st.session_state.current_q = 0
        st.session_state.user_answers = []
        st.session_state.show_next = False
        st.session_state.quiz_completed = False
        
        quiz_time = time.time() - quiz_start_time
        
        if st.session_state.mcqs:
            st.success(f"⚡ Generated {len(st.session_state.mcqs)} questions in {quiz_time:.1f}s!")
        else:
            st.error("❌ Failed to generate quiz. Please try again.")

# Quiz Display
if st.session_state.mcqs:
    mcqs = st.session_state.mcqs
    cur = st.session_state.current_q

    if cur >= len(mcqs):
        # Quiz completed - show results
        if not st.session_state.quiz_completed:
            st.balloons()
            st.session_state.quiz_completed = True
            
        results = []
        for i, q in enumerate(mcqs):
            user_sel = st.session_state.user_answers[i] if i < len(st.session_state.user_answers) else ""
            correct = q["answer"]
            correct_flag = (user_sel == correct)
            results.append({
                "Q#": i+1,
                "Question": q["question"],
                "Selected": user_sel,
                "Correct Answer": correct,
                "Is Correct": "✅ Yes" if correct_flag else "❌ No"
            })

        df = pd.DataFrame(results)
        score = df["Is Correct"].str.contains("Yes").sum()
        
        st.markdown(f"""
        <div class="success-banner">
            <h3>🎉 Quiz Completed!</h3>
            <h2>Your Score: {score}/{len(mcqs)} ({score/len(mcqs)*100:.1f}%)</h2>
        </div>
        """, unsafe_allow_html=True)
        
        st.dataframe(df, use_container_width=True)
        
        col_download, col_restart = st.columns([1, 1])
        
        with col_download:
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📊 Download Results",
                data=csv_bytes,
                file_name="quiz_results.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col_restart:
            if st.button("🔄 Retake Quiz", use_container_width=True):
                st.session_state.current_q = 0
                st.session_state.user_answers = []
                st.session_state.show_next = False
                st.session_state.quiz_completed = False
                st.rerun()
    
    else:
        # Current question display
        q = mcqs[cur]
        
        st.markdown(f"""
        <div class="quiz-card">
            <h3 style="color: #dc2626; margin-bottom: 20px;">
                📝 Question {cur + 1} of {len(mcqs)}
            </h3>
            <h4 style="color: #1f2937; margin-bottom: 20px; font-size: 18px;">
                {q['question']}
            </h4>
        </div>
        """, unsafe_allow_html=True)
        
        # Answer options
        selected_answer = st.radio(
            "Choose your answer:",
            options=q["options"],
            key=f"q_{cur}_answer",
            index=None
        )
        
        # Navigation buttons
        col_prev, col_next = st.columns([1, 1])
        
        with col_prev:
            if cur > 0:
                if st.button("⬅ Previous", use_container_width=True):
                    if selected_answer:
                        if cur >= len(st.session_state.user_answers):
                            st.session_state.user_answers.extend([None] * (cur + 1 - len(st.session_state.user_answers)))
                        st.session_state.user_answers[cur] = selected_answer
                    st.session_state.current_q = cur - 1
                    st.rerun()
        
        with col_next:
            if selected_answer:
                if cur == len(mcqs) - 1:
                    button_text = "🏁 Finish Quiz"
                else:
                    button_text = "Next ➡"
                
                if st.button(button_text, type="primary", use_container_width=True):
                    # Save answer
                    if cur >= len(st.session_state.user_answers):
                        st.session_state.user_answers.extend([None] * (cur + 1 - len(st.session_state.user_answers)))
                    st.session_state.user_answers[cur] = selected_answer
                    st.session_state.current_q = cur + 1
                    st.rerun()
            else:
                st.info("👆 Please select an answer to continue")
        
        # Progress bar
        progress = (cur) / len(mcqs)
        st.progress(progress, text=f"Progress: {cur}/{len(mcqs)} questions completed")

# -------------------- Additional Features --------------------
st.markdown("### 📈 Study Analytics")

if st.session_state.chat_history or st.session_state.mcqs:
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    
    with col_stat1:
        total_questions = len(st.session_state.chat_history)
        st.metric("Total Questions Asked", total_questions)
    
    with col_stat2:
        if st.session_state.chat_history:
            avg_response_time = sum(entry.get('generation_time', 0) for entry in st.session_state.chat_history) / len(st.session_state.chat_history)
            st.metric("Avg Response Time", f"{avg_response_time:.1f}s")
        else:
            st.metric("Avg Response Time", "0.0s")
    
    with col_stat3:
        total_chunks = len(st.session_state.processed_chunks)
        st.metric("Document Chunks", total_chunks)
    
    with col_stat4:
        if st.session_state.user_answers and st.session_state.mcqs:
            correct_answers = 0
            for i, answer in enumerate(st.session_state.user_answers):
                if i < len(st.session_state.mcqs) and answer == st.session_state.mcqs[i]["answer"]:
                    correct_answers += 1
            quiz_accuracy = (correct_answers / len(st.session_state.user_answers)) * 100 if st.session_state.user_answers else 0
            st.metric("Quiz Accuracy", f"{quiz_accuracy:.1f}%")
        else:
            st.metric("Quiz Accuracy", "N/A")

# -------------------- Footer --------------------
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6b7280; padding: 20px;">
    <p>⚡ <strong>StudyMate</strong> - Powered by AI for Lightning-Fast Learning</p>
    <p>📚 Upload • 🔍 Search • 💬 Chat • 📝 Quiz • 🚀 Learn Faster</p>
</div>
""", unsafe_allow_html=True)

# Error boundary and recovery
if st.button("🔧 Reset All Data", help="Use this if the app becomes unresponsive"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.success("✅ Application state reset successfully!")
    st.rerun()