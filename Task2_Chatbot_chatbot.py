"""
CodeAlpha Task 2: Chatbot for FAQs
====================================
NLP-powered FAQ chatbot using TF-IDF cosine similarity.
Includes a Tkinter chat UI.

Install dependencies:
    pip install nltk scikit-learn

Run:
    python chatbot.py
"""

import tkinter as tk
from tkinter import scrolledtext
import threading
import re
import string

# ── FAQ Knowledge Base ────────────────────────────────────────────────────────
FAQ_DATA = [
    # General AI / Tech
    ("What is artificial intelligence?",
     "Artificial Intelligence (AI) is the simulation of human intelligence in machines, enabling them to learn, reason, and solve problems."),
    ("What is machine learning?",
     "Machine Learning is a subset of AI where systems learn from data to improve their performance without being explicitly programmed."),
    ("What is deep learning?",
     "Deep Learning uses neural networks with many layers to learn complex patterns from large amounts of data."),
    ("What is a neural network?",
     "A neural network is a computing system inspired by the human brain, made up of layers of interconnected nodes that process data."),
    ("What is NLP?",
     "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret, and generate human language."),
    ("What is computer vision?",
     "Computer Vision is a field of AI that trains computers to interpret and understand visual information from the world."),
    ("What is reinforcement learning?",
     "Reinforcement Learning is a type of ML where an agent learns to make decisions by interacting with an environment and receiving rewards or penalties."),
    ("What is a chatbot?",
     "A chatbot is an AI-powered program designed to simulate conversation with users, typically to answer questions or provide assistance."),
    ("What is Python?",
     "Python is a popular high-level programming language widely used in AI, data science, and web development due to its simplicity and extensive libraries."),
    ("What is TensorFlow?",
     "TensorFlow is an open-source machine learning framework developed by Google, widely used for building and training deep learning models."),
    ("What is PyTorch?",
     "PyTorch is an open-source deep learning framework developed by Facebook, popular for research and production AI applications."),
    ("What is overfitting?",
     "Overfitting occurs when a model learns the training data too well, including its noise, and performs poorly on new, unseen data."),
    ("What is a dataset?",
     "A dataset is a structured collection of data used to train, validate, and test machine learning models."),
    ("What is a GPU?",
     "A GPU (Graphics Processing Unit) is a hardware component that accelerates computational tasks, especially useful for training deep learning models."),
    ("What is transfer learning?",
     "Transfer learning is a technique where a model trained on one task is reused as the starting point for a model on a different but related task."),

    # CodeAlpha Internship
    ("What is CodeAlpha?",
     "CodeAlpha is a leading software development company dedicated to driving innovation and excellence in emerging technologies, offering internship programs in AI, web development, and more."),
    ("How do I submit my internship task?",
     "Submit your completed task through the submission form shared in your WhatsApp group. Upload your source code to GitHub in a repo named 'CodeAlpha_ProjectName'."),
    ("How many tasks do I need to complete?",
     "You need to complete a minimum of 2 or 3 tasks out of the 4 assigned. Submitting only 1 task will be considered incomplete."),
    ("What certificate will I receive?",
     "Upon completion, you will receive a QR-verified Completion Certificate and a Unique ID Certificate. A Letter of Recommendation may be issued based on performance."),
    ("What are the AI internship tasks?",
     "The 4 AI tasks are: 1) Language Translation Tool, 2) Chatbot for FAQs, 3) Music Generation with AI, 4) Object Detection and Tracking."),

    # Greetings / small talk
    ("Hello", "Hello! 👋 I'm your AI FAQ assistant. Ask me anything about AI, Machine Learning, or the CodeAlpha internship!"),
    ("Hi", "Hi there! 😊 How can I help you today?"),
    ("How are you?", "I'm doing great, thanks for asking! How can I assist you?"),
    ("What can you do?", "I can answer questions about Artificial Intelligence, Machine Learning, Deep Learning, and CodeAlpha internship details. Just ask away!"),
    ("Thank you", "You're welcome! 😊 Feel free to ask more questions anytime."),
    ("Bye", "Goodbye! 👋 Best of luck with your CodeAlpha internship!"),
]

# ── NLP Setup ─────────────────────────────────────────────────────────────────
try:
    import nltk
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    # Download required NLTK data silently
    for pkg in ["punkt", "stopwords", "wordnet"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    NLP_AVAILABLE = True
except ImportError:
    NLP_AVAILABLE = False


class FAQChatbot:
    def __init__(self):
        self.questions = [q for q, _ in FAQ_DATA]
        self.answers = [a for _, a in FAQ_DATA]

        if NLP_AVAILABLE:
            self.lemmatizer = WordNetLemmatizer()
            try:
                self.stop_words = set(stopwords.words("english"))
            except Exception:
                self.stop_words = set()
            self.vectorizer = TfidfVectorizer(preprocessor=self._preprocess)
            self.tfidf_matrix = self.vectorizer.fit_transform(self.questions)

    def _preprocess(self, text: str) -> str:
        text = text.lower().strip()
        text = text.translate(str.maketrans("", "", string.punctuation))
        if NLP_AVAILABLE:
            tokens = text.split()
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens if t not in self.stop_words]
            return " ".join(tokens)
        return text

    def get_response(self, user_input: str) -> str:
        if not user_input.strip():
            return "Please type a question!"

        if not NLP_AVAILABLE:
            # Fallback: simple keyword matching
            ui = user_input.lower()
            for q, a in FAQ_DATA:
                if any(word in ui for word in q.lower().split() if len(word) > 3):
                    return a
            return "I'm not sure about that. Try installing: pip install nltk scikit-learn"

        query_vec = self.vectorizer.transform([user_input])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        best_idx = int(np.argmax(similarities))
        best_score = similarities[best_idx]

        if best_score < 0.1:
            return ("🤔 I'm not sure about that. Could you rephrase your question? "
                    "I can help with AI concepts and CodeAlpha internship queries.")
        return self.answers[best_idx]


# ── Tkinter Chat UI ───────────────────────────────────────────────────────────
class ChatUI:
    def __init__(self, root: tk.Tk, bot: FAQChatbot):
        self.root = root
        self.bot = bot
        self.root.title("🤖 CodeAlpha FAQ Chatbot")
        self.root.geometry("700x560")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(True, True)
        self._build_ui()
        self._post_bot("👋 Hello! I'm your CodeAlpha AI FAQ Chatbot.\nAsk me about AI, Machine Learning, or the internship tasks!")

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg="#313244", pady=10)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🤖  CodeAlpha FAQ Chatbot", font=("Segoe UI", 16, "bold"),
                 fg="#cdd6f4", bg="#313244").pack()
        tk.Label(hdr, text="Task 2 — NLP · TF-IDF · Cosine Similarity",
                 font=("Segoe UI", 9), fg="#a6adc8", bg="#313244").pack()

        # Chat window
        self.chat_area = scrolledtext.ScrolledText(
            self.root, state="disabled", font=("Segoe UI", 11),
            bg="#181825", fg="#cdd6f4", relief="flat",
            wrap="word", padx=10, pady=10
        )
        self.chat_area.pack(fill="both", expand=True, padx=14, pady=(10, 6))

        # Tag colours
        self.chat_area.tag_config("user", foreground="#89b4fa", font=("Segoe UI", 11, "bold"))
        self.chat_area.tag_config("bot", foreground="#a6e3a1", font=("Segoe UI", 11, "bold"))
        self.chat_area.tag_config("user_msg", foreground="#cdd6f4")
        self.chat_area.tag_config("bot_msg", foreground="#cdd6f4")

        # Input row
        inp_frame = tk.Frame(self.root, bg="#1e1e2e", pady=8)
        inp_frame.pack(fill="x", padx=14)
        self.input_var = tk.StringVar()
        entry = tk.Entry(inp_frame, textvariable=self.input_var,
                         font=("Segoe UI", 11), bg="#313244", fg="#cdd6f4",
                         insertbackground="#cdd6f4", relief="flat", bd=6)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        entry.bind("<Return>", lambda e: self._send())

        send_btn = tk.Button(inp_frame, text="Send ➤", command=self._send,
                             font=("Segoe UI", 10, "bold"), bg="#89b4fa", fg="#1e1e2e",
                             relief="flat", cursor="hand2", padx=12, pady=6)
        send_btn.pack(side="left")

    def _send(self):
        msg = self.input_var.get().strip()
        if not msg:
            return
        self.input_var.set("")
        self._post_user(msg)
        threading.Thread(target=self._respond, args=(msg,), daemon=True).start()

    def _respond(self, msg):
        response = self.bot.get_response(msg)
        self.root.after(0, lambda: self._post_bot(response))

    def _post_user(self, msg):
        self.chat_area.config(state="normal")
        self.chat_area.insert("end", "\nYou:  ", "user")
        self.chat_area.insert("end", msg + "\n", "user_msg")
        self.chat_area.config(state="disabled")
        self.chat_area.see("end")

    def _post_bot(self, msg):
        self.chat_area.config(state="normal")
        self.chat_area.insert("end", "\nBot:  ", "bot")
        self.chat_area.insert("end", msg + "\n", "bot_msg")
        self.chat_area.config(state="disabled")
        self.chat_area.see("end")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    bot = FAQChatbot()
    root = tk.Tk()
    app = ChatUI(root, bot)
    root.mainloop()
