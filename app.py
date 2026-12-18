import ast
import hashlib
import hmac
import json
import operator
import os
import sqlite3
import uuid
from contextlib import closing

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag import (
    MAX_DISTANCE,
    delete_document,
    get_user_collection,
    index_pdf,
    list_documents,
    retrieve_context,
)

# set_page_config must be the first Streamlit command
st.set_page_config(page_title="AskMate AI", page_icon="🤖", layout="centered")

# ---------- 1. Setup ----------
load_dotenv()


def get_setting(name):
    try:
        value = st.secrets.get(name)  # Streamlit Cloud secrets
    except Exception:
        value = None  # no secrets file locally
    return (value or os.getenv(name) or "").strip()


API_KEY = get_setting("GEMINI_API_KEY")
MODEL = get_setting("GEMINI_MODEL")

if not API_KEY or not MODEL:
    st.error("Add GEMINI_API_KEY and GEMINI_MODEL to your .env file or Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=API_KEY)

# No colors here: Streamlit follows your system's light or dark mode.
st.markdown("""
<style>
    .stButton button, .stFormSubmitButton button { border-radius: 12px; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ---------- 2. Database ----------
DB = "askmate.db"


def db(sql, args=()):
    with closing(sqlite3.connect(DB)) as con, con:
        return con.execute(sql, args).fetchall()


db("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, salt BLOB, hash BLOB)")
db("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, user TEXT, title TEXT, messages TEXT)")


# ---------- 3. Login ----------
def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600_000)


def check_login(name, password):
    row = db("SELECT salt, hash FROM users WHERE name = ?", (name,))
    return bool(row) and hmac.compare_digest(row[0][1], hash_password(password, row[0][0]))


def sign_up(name, password):
    if len(name) < 3 or len(password) < 8:
        return "Use at least 3 characters for the username and 8 for the password."
    salt = os.urandom(16)
    try:
        db("INSERT INTO users VALUES (?, ?, ?)", (name, salt, hash_password(password, salt)))
    except sqlite3.IntegrityError:
        return "That username is taken. Try another one."
    return None


if "user" not in st.session_state:
    st.title("🤖 AskMate AI")
    st.write("Log in to start chatting.")
    login_tab, signup_tab = st.tabs(["Log in", "Create account"])

    with login_tab, st.form("login"):
        name = st.text_input("Username").strip().lower()
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary", width="stretch"):
            if check_login(name, password):
                st.session_state.user = name
                st.rerun()
            st.error("Wrong username or password.")

    with signup_tab, st.form("signup"):
        new_name = st.text_input("Choose a username").strip().lower()
        new_password = st.text_input("Choose a password (8+ characters)", type="password")
        if st.form_submit_button("Create account", type="primary", width="stretch"):
            problem = sign_up(new_name, new_password)
            if problem:
                st.error(problem)
            else:
                st.session_state.user = new_name
                st.rerun()
    st.stop()

user = st.session_state.user
collection = get_user_collection(user)

# ---------- 4. Python tools ----------
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}


def safe_calculate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = safe_calculate(node.left), safe_calculate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        result = OPERATORS[type(node.op)](left, right)
        if abs(result) > 1e100:
            raise ValueError("Result too large")
        return result
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = safe_calculate(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    raise ValueError("Invalid expression")


def calculate_expression(expression: str) -> str:
    """Calculate a math expression such as 25 * 48."""
    try:
        return f"Result: {safe_calculate(ast.parse(expression, mode='eval').body)}"
    except Exception as e:
        return f"Calculation error: {e}"


def count_words(text: str) -> str:
    """Count the words and characters in a text."""
    return f"Words: {len(text.split())}, characters: {len(text)}"


def create_study_plan(topic: str, days: int) -> str:
    """Create a study plan for a topic over 1 to 30 days."""
    if not 1 <= days <= 30:
        return "Choose between 1 and 30 days."
    tasks = ["Learn the basics", "Understand key concepts", "Practice examples",
             "Solve problems", "Revise and test yourself"]
    return "\n".join(f"Day {i}: {tasks[(i - 1) % 5]} - {topic}" for i in range(1, days + 1))


INSTRUCTIONS = """You are AskMate AI, a friendly assistant.
Explain in simple words, with short steps and examples.
Use your tools for calculations, word counts and study plans."""

# ---------- 5. Sidebar ----------
with st.sidebar:
    st.header("🤖 AskMate AI")

    if st.button("＋ New chat", width="stretch", type="primary"):
        st.session_state.pop("chat_id", None)
        st.rerun()

    st.caption("Your chats")
    for cid, title in db("SELECT id, title FROM chats WHERE user = ? ORDER BY rowid DESC", (user,)):
        if st.button(title, key=f"chat_{cid}", width="stretch"):
            st.session_state.chat_id = cid
            st.rerun()

    if st.session_state.get("chat_id") and st.button("Delete this chat", width="stretch"):
        db("DELETE FROM chats WHERE id = ? AND user = ?", (st.session_state.pop("chat_id"), user))
        st.rerun()

    docs = list_documents(collection)
    if docs:
        st.divider()
        st.caption("Your documents (use + in the message box to add more)")
        for doc in docs:
            left, right = st.columns([5, 1])
            left.write(f"📄 {doc}")
            if right.button("✕", key=f"del_{doc}", help=f"Remove {doc}"):
                delete_document(collection, doc)
                st.rerun()

    st.divider()
    st.write(f"👤 {user}")
    if st.button("Log out", width="stretch"):
        st.session_state.clear()
        st.rerun()

# ---------- 6. Chat ----------
chat_id = st.session_state.get("chat_id")
row = db("SELECT messages FROM chats WHERE id = ? AND user = ?", (chat_id, user))
messages = json.loads(row[0][0]) if row else []

typed = st.chat_input(
    "Ask anything, or press + to add a PDF",
    accept_file="multiple",
    file_type=["pdf"],
)
question = typed.text.strip() if typed else None
attached = list(typed.files) if typed else []
attached_names = ", ".join(f.name for f in attached)
chat_title = (question or attached_names or "")[:30]

welcome = st.empty()
if not messages and not typed:
    with welcome.container():
        st.markdown("<h2 style='text-align:center; padding-top:18vh'>What can I help with?</h2>",
                    unsafe_allow_html=True)
        examples = ["Explain Python loops simply", "Make a 7-day DSA study plan", "What is 25 * 48?"]
        for column, example in zip(st.columns(3), examples):
            if column.button(example, width="stretch"):
                question = example

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question or attached:
    welcome.empty()
    shown = question or ""

    if attached:
        shown = f"📎 {attached_names}\n\n{shown}".strip()
        with st.chat_message("user"):
            st.markdown(shown)
        with st.spinner("Reading your PDF..."):
            for pdf in attached:
                try:
                    index_pdf(client, collection, pdf)
                except Exception as e:
                    st.error(f"{pdf.name}: {e}")
                    st.stop()
        question = question or "Summarize the document I just added in a few short points."
    else:
        with st.chat_message("user"):
            st.markdown(shown)

    messages.append({"role": "user", "content": shown})

    history = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in messages
    ]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                # Add matching parts of the user's PDFs to the latest question only
                history[-1] = types.Content(
                    role="user", parts=[types.Part.from_text(text=question)]
                )
                retrieved = retrieve_context(
                    client, collection, question, top_k=4,
                    max_distance=None if attached else MAX_DISTANCE,
                )
                if retrieved:
                    context = "\n\n".join(
                        f"Source: {r['source']} (page {r['page']})\n{r['text']}"
                        for r in retrieved
                    )
                    history[-1] = types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=(
                            f"Question: {question}\n\n"
                            f"Document excerpts:\n{context}\n\n"
                            "Use the excerpts when they are relevant and mention the "
                            "file name and page. If they do not contain the answer, "
                            "say so and answer from general knowledge."
                        ))],
                    )

                response = client.models.generate_content(
                    model=MODEL,
                    contents=history,
                    config=types.GenerateContentConfig(
                        system_instruction=INSTRUCTIONS,
                        tools=[calculate_expression, count_words, create_study_plan],
                        temperature=0.4,
                    ),
                )
            answer = response.text or "I couldn't generate a response. Please try again."
        except Exception as e:
            st.error(f"Something went wrong. Please try again. Details: {e}")
            st.stop()

    messages.append({"role": "assistant", "content": answer})
    if row:
        db("UPDATE chats SET messages = ? WHERE id = ? AND user = ?",
           (json.dumps(messages), chat_id, user))
    else:
        chat_id = st.session_state.chat_id = str(uuid.uuid4())
        db("INSERT INTO chats VALUES (?, ?, ?, ?)",
           (chat_id, user, chat_title or question[:30], json.dumps(messages)))
    st.rerun()