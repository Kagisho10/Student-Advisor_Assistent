import csv
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import fitz
import streamlit as st
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

APP_DIR = Path(__file__).resolve().parent
DOCS_DIR = APP_DIR / "Books"
LOG_FILE = APP_DIR / "student_queries.csv"

DEFAULT_MODEL = "llama-3.1-8b-instant"
AVAILABLE_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.1-70b-versatile",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

FAQ_ENTRIES = [
    {
        "id": "blackboard_login",
        "title": "Access Blackboard",
        "keywords": {"blackboard", "login", "password", "lms", "access"},
        "short_answer": (
            "You can access Blackboard using your UFS student credentials via the official "
            "Blackboard login page."
        ),
        "details": (
            "If you cannot log in, reset your UFS password first, then try Blackboard again."
        ),
        "sources": ["UFS Blackboard Help (placeholder)"],
        "intent": "blackboard_help",
    },
    {
        "id": "student_email",
        "title": "Student Email",
        "keywords": {"email", "student", "password", "reset"},
        "short_answer": "Your UFS student email uses your student account credentials.",
        "details": "If you cannot access email, reset your password and contact ICT support.",
        "sources": ["UFS ICT Helpdesk FAQ (placeholder)"],
        "intent": "general_faq",
    },
    {
        "id": "writing_support",
        "title": "Writing Help",
        "keywords": {"writing", "essay", "referencing", "citation", "write"},
        "short_answer": "The Write Site can help with academic writing, structure, and referencing.",
        "details": "Bring your draft and assignment brief for the most helpful feedback.",
        "sources": ["Write Site Support Guide (placeholder)"],
        "intent": "writing_support",
    },
    {
        "id": "tutorial_support",
        "title": "Tutorials and A_STEP",
        "keywords": {"tutorial", "tutor", "a_step", "study"},
        "short_answer": "A_STEP and tutorial support can help you catch up on difficult modules.",
        "details": "Ask your faculty or CTL which modules are supported this term.",
        "sources": ["A_STEP Information Sheet (placeholder)"],
        "intent": "tutorial_support",
    },
]

SUPPORT_SERVICES = {
    "academic_advising": {
        "name": "Academic/Programme Advising",
        "description": "Guidance on module choices, progression, and official rules.",
    },
    "a_step": {
        "name": "A_STEP Tutorials",
        "description": "Targeted academic support for selected modules.",
    },
    "ctl_support": {
        "name": "CTL Academic Support",
        "description": "Study skills, time management, and academic coaching.",
    },
    "write_site": {
        "name": "Write Site",
        "description": "Academic writing, referencing, and assignment support.",
    },
    "blackboard_help": {
        "name": "Blackboard/ICT Helpdesk",
        "description": "Technical support for Blackboard access and login issues.",
    },
    "student_counselling": {
        "name": "Student Counselling",
        "description": "Support for mental wellbeing and personal challenges.",
    },
    "faculty_admin": {
        "name": "Faculty Administration",
        "description": "Registration changes, module changes, and official paperwork.",
    },
}

SUGGESTED_QUESTIONS = [
    "I failed a module. What now?",
    "I got 42% in my test. Can I still pass?",
    "I need tutoring support.",
    "I need writing help.",
    "I can't access Blackboard.",
    "I don't know who to contact about changing modules.",
]


def ensure_docs_dir() -> None:
    DOCS_DIR.mkdir(exist_ok=True)


def get_api_key() -> str | None:
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", None)
        if secret_key:
            return secret_key
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def get_groq_client() -> Groq | None:
    api_key = get_api_key()
    if not api_key:
        return None
    return Groq(api_key=api_key)


def detect_module_code(text: str) -> str | None:
    matches = re.findall(r"\b[A-Z]{3,4}\d{4}\b", text.upper())
    return matches[0] if matches else None


def detect_intent(text: str) -> str:
    lowered = text.lower()
    if any(
        key in lowered
        for key in ["suicidal", "self-harm", "harm myself", "panic", "depressed", "overwhelmed"]
    ):
        return "emotional_distress"
    if any(key in lowered for key in ["appeal", "re-mark", "remark", "review", "recheck"]):
        return "appeal_guidance"
    if "blackboard" in lowered or "lms" in lowered:
        return "blackboard_help"
    if any(key in lowered for key in ["writing", "essay", "referencing", "citation", "write site"]):
        return "writing_support"
    if any(key in lowered for key in ["tutor", "tutorial", "a_step", "study group"]):
        return "tutorial_support"
    if any(key in lowered for key in ["prerequisite", "pre-requisite", "prereq"]):
        return "module_prerequisite"
    if any(
        key in lowered
        for key in ["register", "registration", "change module", "add/drop", "add drop", "deregister"]
    ):
        return "registration_help"
    if any(
        key in lowered
        for key in ["advisor", "programme advisor", "who must i email", "who do i email", "who to contact"]
    ):
        return "advisor_contact"
    if any(key in lowered for key in ["failed", "fail", "supplementary", "reassessment", "repeat"]):
        return "failed_module"
    if re.search(r"\b\d{1,3}%\b", lowered) or "can i still pass" in lowered:
        return "pass_calculation"
    if any(
        key in lowered
        for key in ["modules do i", "modules should i", "modules must i", "modules for", "programme", "curriculum", "what to take", "year plan", "subjects"]
    ):
        return "programme_modules"
    return "general_faq"


def is_escalation(text: str) -> bool:
    lowered = text.lower()
    escalation_terms = [
        "excluded",
        "expelled",
        "graduate",
        "graduation",
        "nsfas",
        "financial aid",
        "appeal",
        "register",
        "registration",
        "change qualification",
        "transfer",
        "disciplinary",
    ]
    return any(term in lowered for term in escalation_terms)


def find_best_faq(text: str) -> dict | None:
    tokens = set(re.findall(r"[a-z0-9']+", text.lower()))
    best_entry = None
    best_score = 0
    for entry in FAQ_ENTRIES:
        score = len(tokens & entry["keywords"])
        if score > best_score:
            best_score = score
            best_entry = entry
    return best_entry if best_score >= 2 else None


def support_services_for_intent(intent: str) -> list[dict]:
    mapping = {
        "failed_module": ["academic_advising", "a_step", "ctl_support"],
        "pass_calculation": ["academic_advising", "ctl_support"],
        "module_prerequisite": ["academic_advising"],
        "tutorial_support": ["a_step", "ctl_support"],
        "writing_support": ["write_site", "ctl_support"],
        "blackboard_help": ["blackboard_help"],
        "advisor_contact": ["academic_advising", "faculty_admin"],
        "appeal_guidance": ["academic_advising", "faculty_admin"],
        "registration_help": ["faculty_admin", "academic_advising"],
        "programme_modules": ["academic_advising", "faculty_admin"],
        "emotional_distress": ["student_counselling"],
        "general_faq": ["academic_advising"],
        "unknown": ["academic_advising"],
    }
    return [SUPPORT_SERVICES[key] for key in mapping.get(intent, ["academic_advising"])]


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    step = max(chunk_size - overlap, 1)
    return [cleaned[i : i + chunk_size] for i in range(0, len(cleaned), step)]


def extract_pdf_chunks(path: Path) -> list[dict]:
    chunks = []
    document = fitz.open(path)
    for page_index in range(document.page_count):
        page_text = document.load_page(page_index).get_text("text")
        for chunk in chunk_text(page_text):
            chunks.append(
                {
                    "text": chunk,
                    "source": path.name,
                    "page": page_index + 1,
                }
            )
    return chunks


def extract_text_chunks(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [
        {"text": chunk, "source": path.name, "page": 1} for chunk in chunk_text(text)
    ]


def get_file_manifest(doc_dir: Path) -> tuple[tuple[str, float, int], ...]:
    manifest: list[tuple[str, float, int]] = []
    for path in sorted(list(doc_dir.glob("*.pdf")) + list(doc_dir.glob("*.txt"))):
        stat = path.stat()
        manifest.append((path.name, stat.st_mtime, stat.st_size))
    return tuple(manifest)


@st.cache_data(show_spinner=False)
def build_index(doc_dir: str, manifest: tuple[tuple[str, float, int], ...]) -> dict:
    base_dir = Path(doc_dir)
    chunks: list[dict] = []
    for path in sorted(base_dir.glob("*.pdf")):
        chunks.extend(extract_pdf_chunks(path))
    for path in sorted(base_dir.glob("*.txt")):
        chunks.extend(extract_text_chunks(path))

    texts = [chunk["text"] for chunk in chunks]
    if not texts:
        return {"chunks": [], "vectorizer": None, "matrix": None}

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    return {"chunks": chunks, "vectorizer": vectorizer, "matrix": matrix}


def retrieve_chunks(query: str, index: dict, top_k: int = 4, min_score: float = 0.1) -> list[dict]:
    if not index.get("chunks") or index.get("matrix") is None:
        return []
    vectorizer: TfidfVectorizer = index["vectorizer"]
    matrix = index["matrix"]
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(matrix, query_vec).ravel()
    top_indices = scores.argsort()[::-1][:top_k]
    results = []
    for idx in top_indices:
        if scores[idx] < min_score:
            continue
        entry = dict(index["chunks"][idx])
        entry["score"] = float(scores[idx])
        results.append(entry)
    return results


def format_sources(chunks: list[dict]) -> list[str]:
    sources: list[str] = []
    for chunk in chunks:
        label = f"{chunk['source']} p.{chunk['page']}"
        if label not in sources:
            sources.append(label)
    return sources


def normalize_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    return []


def parse_llm_json(text: str) -> dict | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def build_template_response(
    intent: str,
    module_code: str | None,
    faq_hit: dict | None = None,
    context_note: str | None = None,
) -> tuple[dict, list[str], str]:
    sources: list[str] = []

    if intent == "emotional_distress":
        short_answer = (
            "I am sorry you are feeling this way. You do not have to handle it alone."
        )
        what_means = (
            "Support is available through student counselling services, and it is okay to ask for help."
        )
        what_check = [
            "Whether your campus has a counselling office or student wellness centre.",
            "Any urgent support numbers listed by your university.",
        ]
        next_steps = [
            "Contact student counselling and request an appointment.",
            "If you feel unsafe right now, contact local emergency services immediately.",
        ]
    elif intent == "pass_calculation":
        short_answer = (
            "I can help you calculate pass scenarios, but I need a few details first."
        )
        what_means = (
            "Pass rules differ by module and faculty, so the exact answer depends on the official rules."
        )
        what_check = [
            "Module code and faculty.",
            "Assessment weights (tests, exams, assignments).",
            "Marks already received and remaining assessments.",
            "Minimum pass rules or subminimum requirements.",
        ]
        next_steps = [
            "Share those details and I will calculate scenarios.",
            "Confirm any final decision with your academic advisor.",
        ]
    elif intent == "failed_module":
        module_text = module_code or "the module"
        short_answer = (
            f"Failing {module_text} can affect progression and prerequisites, "
            "so the next step is to check the programme rules and speak to an academic advisor."
        )
        what_means = (
            "Your options (repeat, supplementary, reassessment) depend on official faculty rules "
            "and when the module is offered again."
        )
        what_check = [
            "Whether the module is a prerequisite for upcoming modules.",
            "Whether it is offered next semester or only next year.",
            "Eligibility for supplementary or reassessment opportunities.",
            "Progression rules in your faculty rulebook.",
        ]
        next_steps = [
            "Find the faculty rulebook or module guide for your programme.",
            "Contact your programme or faculty advisor with your student number and final mark.",
            "Ask about repeat or supplementary options and the impact on your study plan.",
        ]
    elif intent == "module_prerequisite":
        module_text = module_code or "the module"
        short_answer = (
            f"Prerequisites for {module_text} are defined in the official module guide or faculty rulebook."
        )
        what_means = (
            "You must meet prerequisite rules before registering, so confirm the official source."
        )
        what_check = [
            "Module guide or faculty rulebook for prerequisites.",
            "Programme progression rules tied to the module.",
        ]
        next_steps = [
            "Check the module guide for prerequisite information.",
            "Confirm with your academic advisor before registration.",
        ]
    elif intent == "tutorial_support":
        short_answer = (
            "Tutorial and A_STEP support can help you catch up on difficult modules."
        )
        what_means = "Support availability depends on the module and faculty."
        what_check = [
            "Whether your module is supported by A_STEP or tutorials this term.",
            "Your faculty’s tutorial timetable and registration process.",
        ]
        next_steps = [
            "Ask your faculty or CTL which modules are supported.",
            "Register for the relevant tutorial sessions.",
        ]
    elif intent == "writing_support":
        short_answer = "The Write Site can help with academic writing and referencing."
        what_means = (
            "Writing support focuses on structure, clarity, and academic style, not just grammar."
        )
        what_check = [
            "Write Site consultation process and availability.",
            "Whether your assignment brief has specific writing guidelines.",
        ]
        next_steps = [
            "Book a Write Site consultation with your draft and assignment brief.",
            "Ask CTL for study skills support if you need help planning your work.",
        ]
    elif intent == "blackboard_help":
        short_answer = (
            "Blackboard access issues are usually resolved by checking your student login credentials."
        )
        what_means = (
            "If your password is incorrect, reset it first, then try Blackboard again."
        )
        what_check = [
            "Your student account username and password.",
            "Whether there is a campus notice about Blackboard downtime.",
        ]
        next_steps = [
            "Reset your password if needed, then retry Blackboard.",
            "Contact the ICT helpdesk if the issue persists.",
        ]
    elif intent == "advisor_contact":
        short_answer = (
            "For module or progression questions, the correct contact is usually your programme or faculty advisor."
        )
        what_means = (
            "Advisors can confirm official rules and guide you on the correct process."
        )
        what_check = [
            "Faculty or programme advisor contact details.",
            "Any faculty admin office responsible for module changes.",
        ]
        next_steps = [
            "Email your programme advisor with your student number and question.",
            "If unsure, contact the faculty admin office for the right contact.",
        ]
    elif intent == "appeal_guidance":
        short_answer = (
            "Appeal processes are handled by the faculty and require official documentation."
        )
        what_means = (
            "You may need to submit forms and supporting evidence within a set timeframe."
        )
        what_check = [
            "The official appeal policy in your faculty rulebook.",
            "Deadlines and required documents for appeals.",
        ]
        next_steps = [
            "Contact your faculty advisor or admin office for the correct appeal process.",
            "Prepare any supporting documents before submitting an appeal.",
        ]
    elif intent == "registration_help":
        short_answer = (
            "Module changes and registration questions must go through faculty administration."
        )
        what_means = (
            "Registration rules are formal and depend on your programme and prerequisites."
        )
        what_check = [
            "Registration deadlines and add/drop policies.",
            "Prerequisites for the modules you want to add or change.",
        ]
        next_steps = [
            "Contact your faculty admin office for the registration process.",
            "Confirm your plan with an academic advisor before changes.",
        ]
    elif intent == "programme_modules":
        short_answer = (
            "The modules for your programme depend on your specific degree, year level, and faculty requirements."
        )
        what_means = (
            "Each programme has a structured curriculum with required and elective modules. "
            "Your official module list is found in the programme guide or rulebook."
        )
        what_check = [
            "Your exact programme name and year level.",
            "The official programme guide or faculty rulebook for your degree.",
            "Whether any modules are elective or core.",
        ]
        next_steps = [
            "Look up your programme in the faculty rulebook or student handbook.",
            "Contact your academic advisor with your student number and programme name.",
            "Ask your faculty admin office for your official module list.",
        ]
    else:
        short_answer = (
            "I can help, but I need a bit more detail to give a reliable answer."
        )
        what_means = (
            "Some questions depend on specific modules, faculties, or official rules."
        )
        what_check = [
            "Module code and faculty (if applicable).",
            "Any relevant dates, marks, or assessment weights.",
        ]
        next_steps = [
            "Share those details and I will respond with a clear action plan.",
            "Confirm any official decision with your academic advisor.",
        ]

    if faq_hit:
        short_answer = faq_hit["short_answer"]
        if faq_hit.get("details"):
            what_means = faq_hit["details"]
        intent = faq_hit["intent"]
        sources = faq_hit.get("sources", [])

    if context_note:
        what_means = f"{what_means} {context_note}"

    structured = {
        "short_answer": short_answer,
        "what_this_means": what_means,
        "what_to_check": what_check,
        "next_steps": next_steps,
        "human_verification": "Please confirm any official academic decision with your faculty or programme advisor.",
    }
    return structured, sources, intent


def build_llm_context(chunks: list[dict]) -> str:
    lines = []
    for idx, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[Source {idx}] {chunk['source']} p.{chunk['page']}\n{chunk['text']}"
        )
    return "\n\n".join(lines)


def generate_llm_structured(
    question: str,
    context: str,
    intent: str,
    module_code: str | None,
    services: list[dict],
    model_name: str,
) -> dict | None:
    client = get_groq_client()
    if not client:
        return None

    services_text = "; ".join(svc["name"] for svc in services)
    system_prompt = (
        "You are a university academic support assistant. Use ONLY the provided context. "
        "If the answer is not explicitly supported by the context, say that it is not found "
        "in the provided documents. Do not make final academic decisions. "
        "For programme module questions, list specific module codes and names from the context. "
        "Respond in JSON with keys: short_answer, what_this_means, what_to_check (list), "
        "next_steps (list), human_verification. Keep the language simple and student-friendly."
    )
    user_prompt = (
        f"Question: {question}\n"
        f"Intent: {intent}\n"
        f"Module code: {module_code or 'Not provided'}\n"
        f"Available support services: {services_text}\n"
        "Context:\n"
        f"{context}"
    )
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=700,
    )
    content = response.choices[0].message.content or ""
    return parse_llm_json(content)


def format_response(
    structured: dict,
    services: list[dict],
    sources: list[str],
    escalated: bool,
) -> str:
    short_answer = structured.get("short_answer", "").strip()
    what_means = structured.get("what_this_means", "").strip()
    what_check = normalize_list(structured.get("what_to_check", []))
    next_steps = normalize_list(structured.get("next_steps", []))
    human_verification = structured.get("human_verification", "").strip()

    if escalated:
        human_verification = (
            "This is a high-impact academic decision. "
            f"{human_verification or 'Please confirm with your faculty or programme advisor.'}"
        )

    services_line = "; ".join(f"{svc['name']} — {svc['description']}" for svc in services)
    sources_line = "; ".join(sources) if sources else "None yet (local knowledge base)"

    response = [
        f"**Short answer:** {short_answer}",
        "",
        f"**What this means:** {what_means}",
        "",
        "**What to check:**",
    ]
    response.extend([f"{idx}. {item}" for idx, item in enumerate(what_check, start=1)])
    response.append("")
    response.append("**Recommended next steps:**")
    response.extend([f"{idx}. {item}" for idx, item in enumerate(next_steps, start=1)])
    response.append("")
    response.append(f"**Support services:** {services_line}")
    response.append("")
    response.append(f"**Human verification:** {human_verification}")
    response.append("")
    response.append(f"**Sources used:** {sources_line}")
    return "\n".join(response)


def log_query(
    question: str,
    intent: str,
    module_code: str | None,
    escalated: bool,
    answer: str,
) -> None:
    file_exists = LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp",
                "question",
                "intent",
                "module_code",
                "escalated",
                "answer_summary",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
                "question": question,
                "intent": intent,
                "module_code": module_code or "",
                "escalated": "yes" if escalated else "no",
                "answer_summary": answer[:200],
            }
        )


def load_analytics() -> dict:
    if not LOG_FILE.exists():
        return {}
    intents = []
    with LOG_FILE.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            intents.append(row.get("intent", "unknown"))
    return dict(Counter(intents))


def process_question(text: str, index_data: dict, model_name: str) -> str:
    intent = detect_intent(text)
    module_code = detect_module_code(text)
    escalated = is_escalation(text)
    faq_hit = find_best_faq(text)

    if faq_hit:
        structured, sources, intent = build_template_response(intent, module_code, faq_hit=faq_hit)
    else:
        chunks = retrieve_chunks(text, index_data)
        sources = format_sources(chunks)
        services = support_services_for_intent(intent)

        if intent in {"emotional_distress", "pass_calculation"}:
            structured, _, intent = build_template_response(intent, module_code)
        elif not chunks:
            structured, _, intent = build_template_response(
                intent,
                module_code,
                context_note="Based on the available documents, I could not find a direct answer yet.",
            )
        else:
            context = build_llm_context(chunks)
            structured = generate_llm_structured(
                question=text,
                context=context,
                intent=intent,
                module_code=module_code,
                services=services,
                model_name=model_name,
            )
            if not structured:
                structured, _, intent = build_template_response(
                    intent,
                    module_code,
                    context_note="Based on the available documents, I could not generate a direct answer.",
                )

    services = support_services_for_intent(intent)
    response = format_response(structured, services, sources, escalated)
    log_query(text, intent, module_code, escalated, response)
    return response


ensure_docs_dir()
manifest = get_file_manifest(DOCS_DIR)

st.set_page_config(page_title="UFS Academic Advisor Assistant", page_icon="🎓")
st.title("UFS Academic Advisor Assistant")
st.caption(
    "Guidance only. Official academic decisions must be confirmed with your faculty or programme advisor."
)

with st.sidebar:
    st.subheader("Knowledge base")
    st.write(f"Folder: {DOCS_DIR}")
    st.write(f"Documents found: {len(manifest)} (PDF/TXT)")
    st.info("Place approved rulebook PDFs in the Books folder, then click Reindex documents.")
    if st.button("Reindex documents"):
        st.cache_data.clear()
        st.success("Reindexing will run on the next interaction.")

    st.subheader("AI settings")
    model_name = st.selectbox("Groq model", AVAILABLE_MODELS, index=0)
    if get_api_key():
        st.success("Groq API key detected.")
    else:
        st.warning("Set GROQ_API_KEY to enable AI answers.")

    st.subheader("Status")
    if st.button("Clear chat"):
        st.session_state.messages = []
    with st.expander("Local analytics (anonymised)"):
        analytics = load_analytics()
        if analytics:
            for key, count in sorted(analytics.items(), key=lambda item: item[1], reverse=True):
                st.write(f"{key}: {count}")
        else:
            st.write("No questions logged yet.")

index_data = build_index(str(DOCS_DIR), manifest)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

st.subheader("Suggested questions")
columns = st.columns(3)
for index, suggestion in enumerate(SUGGESTED_QUESTIONS):
    column = columns[index % 3]
    if column.button(suggestion):
        st.session_state.pending_question = suggestion

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

pending = st.session_state.pending_question
if pending:
    st.session_state.messages.append({"role": "user", "content": pending})
    assistant_reply = process_question(pending, index_data, model_name)
    st.session_state.messages.append({"role": "assistant", "content": assistant_reply})
    st.session_state.pending_question = None

user_input = st.chat_input("Ask a question about modules, support, or Blackboard...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    assistant_reply = process_question(user_input, index_data, model_name)
    st.session_state.messages.append({"role": "assistant", "content": assistant_reply})
