# Student-Advisor_Assistent

An AI-powered academic support assistant for university students. This Streamlit app helps students navigate academic challenges, understand progression rules, access support services, and get guidance on module choices.

## Features

- **Smart Intent Detection**: Identifies student questions about failed modules, programme requirements, academic support, and more
- **RAG-Powered Responses**: Retrieves relevant information from local rulebook PDFs using TF-IDF similarity
- **Groq LLM Integration**: Generates structured, safe, student-friendly guidance with built-in guardrails
- **Module Code Recognition**: Automatically detects module codes in questions
- **Support Service Routing**: Recommends relevant support services (CTL, A_STEP, Write Site, etc.)
- **Anonymized Analytics**: Tracks question patterns to help CTL understand student challenges
- **Human Verification Always**: Every response includes guidance to confirm decisions with an academic advisor

## Supported Question Types

- "I failed a module. What now?"
- "I got 42% in my test. Can I still pass?"
- "What modules do I need for Computer Information Systems, 2nd year?"
- "I need tutoring/writing/Blackboard help"
- "Who do I contact about changing modules?"
- And more...

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set your Groq API key:
   ```bash
   export GROQ_API_KEY="your-api-key-here"
   ```

4. Place approved UFS rulebook PDFs in the `Books` folder

## Usage

```bash
streamlit run Main.py
```

Then open http://localhost:8501 in your browser.

## Folder Structure

```
Advisor_Assistant/
├── Main.py                 # Main Streamlit app
├── requirements.txt        # Python dependencies
├── Books/                  # Knowledge base (place PDFs here)
├── student_queries.csv     # Anonymized query logs
└── README.md
```

## Architecture

- **Frontend**: Streamlit web app
- **Backend**: Python with TF-IDF retrieval + Groq LLM
- **Knowledge Base**: Local PDF/TXT documents (rulebooks, FAQs, support info)
- **Storage**: CSV logs for analytics

## Safety Features

- No student login required (privacy-first)
- No official academic decisions made by the AI
- All answers include human verification requirement
- Citations/sources for every answer
- Escalation routing for high-impact questions
- Mental health concerns routed to professional support

## Future Enhancements

- Supabase pgvector integration for larger knowledge bases
- Student-specific personalised guidance (with proper permissions)
- Webhook integrations with CTL systems
- Admin dashboard for CTL staff
- n8n automation for escalations and weekly reports

## License

Internal UFS use only.
