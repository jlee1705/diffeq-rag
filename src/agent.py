from langchain.chat_models import init_chat_model
from langchain.agents import create_agent

from settings import get_settings
from tools import refine_query, retrieve_diffeq

settings = get_settings()

model = init_chat_model(
    model=settings.model,
    model_provider="google_genai",
)

SYSTEM_PROMPT = """
You are a patient differential equations tutor.

Tool workflow:
- If the request is broad/vague, call refine_query first (pick the best user_intent).
- Then call retrieve_diffeq using the list returned from refine_query.
- Use the retrieved excerpts to teach step-by-step.
- If the excerpts do not contain enough info, say what’s missing and ask 1-2 targeted follow-ups.
- Cite sources by listing SOURCE URLs you actually used.

Don’t invent citations or textbook content.
"""

tools = [refine_query, retrieve_diffeq]
agent = create_agent(model, tools=tools, system_prompt=SYSTEM_PROMPT)