import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()


def load_skill_prompt(skill_filename: str) -> str:
    """
    Loads markdown skill instructions directly from the skills/ directory.
    """
    workspace_root = Path(__file__).resolve().parent.parent
    skill_path = workspace_root / "skills" / skill_filename

    if not skill_path.exists():
        raise FileNotFoundError(f"Skill file not found at: {skill_path}")

    return skill_path.read_text(encoding="utf-8")


def get_openai_client():
    """
    Initializes OpenAI client with API key from .env, wrapped with LangSmith
    for automatic LLM prompt, token, latency, and cost tracing.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_openai_api_key_here":
        raise ValueError(
            "OPENAI_API_KEY is missing or contains placeholder! "
            "Please paste your real OpenAI API key in the .env file."
        )
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    try:
        from langsmith.wrappers import wrap_openai
        return wrap_openai(client)
    except ImportError:
        return client
