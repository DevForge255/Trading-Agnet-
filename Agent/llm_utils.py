import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()


def load_skill_prompt(skill_filename: str) -> str:
    """
    Loads markdown skill instructions from the Redis Skill Cache (falls back to
    in-memory / filesystem on cache miss).
    """
    from skill_cache import get_skill_from_cache
    return get_skill_from_cache(skill_filename)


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
