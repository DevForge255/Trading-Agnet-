import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0").strip().strip('"').strip("'")
SKILL_KEY_PREFIX = "skill:"

# Module-level state (initialized once on agent startup via init_skill_cache)
_redis_client: Any = None
_memory_fallback_cache: Dict[str, str] = {}
_cache_initialized: bool = False


def _default_skills_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "skills"


def _normalize_skill_key(skill_filename: str) -> str:
    """
    Normalizes a skill filename/relative path to a consistent Redis key:
        'skill_3_execution_decision_engine.md' -> 'skill:skill_3_execution_decision_engine.md'
        'intraday/bearish.md'                  -> 'skill:intraday/bearish.md'
    """
    clean = skill_filename.strip().lstrip("/").replace("\\", "/")
    if clean.startswith(SKILL_KEY_PREFIX):
        return clean
    return f"{SKILL_KEY_PREFIX}{clean}"


def _connect_redis() -> Optional[Any]:
    """
    Attempts to connect and PING Redis using REDIS_URL.
    Returns connected Redis client, or None if Redis server is unavailable.
    """
    try:
        import redis
        client = redis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        return client
    except Exception as err:
        print(f"[Skill Cache Warning] Redis unavailable at '{REDIS_URL}': {err}")
        print("[Skill Cache Warning] Falling back to in-memory dictionary cache.")
        return None


def init_skill_cache(
    skills_dir: Optional[Path] = None,
    redis_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Startup Initializer:
    1. Connects to Redis (or accepts an injected Redis client for testing).
    2. Scans all `.md` skill files from the filesystem (`skills/` directory recursively).
    3. Preloads every skill into Redis as Key-Value pairs (`skill:<relative_path>` -> content)
       in a single pipeline batch, with an in-memory fallback mirror.
    """
    global _redis_client, _memory_fallback_cache, _cache_initialized

    base_dir = Path(skills_dir) if skills_dir else _default_skills_dir()
    if not base_dir.exists():
        raise FileNotFoundError(f"Skills directory not found at: {base_dir}")

    _redis_client = redis_client if redis_client is not None else _connect_redis()
    _memory_fallback_cache = {}

    skill_files = sorted(base_dir.rglob("*.md"))
    cached_keys: List[str] = []

    if _redis_client is not None:
        pipe = _redis_client.pipeline()
        for path in skill_files:
            rel_name = path.relative_to(base_dir).as_posix()
            key = _normalize_skill_key(rel_name)
            content = path.read_text(encoding="utf-8")
            pipe.set(key, content)
            _memory_fallback_cache[key] = content
            cached_keys.append(key)
        pipe.execute()
        backend = "redis"
        print(f"[Skill Cache] Redis initialized ({REDIS_URL}). Cached {len(cached_keys)} skills as KV pairs.")
    else:
        for path in skill_files:
            rel_name = path.relative_to(base_dir).as_posix()
            key = _normalize_skill_key(rel_name)
            content = path.read_text(encoding="utf-8")
            _memory_fallback_cache[key] = content
            cached_keys.append(key)
        backend = "memory_fallback"
        print(f"[Skill Cache] In-memory fallback initialized. Cached {len(cached_keys)} skills.")

    _cache_initialized = True
    return {
        "backend": backend,
        "cached_count": len(cached_keys),
        "keys": cached_keys,
    }


def get_skill_from_cache(skill_filename: str, skills_dir: Optional[Path] = None) -> str:
    """
    Retrieves a skill prompt by key:
      1. Redis KV lookup (O(1), zero disk I/O)
      2. In-memory fallback cache lookup
      3. Cache-miss fallback: reads from disk once and writes back to Redis + memory
    """
    key = _normalize_skill_key(skill_filename)

    # 1. Try Redis first
    if _redis_client is not None:
        try:
            cached = _redis_client.get(key)
            if cached is not None:
                return cached
        except Exception as err:
            print(f"[Skill Cache Warning] Redis read failed for '{key}': {err}")

    # 2. Try in-memory mirror
    if key in _memory_fallback_cache:
        return _memory_fallback_cache[key]

    # 3. Cache miss -> read from filesystem once and populate cache
    base_dir = Path(skills_dir) if skills_dir else _default_skills_dir()
    rel_path = key[len(SKILL_KEY_PREFIX):]
    skill_path = base_dir / rel_path
    if not skill_path.exists():
        raise FileNotFoundError(f"Skill file not found at: {skill_path}")

    content = skill_path.read_text(encoding="utf-8")
    _memory_fallback_cache[key] = content
    if _redis_client is not None:
        try:
            _redis_client.set(key, content)
        except Exception:
            pass
    return content


def list_cached_skills() -> List[str]:
    """
    Returns all cached skill keys (without the 'skill:' prefix) for the Skill Router.
    """
    if _redis_client is not None:
        try:
            keys = sorted(_redis_client.keys(f"{SKILL_KEY_PREFIX}*"))
            return [k[len(SKILL_KEY_PREFIX):] for k in keys]
        except Exception:
            pass
    return sorted(k[len(SKILL_KEY_PREFIX):] for k in _memory_fallback_cache.keys())
