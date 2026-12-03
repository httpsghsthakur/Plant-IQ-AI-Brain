from typing import Optional

from supabase import create_client, Client
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

# Initialize shared anonymous Supabase client
supabase: Optional[Client] = None

if config.SUPABASE_URL and config.SUPABASE_KEY:
    try:
        supabase = create_client(config.SUPABASE_URL, config.SUPABASE_KEY)
        print("[V] Supabase client initialized successfully")
    except Exception as e:
        print(f"[!] Failed to initialize Supabase client: {e}")
else:
    print("[!] SUPABASE_URL or SUPABASE_KEY not set in environment or config")


def get_supabase() -> Client:
    """Return the shared Supabase client, initializing lazily if config changed."""
    global supabase
    if not supabase:
        if config.SUPABASE_URL and config.SUPABASE_KEY:
            supabase = create_client(config.SUPABASE_URL, config.SUPABASE_KEY)
        else:
            raise ValueError(
                "Supabase client is not initialized. Please configure SUPABASE_URL and SUPABASE_KEY."
            )
    return supabase


def create_scoped_supabase(token: Optional[str] = None) -> Client:
    """
    Return an isolated Supabase client for a single request.

    Never mutates the shared singleton's PostgREST auth header when a user JWT
    is supplied, preventing cross-request credential bleed under concurrency.
    """
    if not token:
        return get_supabase()
    if not (config.SUPABASE_URL and config.SUPABASE_KEY):
        raise ValueError(
            "Supabase client is not initialized. Please configure SUPABASE_URL and SUPABASE_KEY."
        )
    client = create_client(config.SUPABASE_URL, config.SUPABASE_KEY)
    client.postgrest.auth(token)
    return client
