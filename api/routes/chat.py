"""
PlantIQ AI Brain - API Route: Advisor Chat
"""
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from api.dependencies import chat_rate_limit
from security.ai_security import ai_security
from security.jwt_validator import CurrentUser, _extract_bearer_token
from security.rbac import require_permission
from security.tenant_isolation import resolve_effective_nursery
from services.chat_service import chat_service

router = APIRouter(prefix="/api/ai", tags=["Advisor Chat"])


class ChatRequest(BaseModel):
    query: str
    nursery_id: Optional[str] = None


@router.post("/chat", dependencies=[Depends(chat_rate_limit())])
async def chat_with_advisor(
    request: ChatRequest,
    http_request: Request,
    nursery_id: Optional[str] = Query(None, description="Fallback nursery_id from URL params"),
    user: CurrentUser = Depends(require_permission("chat:use")),
) -> Dict[str, Any]:
    """
    Expert Advisor Chatbot.
    Ask questions about plant health, water, workers, or system status in plain language.
    """
    cleaned_query = ai_security.sanitize_chat_input(request.query).strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    resolved_nursery_id = resolve_effective_nursery(request.nursery_id or nursery_id, user)
    token = _extract_bearer_token(http_request)

    response = chat_service.process_query(cleaned_query, resolved_nursery_id, token=token)
    return {
        "status": "success",
        "query": request.query,
        "nursery_id": resolved_nursery_id,
        "response": response,
    }
