"""Authenticated returns workspace. Actor identity always comes from the bearer token."""

from typing import Annotated, Literal
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.config import config
from app.services import commerce_gateway as commerce
from app.services import returns
from app.services.commerce_skills import SALES, discover

router = APIRouter(prefix="/returns")
bearer = HTTPBearer(auto_error=False)


def current_actor(
    credential: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> returns.Principal:
    if credential is None:
        raise HTTPException(401, "请使用售后访问凭证", headers={"WWW-Authenticate": "Bearer"})
    return returns.identity(credential.credentials)


Actor = Annotated[returns.Principal, Depends(current_actor)]


class Application(BaseModel):
    order_id: str = Field(min_length=1, max_length=80)
    task_id: UUID | None = None
    reason: Literal["quality", "unwanted"]


class Review(BaseModel):
    decision: Literal["approved", "rejected"]


@router.get("/workspace")
def workspace(actor: Actor):
    if config.commerce_url:
        return {**commerce.call(actor, "GET", "workspace"), "skills": discover(actor.role)}
    return {"role": actor.role, "subject": actor.subject, "cases": returns.list_cases(actor)}


@router.post("/cases")
def prepare(body: Application, actor: Actor):
    if config.commerce_url:
        return commerce.run_intake(actor, body.order_id.strip(), body.reason, body.task_id)
    return returns.prepare(actor, body.order_id.strip(), body.reason)


@router.get("/cases/{run_id}")
def detail(run_id: str, actor: Actor):
    if config.commerce_url:
        return commerce.call(actor, "GET", "refunds/" + quote(run_id, safe=""))
    return returns.case_detail(actor, run_id)


@router.post("/cases/{run_id}/confirm")
def confirm(run_id: str, actor: Actor):
    if config.commerce_url:
        return commerce.call(actor, "POST", "refunds/" + quote(run_id, safe="") + "/confirm")
    return returns.transition(actor, run_id, "submitted")


@router.post("/cases/{run_id}/review")
def review(run_id: str, body: Review, actor: Actor):
    if config.commerce_url:
        return commerce.call(
            actor, "POST", "refunds/" + quote(run_id, safe="") + "/review", body=body.model_dump()
        )
    return returns.transition(actor, run_id, body.decision)


@router.get("/tasks/{task_id}/trajectory")
def task_trajectory(task_id: UUID, actor: Actor):
    if not config.commerce_url:
        raise returns.CaseError(404, "未启用任务轨迹")
    return commerce.trajectory(actor, task_id)


@router.get("/sales")
def sales(dimension: Literal["category", "status"], actor: Actor):
    if not config.commerce_url:
        raise returns.CaseError(503, "Java 业务服务未启用")
    returns.require_role(actor, SALES.role)
    return commerce.call(actor, "GET", SALES.tools[0], params={"dimension": dimension})


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1600)
    runtime: Literal["python", "java"] = "python"


@router.post("/assistant")
async def assistant(body: Question, actor: Actor):
    import asyncio

    from app.agents.commerce_assistant import CommerceAssistant

    if not config.commerce_url:
        raise returns.CaseError(503, "Java 业务服务未启用")
    if body.runtime == "java":
        return await asyncio.to_thread(
            commerce.call, actor, "POST", "agent/order", body={"question": body.question}
        )
    if not config.dashscope_api_key:
        raise returns.CaseError(503, "尚未配置模型凭证")
    try:
        async with asyncio.timeout(config.agent_timeout_seconds):
            result = await CommerceAssistant(actor).run(body.question)
    except TimeoutError as exc:
        raise returns.CaseError(504, "模型运行超时") from exc
    if not result["answer"]:
        raise returns.CaseError(502, "模型未生成回答")
    return result
