"""Dev API for batch jobs."""

from fastapi import APIRouter, HTTPException, Request

from snug.domain.llm import LLMRequest
from snug.jobs.models import Job, JobState
from snug.jobs.repository import JobRepository
from snug.providers.config import ConfigError, ProvidersConfig

router = APIRouter(prefix="/api")


def _repo(request: Request) -> JobRepository:
    return request.app.state.jobs


@router.post("/requests/batch", status_code=202)
async def queue_batch(body: LLMRequest, request: Request) -> dict[str, str]:
    providers: ProvidersConfig = request.app.state.providers
    try:
        endpoint = providers.check_model(body.provider, body.model)
        endpoint.api_key()
    except ConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not endpoint.capabilities.batch:
        detail = f"endpoint {body.provider!r} does not support batch"
        raise HTTPException(status_code=400, detail=detail)
    job = await _repo(request).enqueue(body)
    return {"id": job.id}


@router.get("/jobs")
async def list_jobs(request: Request, state: JobState | None = None) -> list[Job]:
    return await _repo(request).list(state)


@router.post("/jobs/flush")
async def flush(request: Request) -> dict[str, int]:
    await request.app.state.worker.flush()
    return {"still_queued": len(await _repo(request).queued())}


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> Job:
    job = await _repo(request).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    return job


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, request: Request) -> Job:
    """Cancels locally. A submitted batch keeps running at the provider."""
    repo = _repo(request)
    cancelled = await repo.cancel(job_id)
    job = await repo.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    if not cancelled:
        raise HTTPException(status_code=409, detail=f"job is already {job.state.value}")
    return job
