"""API routes for triggering automated workflows."""

from fastapi import APIRouter, HTTPException

from app.models.schemas import WorkflowRunRequest, WorkflowRunResponse
from app.services.workflow_service import run_workflow, WORKFLOWS

router = APIRouter()


@router.get("/")
def list_workflows():
    """List available automated workflows."""
    return {"available_workflows": list(WORKFLOWS.keys())}


@router.post("/run", response_model=WorkflowRunResponse)
def run(request: WorkflowRunRequest):
    """Run an automated workflow (e.g. auto_tag, digest, related_links)."""
    try:
        result = run_workflow(request.workflow, request.params)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return WorkflowRunResponse(workflow=request.workflow, status="completed", result=result)
