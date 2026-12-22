"""Self-hosted Roboflow Inference HTTP server without Docker (WSL2 / Linux), plus one stateful Workflow route.

Builds the same FastAPI app as the official server image. Started by start_edge_server.sh; binds to loopback only,
because the server has no authentication of its own.
"""
import os

from engine_sessions import EngineSessions
from inference.core.interfaces.http import http_api as _api
from inference.core.interfaces.http.http_api import HttpInterface
from inference.core.managers.base import ModelManager
from inference.core.registries.roboflow import RoboflowModelRegistry
from inference.models.utils import ROBOFLOW_MODEL_TYPES

model_registry = RoboflowModelRegistry(ROBOFLOW_MODEL_TYPES)
model_manager = ModelManager(model_registry=model_registry)
interface = HttpInterface(model_manager)
app = interface.app

# POST /workflows/run_stateful: same request, response, key handling and usage reporting as POST /workflows/run (which is unchanged), but block
# state survives between the frames of one video_identifier. See engine_sessions.py.


def _build_engine(specification: dict, api_key):
    params = _api.install_workflows_platform_bindings({
        "workflows_core.model_manager": _api.ModelManagerModelsProvider(model_manager),
        "workflows_core.api_key": api_key,
        "workflows_core.background_tasks": None,  # those belong to one request; sinks use the thread pool
        "workflows_core.thread_pool_executor": interface.shared_thread_pool_executor,
        "workflows_core.execution_observer": _api.UsageTrackingExecutionObserver(),
        "workflows_core.configuration": _api.server_workflows_configuration(),
    })
    _api.bind_image_codec(params)
    return _api.ExecutionEngine.init(
        workflow_definition=specification, init_parameters=params,
        max_concurrent_steps=_api.WORKFLOWS_MAX_CONCURRENT_STEPS, prevent_local_images_loading=True,
        executor=interface.shared_thread_pool_executor, step_error_handler=_api.resolve_step_error_handler())


sessions = EngineSessions(_build_engine, max_idle_s=float(os.environ.get("ONECAM_STATE_MAX_IDLE_S", "1.5")))


@app.post("/workflows/run_stateful", response_model=_api.WorkflowInferenceResponse)
@_api.with_route_exceptions
@_api.usage_collector("request")
def run_stateful(workflow_request: _api.WorkflowSpecificationInferenceRequest):
    workflow_request.api_key = _api.api_key_override(workflow_request.api_key)
    outputs = sessions.run(workflow_request.specification, workflow_request.inputs, workflow_request.api_key)
    outputs = _api.filter_out_unwanted_workflow_outputs(workflow_results=outputs,
                                                        excluded_fields=workflow_request.excluded_fields)
    return _api.orjson_response(response=_api.WorkflowInferenceResponse(outputs=outputs))


app.router.routes.insert(0, app.router.routes.pop())  # ahead of the package's catch-all routes
