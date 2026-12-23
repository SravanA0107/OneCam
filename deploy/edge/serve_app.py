"""Self-hosted Roboflow Inference HTTP server without Docker (WSL2 / Linux), plus one stateful Workflow route.

Builds the same FastAPI app as the official server image. Started by start_edge_server.sh; binds to loopback only,
because the server has no authentication of its own.

start_edge_server.sh ends it together with the app. As a second safeguard it exits after ONECAM_IDLE_EXIT_S seconds without
a request (default 60, 0 = never). The app polls it during a session.
"""
import ctypes
import os
import signal
import threading
import time

# No core dumps of this process: they would contain camera pictures. PR_SET_DUMPABLE = 4.
ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
# End with start_edge_server.sh, also if that is killed. PR_SET_PDEATHSIG = 1.
ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0)

import code128
from engine_sessions import EngineSessions
from inference.core.interfaces.http import http_api as _api
from inference.core.interfaces.http.http_api import HttpInterface
from inference.core.managers.base import ModelManager
from inference.core.registries.roboflow import RoboflowModelRegistry
from inference.models.utils import ROBOFLOW_MODEL_TYPES

code128.install()
model_registry = RoboflowModelRegistry(ROBOFLOW_MODEL_TYPES)
model_manager = ModelManager(model_registry=model_registry)
interface = HttpInterface(model_manager)
app = interface.app

# POST /workflows/run_stateful: same request, response, key handling and usage reporting as POST /workflows/run (which is
# unchanged), but block state survives between the frames of one video_identifier. See engine_sessions.py.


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


class IdleExit:
    """ASGI wrapper that ends the process when nobody has used the server for a while."""

    def __init__(self, inner, limit_s: float) -> None:
        self.inner, self.limit_s, self.busy, self.last = inner, limit_s, 0, time.monotonic()
        if limit_s > 0:
            threading.Thread(target=self._watch, daemon=True).start()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.inner(scope, receive, send)
        self.busy += 1
        try:
            await self.inner(scope, receive, send)
        finally:
            self.busy -= 1
            self.last = time.monotonic()

    def _watch(self) -> None:
        while self.busy or time.monotonic() - self.last < self.limit_s:
            time.sleep(2)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(10)
        os._exit(0)


app = IdleExit(app, float(os.environ.get("ONECAM_IDLE_EXIT_S", "60")))
