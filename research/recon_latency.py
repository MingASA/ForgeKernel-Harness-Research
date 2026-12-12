"""Opt-in diagnostic for coarse WSL stat timestamps, pytest -p research.recon_latency.

Only delay a mock agent before a filesystem write. No artifact, comparison,
verdict, time source or test expectation is edited.
"""

import time
from functools import wraps

import pytest


@pytest.fixture(autouse=True)
def mock_turn_delay(request, monkeypatch):
    if request.module.__name__.split(".")[-1] != "test_loop_driver":
        return
    backend = request.module.FakeBackend
    actual = backend.run_agent

    @wraps(actual)
    def delayed(self, prompt):
        if self.agent_outputs and callable(self.agent_outputs[0]):
            time.sleep(0.025)
        return actual(self, prompt)

    monkeypatch.setattr(backend, "run_agent", delayed)
