import pytest

from examples.single_node_workflow import GatedEchoModel, ModelGate, echo_definition
from workflow_runtime import RuntimePolicies


@pytest.fixture
def single_topic():
    gate = ModelGate()
    policies = RuntimePolicies(model_factory=lambda name: GatedEchoModel(gate=gate))
    return echo_definition(), policies, gate
