# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime FPM subscriber discovery and planner observations."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import dynamo.llm
from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    ScheduledRequestMetrics,
    encode,
)
from dynamo.planner.environment.metrics_provider.runtime_provider import (
    RuntimeFpmProvider,
)
from dynamo.planner.environment.state import DeploymentState
from dynamo.planner.monitoring.worker_info import WorkerInfo

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


class _FakeSubscriber:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.closed = False

    def start_tracking(self, **_kwargs):
        pass

    def shutdown(self):
        self.closed = True


def _provider(state: DeploymentState, role: str) -> RuntimeFpmProvider:
    state_source = Mock()
    state_source.deployment_state.return_value = state
    namespace = Mock()
    namespace.runtime_namespace.return_value = "ns"
    runtime = Mock()
    runtime.endpoint.side_effect = lambda path: path
    return RuntimeFpmProvider(
        require_prefill=role == "prefill",
        require_decode=role == "decode",
        backend="vllm",
        model_name="test-model",
        runtime=runtime,
        state_source=state_source,
        namespace_source=namespace,
    )


def _subscriber(provider: RuntimeFpmProvider, role: str):
    return getattr(provider, f"_{role}_fpm_sub")


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["prefill", "decode"])
async def test_refresh_binds_once_worker_info_appears(role, monkeypatch):
    monkeypatch.setattr(dynamo.llm, "FpmEventSubscriber", _FakeSubscriber)
    state = DeploymentState()
    provider = _provider(state, role)

    await provider.async_init()
    assert _subscriber(provider, role) is None

    getattr(state, role).info = WorkerInfo(component_name="custom", endpoint="generate")
    await provider.refresh(state)

    assert _subscriber(provider, role).endpoint == "ns.custom.generate"


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["prefill", "decode"])
async def test_refresh_rebinds_only_when_the_worker_endpoint_changes(role, monkeypatch):
    monkeypatch.setattr(dynamo.llm, "FpmEventSubscriber", _FakeSubscriber)
    state = DeploymentState()
    getattr(state, role).info = WorkerInfo(component_name="custom", endpoint="generate")
    provider = _provider(state, role)

    await provider.async_init()
    first = _subscriber(provider, role)
    await provider.refresh(state)
    assert _subscriber(provider, role) is first

    provider._unjoined_workers[role] = ("worker-0",)
    getattr(state, role).info.endpoint = "infer"
    await provider.refresh(state)

    assert first.closed
    assert _subscriber(provider, role).endpoint == "ns.custom.infer"
    assert role not in provider._unjoined_workers


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["prefill", "decode"])
async def test_failed_rebind_does_not_keep_the_shut_down_subscriber(role, monkeypatch):
    monkeypatch.setattr(dynamo.llm, "FpmEventSubscriber", _FakeSubscriber)
    state = DeploymentState()
    getattr(state, role).info = WorkerInfo(component_name="custom", endpoint="generate")
    provider = _provider(state, role)
    await provider.async_init()
    provider.runtime.endpoint.side_effect = ValueError("invalid endpoint")
    getattr(state, role).info.endpoint = "infer"

    with pytest.raises(ValueError):
        await provider.refresh(state)

    assert _subscriber(provider, role) is None


def _gateway_provider(role, frames, engines):
    provider = RuntimeFpmProvider(
        require_prefill=role == "prefill",
        require_decode=role == "decode",
        backend="sglang",
        model_name="test-model",
        runtime=Mock(),
    )
    sub = Mock()
    sub.get_recent_stats_with_health.return_value = SimpleNamespace(
        snapshot={
            (worker, rank): encode(
                ForwardPassMetrics(
                    worker_id=worker,
                    dp_rank=rank,
                    counter_id=counter,
                    scheduled_requests=ScheduledRequestMetrics(
                        num_decode_requests=requests
                    ),
                )
            )
            for worker, rank, counter, requests in frames
        },
        unjoined_worker_ids=[],
        stale_rank_count=0,
        missing_rank_count=0,
    )
    sub.get_model_cards.return_value = {
        worker: json.dumps({"runtime_config": {"runtime_data": data}})
        for worker, data in engines.items()
    }
    setattr(provider, f"_{role}_fpm_sub", sub)
    return provider


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("reverse", [False, True])
def test_sglang_gateway_fpm_counts_each_engine_rank_once(role, reverse):
    engine_key = "dynamo.sglang.gateway_engine"
    frames = [
        ("10", 0, 4, 2),
        ("11", 0, 3, 9),
        ("10", 1, 5, 12),
        ("11", 1, 6, 4),
        ("12", 0, 4, 10),
        ("13", 0, 4, 1),
    ]
    provider = _gateway_provider(
        role,
        reversed(frames) if reverse else frames,
        {
            "10": {engine_key: "node-a:42"},
            "11": {engine_key: "node-a:42"},
            "12": {engine_key: "node-b:42"},
            "13": {},
        },
    )
    obs = provider.collect_fpm()
    stats = getattr(obs, role)
    assert not obs.unavailable_reasons
    assert {
        key: (fpm.counter_id, fpm.scheduled_requests.num_decode_requests)
        for key, fpm in stats.items()
    } == {
        ("node-a:42", 0): (4, 2),
        ("node-a:42", 1): (6, 4),
        ("node-b:42", 0): (4, 10),
        ("13", 0): (4, 1),
    }
    assert all(key == (fpm.worker_id, fpm.dp_rank) for key, fpm in stats.items())


def test_sglang_gateway_fpm_waits_if_discovery_loses_a_worker_between_reads():
    provider = _gateway_provider(
        "decode", [("10", 0, 7, 2), ("11", 0, 7, 2)], {"10": {}}
    )
    obs = provider.collect_fpm()
    assert obs.decode is None
    assert obs.unavailable_reasons == {"decode": "worker_join_failure"}


def test_sglang_gateway_fpm_counts_a_fanned_out_frame_once():
    group = {"dynamo.sglang.gateway_engine": "node-a:42"}
    provider = _gateway_provider(
        "decode", [("10", 0, 7, 3), ("11", 0, 7, 3)], {"10": group, "11": group}
    )
    obs = provider.collect_fpm()
    assert not obs.unavailable_reasons
    assert list(obs.decode) == [("node-a:42", 0)]
    assert obs.decode[("node-a:42", 0)].scheduled_requests.num_decode_requests == 3


def test_non_gateway_backend_keeps_worker_identity_without_discovery_read():
    provider = _gateway_provider("decode", [("10", 0, 3, 1), ("11", 0, 7, 2)], {})
    provider.backend = "vllm"
    obs = provider.collect_fpm()
    assert list(obs.decode) == [("10", 0), ("11", 0)]
    assert not obs.unavailable_reasons
    provider._decode_fpm_sub.get_model_cards.assert_not_called()


@pytest.mark.parametrize(
    "card",
    [
        {},
        {"runtime_config": None},
        {"runtime_config": {}},
        {"runtime_config": {"runtime_data": None}},
        {"runtime_config": {"runtime_data": []}},
    ],
)
def test_sglang_unadvertised_gateway_keeps_worker_identity(card):
    provider = _gateway_provider("decode", [("10", 0, 7, 2)], {})
    provider._decode_fpm_sub.get_model_cards.return_value = {"10": json.dumps(card)}
    obs = provider.collect_fpm()
    assert set(obs.decode) == {("10", 0)}
    assert obs.decode[("10", 0)].worker_id == "10"
    assert not obs.unavailable_reasons


def test_sglang_invalid_gateway_identity_rejects_observation():
    provider = _gateway_provider(
        "decode", [("10", 0, 7, 2)], {"10": {"dynamo.sglang.gateway_engine": []}}
    )
    obs = provider.collect_fpm()
    assert obs.decode is None
    assert obs.unavailable_reasons == {"decode": "invalid_fpm"}


def test_sglang_gateway_fpm_preserves_existing_rank_health_gate():
    provider = _gateway_provider("decode", [("10", 0, 7, 2)], {"10": {}})
    sub = provider._decode_fpm_sub
    sub.get_recent_stats_with_health.return_value.missing_rank_count = 1
    obs = provider.collect_fpm()
    assert obs.decode is None
    assert obs.unavailable_reasons == {"decode": "missing_fpm"}
    sub.get_model_cards.assert_not_called()
