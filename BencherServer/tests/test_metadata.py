"""Tests for the front door's get_benchmark_metadata endpoint."""

import grpc
import pytest
from bencherscaffold.client import BencherClient
from bencherscaffold.protoclasses.bencher_pb2 import (
    BenchmarkMetadataRequest,
    BenchmarkType,
    ConstraintType,
)
from bencherserver.main import build_server
from bencherserver.server import BencherServer, metadata_from_registry_entry
from grpc_harness import front_door

REGISTRY = {
    "plain": {
        "port": 50054,
        "dimensions": 2,
        "type": "purely_continuous",
        "objectives": [{"name": "f0"}],
    },
    "constrained": {
        "port": 50054,
        "dimensions": 124,
        "type": "purely_continuous",
        "objectives": [
            {"name": "f0", "reference_point_coordinate": -1.5},
            {"name": "f1", "reference_point_coordinate": -1.0},
        ],
        "constraints": [
            {"name": "g0", "type": "inequality", "upper": 0.0},
            {"name": "h0", "type": "equality", "lower": -0.01, "upper": 0.01},
        ],
        "stochastic": True,
    },
    "integer-io": {
        "port": 50060,
        "dimensions": None,
        "type": "purely_integer",
        "objectives": [{"name": "f0"}],
    },
}


class TestMetadataFromRegistryEntry:
    def test_defaults_for_unconstrained_deterministic_entry(self):
        metadata = metadata_from_registry_entry("plain", REGISTRY["plain"])
        assert metadata.name == "plain"
        assert metadata.dimensions == 2
        assert metadata.type == BenchmarkType.PURELY_CONTINUOUS
        assert [o.name for o in metadata.objectives] == ["f0"]
        assert not metadata.objectives[0].HasField("reference_point_coordinate")
        assert len(metadata.constraints) == 0
        assert not metadata.stochastic

    def test_constraint_bounds_keep_explicit_presence(self):
        metadata = metadata_from_registry_entry("constrained", REGISTRY["constrained"])
        g0, h0 = metadata.constraints
        assert g0.type == ConstraintType.INEQUALITY
        assert g0.HasField("upper") and g0.upper == 0.0
        assert not g0.HasField("lower")
        assert h0.type == ConstraintType.EQUALITY
        assert h0.HasField("lower") and h0.lower == -0.01
        assert h0.HasField("upper") and h0.upper == 0.01
        assert metadata.objectives[0].HasField("reference_point_coordinate")
        assert metadata.objectives[0].reference_point_coordinate == -1.5
        assert metadata.objectives[1].HasField("reference_point_coordinate")
        assert metadata.objectives[1].reference_point_coordinate == -1.0
        assert metadata.stochastic

    def test_null_dimensions_is_absent_and_integer_type_maps(self):
        metadata = metadata_from_registry_entry("integer-io", REGISTRY["integer-io"])
        assert not metadata.HasField("dimensions")
        assert metadata.type == BenchmarkType.PURELY_ORDINAL_INT


class TestGetBenchmarkMetadata:
    def test_in_process_known_name(self):
        server = BencherServer(registry=REGISTRY)
        metadata = server.get_benchmark_metadata(BenchmarkMetadataRequest(name="plain"))
        assert metadata.name == "plain"
        assert metadata.dimensions == 2

    def test_in_process_unknown_name_raises_key_error(self):
        server = BencherServer(registry=REGISTRY)
        with pytest.raises(KeyError, match="not found"):
            server.get_benchmark_metadata(BenchmarkMetadataRequest(name="unknown"))

    def test_over_grpc(self):
        server = BencherServer(registry=REGISTRY)
        with front_door(server) as port:
            client = BencherClient(
                address="127.0.0.1", port=port, max_retries=1, wait_time=0
            )
            try:
                metadata = client.get_benchmark_metadata("constrained")
                assert metadata.name == "constrained"
                assert len(metadata.constraints) == 2
                assert metadata.stochastic

                with pytest.raises(grpc.RpcError) as excinfo:
                    client.get_benchmark_metadata("unknown")
                assert excinfo.value.code() == grpc.StatusCode.NOT_FOUND
            finally:
                client.channel.close()
