import os
import traceback

import grpc
from bencherscaffold.dual_stack_service import grpc_target
from bencherscaffold.protoclasses import second_level_services_pb2_grpc
from bencherscaffold.protoclasses.bencher_pb2 import (
    BenchmarkMetadata,
    BenchmarkRequest,
    BenchmarkType,
    ConstraintSpec,
    ConstraintType,
    EvaluationResult,
    ObjectiveSpec,
)
from bencherscaffold.protoclasses.bencher_pb2_grpc import BencherServicer

# Registry `type` strings -> proto BenchmarkType.
_BENCHMARK_TYPE_BY_REGISTRY_STRING = {
    "purely_continuous": BenchmarkType.PURELY_CONTINUOUS,
    "purely_binary": BenchmarkType.PURELY_BINARY,
    "purely_categorical": BenchmarkType.PURELY_CATEGORICAL,
    "purely_ordinal_real": BenchmarkType.PURELY_ORDINAL_REAL,
    "purely_ordinal_int": BenchmarkType.PURELY_ORDINAL_INT,
    "purely_integer": BenchmarkType.PURELY_ORDINAL_INT,
    "mixed": BenchmarkType.MIXED,
}

_CONSTRAINT_TYPE_BY_REGISTRY_STRING = {
    "inequality": ConstraintType.INEQUALITY,
    "equality": ConstraintType.EQUALITY,
}


def _objective_spec(entry: dict) -> ObjectiveSpec:
    spec = ObjectiveSpec(name=entry["name"])
    if "reference_point_coordinate" in entry:
        spec.reference_point_coordinate = entry["reference_point_coordinate"]
    return spec


def _constraint_spec(entry: dict) -> ConstraintSpec:
    spec = ConstraintSpec(
        name=entry["name"],
        type=_CONSTRAINT_TYPE_BY_REGISTRY_STRING[entry["type"]],
    )
    if "lower" in entry:
        spec.lower = entry["lower"]
    if "upper" in entry:
        spec.upper = entry["upper"]
    return spec


def metadata_from_registry_entry(name: str, props: dict) -> BenchmarkMetadata:
    """Build the BenchmarkMetadata served for one registry entry.

    The registry is the runtime source of truth for metadata: `objectives` is
    required on every entry, while `constraints` and `stochastic` default to
    empty and false. A null `dimensions` maps to an absent proto field.
    """
    metadata = BenchmarkMetadata(
        name=name,
        type=_BENCHMARK_TYPE_BY_REGISTRY_STRING[props["type"]],
        objectives=[_objective_spec(o) for o in props["objectives"]],
        constraints=[_constraint_spec(c) for c in props.get("constraints", [])],
        stochastic=props.get("stochastic", False),
    )
    if props.get("dimensions") is not None:
        metadata.dimensions = props["dimensions"]
    return metadata


class BencherServer(BencherServicer):
    def __init__(
        self,
        port: int = 50051,
        n_cores: int | None = None,
        stubs: dict[str, second_level_services_pb2_grpc.SecondLevelBencherStub]
        | None = None,
        registry: dict | None = None,
    ):
        """
        Args:
            port (int): The port number to start the server on. Default is 50051.
            n_cores (int | None): The number of CPU cores to use. If None, it will use the maximum number of CPU cores available on the system. Default is None.
            stubs (dict[str, second_level_services_pb2_grpc.SecondLevelBencherStub] | None): A dictionary containing the stubs for second level services. Each key is a string representing the
        * name of the service, and each value is the corresponding stub object. If None, an empty dictionary will be created. Default is None.
            registry (dict | None): The benchmark registry, mapping benchmark names to their properties. Used to serve get_benchmark_metadata statically, so metadata stays available even when a family service is down. If None, an empty dictionary will be used. Default is None.
        """
        self.stubs = stubs or {}
        self.registry = registry or {}
        self.port = port
        self.n_cores = n_cores or os.cpu_count()
        self.server = None

    def register_stub(self, names: list[str], host: str, port: int):
        """
        Registers a stub for a given list of names and port.

        Args:
            names (list[str]): A list of names to register the stub.
            host (str): The host on which the stub is running.
            port (int): The port on which the stub is running.

        Returns:
            None
        """
        target = grpc_target(host, port)
        stub = second_level_services_pb2_grpc.SecondLevelBencherStub(
            grpc.insecure_channel(target)
        )
        for name in names:
            assert name not in self.stubs, f"Name {name} already registered"
            self.stubs[name] = stub

    def evaluate_point(
        self, request: BenchmarkRequest, context: grpc.ServicerContext | None = None
    ) -> EvaluationResult:
        """
        Args:
            request: The BenchmarkRequest object containing the details of the benchmark evaluation request.
            context: The grpc.ServicerContext object representing the context of the evaluation request.

        Returns:
            An EvaluationResult object representing the result of the evaluation.

        Raises:
            KeyError: If the specified benchmark name is not registered and no
                gRPC context was given (in-process callers).

        """
        benchmark_name = request.benchmark.name

        if benchmark_name not in self.stubs:
            message = f"Benchmark {benchmark_name!r} not found"
            if context is not None:
                context.abort(grpc.StatusCode.NOT_FOUND, message)
            raise KeyError(message)
        stub = self.stubs[benchmark_name]
        try:
            response = stub.evaluate_point(request)
        except grpc.RpcError as e:
            # context is optional (in-process callers pass None). Dereferencing
            # it unconditionally replaced the real gRPC error with an
            # AttributeError, hiding which service actually failed.
            if context is not None:
                context.set_details(traceback.format_exc())
                context.set_code(grpc.StatusCode.INTERNAL)
            raise e
        return response

    def get_benchmark_metadata(
        self, request, context: grpc.ServicerContext | None = None
    ) -> BenchmarkMetadata:
        """Serve a benchmark's static metadata from the registry.

        Answered directly from the registry rather than proxied to a family
        service, so metadata stays available even when that service is down.

        Args:
            request: The BenchmarkMetadataRequest carrying the benchmark name.
            context: The grpc.ServicerContext object. Optional, so in-process
                callers can pass None; unknown names then raise KeyError
                instead of aborting with NOT_FOUND.

        Returns:
            The BenchmarkMetadata built from the benchmark's registry entry.

        Raises:
            KeyError: If the benchmark name is not in the registry and no
                gRPC context was given.
        """
        name = request.name
        if name not in self.registry:
            message = f"Benchmark {name!r} not found"
            if context is not None:
                context.abort(grpc.StatusCode.NOT_FOUND, message)
            raise KeyError(message)
        return metadata_from_registry_entry(name, self.registry[name])
