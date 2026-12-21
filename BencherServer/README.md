# Bencher Server

## Benchmark Registry

`benchmark-registry.json` does two jobs. It tells the server which downstream service handles each benchmark name, and it is the source of the static metadata the server returns from `get_benchmark_metadata`. That call is answered from the registry directly, so it works even when a family service is down.

Each entry has these fields:

| Field | Required | Meaning |
|-------|----------|---------|
| `port` | yes | Port of the family service that evaluates the benchmark. |
| `host` | no | Host of that service. Defaults to `localhost`. |
| `dimensions` | yes | A positive integer, or `null` for dimension-agnostic benchmarks (`bbob-*`, `pbo-*`). |
| `type` | yes | One of `purely_continuous`, `purely_binary`, `purely_categorical`, `purely_ordinal_real`, `purely_ordinal_int`, `purely_integer`, `mixed`. |
| `objectives` | yes | One `{"name": ...}` per objective the benchmark reports, in order. Multi-objective benchmarks also set `reference_point_coordinate`, the objective's coordinate of the default hypervolume reference point, on every objective. Objectives are minimized. |
| `constraints` | no | One `{"name", "type", "lower", "upper"}` per constraint, in order. `type` is `inequality` or `equality`. A value `c` is feasible when `lower <= c <= upper`; an absent bound is unbounded on that side, but at least one must be set. An `equality` constraint sets both. Defaults to none. |
| `stochastic` | no | `true` if the benchmark is stochastic (with seeding performed via the `random_seed` parameter). Defaults to `false`. |

Objective and constraint names must match what `evaluate_point` returns. Tier 0 (`tests/test_registry.py`) checks the rules above, and the e2e suite checks the names against real evaluations. Example:

```json
{
  "lasso-dna": {
    "port": 50053,
    "dimensions": 180,
    "type": "purely_continuous",
    "objectives": [{"name": "f0"}]
  },
  "gramacy": {
    "port": 50054,
    "dimensions": 2,
    "type": "purely_continuous",
    "objectives": [{"name": "f0"}],
    "constraints": [
      {"name": "g0", "type": "inequality", "upper": 0.0},
      {"name": "g1", "type": "inequality", "upper": 0.0}
    ]
  }
}
```

## Dual-Stack Bindings

The server binds to both IPv4 and IPv6 loopback addresses by default. To override, pass one or more `--listen-address` flags, for example:

```bash
uv run start-benchmark-service --listen-address 127.0.0.1 --listen-address ::1
```

Every benchmark service inherits from a dual-stack helper so the downstream gRPC ports are reachable through both stacks as well.
