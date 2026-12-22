# Bencher

[![PR checks](https://github.com/lpapenme/bencher/actions/workflows/pr-checks.yml/badge.svg?branch=main)](https://github.com/lpapenme/bencher/actions/workflows/pr-checks.yml)
[![Docker Build](https://github.com/lpapenme/bencher/actions/workflows/container_build.yml/badge.svg?branch=main)](https://github.com/lpapenme/bencher/actions/workflows/container_build.yml)
[![Docker Hub](https://img.shields.io/docker/image-size/gaunab/bencher/latest?logo=docker&label=image)](https://hub.docker.com/r/gaunab/bencher)
[![Python](https://img.shields.io/badge/python-3.8%20%7C%203.10%20%7C%203.11-blue?logo=python&logoColor=white)](#available-benchmarks)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2505.21321-b31b1b)](https://arxiv.org/abs/2505.21321)

Bencher is a lightweight benchmarking framework for black-box optimization designed to make *benchmark execution* simple
and reproducible, without forcing benchmark dependencies into your optimizer’s environment. It follows a client–server
architecture: benchmarks run in an isolated, containerized server, while optimizers communicate with the server through
a stable gRPC interface via a small Python client (`bencherscaffold`).

Each benchmark (or compatible benchmark group) is executed in its own dedicated Python environment, which avoids
dependency conflicts and makes it easy to mix benchmarks with different (and sometimes outdated) requirements. The
Bencher server can be deployed locally via Docker or on HPC systems via Singularity/Apptainer, enabling the same
benchmark setup across machines and runs. This repository contains the Bencher server and the benchmark implementations

* See the paper for details: https://arxiv.org/abs/2505.21321
* See this blogpost for an example of how you can integrate `bencher` in your
  workflow: https://leonard.papenmeier.io/2026/02/05/how-to-add-dozens-of-real-world-benchmarks-to-existing-code-within-five-minutes.html

# Docker Container

The Docker container can be pulled from the [Docker Hub](https://hub.docker.com/r/gaunab/bencher) or built locally.
It contains all benchmarks and dependencies and exposes the benchmark server via port 50051.
All service ports are configurable via environment variables (see [Port Configuration](#port-configuration)).

We give an exemplary usage of the Docker container in the [bencherclient](https://github.com/lpapenme/bencherclient)
repository.

```shell
pwd # /path/to/bencher
docker build -t bencher .
# always keep the container running, can be stopped with docker stop <container-id>
docker run -p 50051:50051 --restart always -d bencher:latest
```

**or**

```shell
docker pull gaunab/bencher:latest
# always keep the container running, can be stopped with docker stop <container-id>
docker run -p 50051:50051 --restart always -d gaunab/bencher:latest
```

## Port Configuration

Every service reads its listening port from an environment variable, falling back to the
built-in default when the variable is not set. Each service also accepts a `--port` / `-p`
CLI argument, which takes the highest priority.

**Priority**: CLI argument > environment variable > hardcoded default.

| Service               | Environment Variable  | Default Port |
|-----------------------|-----------------------|--------------|
| BencherServer         | `BENCHER_SERVER_PORT` | 50051        |
| LassoBenchmarks       | `BENCHER_LASSO_PORT`  | 50053        |
| NoDependencyBenchmark | `BENCHER_NODEP_PORT`  | 50054        |
| MaxSATBenchmarks      | `BENCHER_MAXSAT_PORT` | 50055        |
| EboBenchmarks         | `BENCHER_EBO_PORT`    | 50056        |
| MujocoBenchmarks      | `BENCHER_MUJOCO_PORT` | 50057        |
| SVMBenchmarks         | `BENCHER_SVM_PORT`    | 50058        |
| IOHBenchmarks         | `BENCHER_IOH_PORT`    | 50059        |
| BO4MobBenchmark       | `BENCHER_BO4MOB_PORT` | 50060        |
| BoTorchBenchmarks     | `BENCHER_BOTORCH_PORT` | 50061       |

The BencherServer (the main entry point for clients) also honours these variables when
connecting to the backend benchmark services, so changing a single variable is enough to
move a service to a different port.

## Host Configuration

Every service also accepts host or address overrides. For the benchmark services, use
`--listen-host` on the CLI or the matching `BENCHER_*_HOST` environment variable. For
`BencherServer`, use `--listen-address` on the CLI or `BENCHER_SERVER_HOST` in the
environment. As with ports, CLI arguments take precedence over environment variables,
which take precedence over the built-in defaults.

Environment variable values may contain either a single value or a comma-separated list.
Repeated CLI flags also work. Normal TCP hosts such as `127.0.0.1` or `[::]` are combined
with the configured port, while values starting with `unix:` are treated as complete gRPC
addresses and are used as-is.

| Service               | Environment Variable  | Default Host / Address |
|-----------------------|-----------------------|------------------------|
| BencherServer         | `BENCHER_SERVER_HOST` | `0.0.0.0,[::]`         |
| LassoBenchmarks       | `BENCHER_LASSO_HOST`  | `0.0.0.0,[::]`         |
| NoDependencyBenchmark | `BENCHER_NODEP_HOST`  | `0.0.0.0,[::]`         |
| MaxSATBenchmarks      | `BENCHER_MAXSAT_HOST` | `0.0.0.0,[::]`         |
| EboBenchmarks         | `BENCHER_EBO_HOST`    | `0.0.0.0,[::]`         |
| MujocoBenchmarks      | `BENCHER_MUJOCO_HOST` | `0.0.0.0,[::]`         |
| SVMBenchmarks         | `BENCHER_SVM_HOST`    | `0.0.0.0,[::]`         |
| IOHBenchmarks         | `BENCHER_IOH_HOST`    | `0.0.0.0,[::]`         |
| BO4MobBenchmark       | `BENCHER_BO4MOB_HOST` | `0.0.0.0,[::]`         |
| BoTorchBenchmarks     | `BENCHER_BOTORCH_HOST` | `0.0.0.0,[::]`        |

When the coordinating `BencherServer` connects to backend benchmark services, it also
honours the benchmark `BENCHER_*_HOST` variables. That keeps the target address aligned
with the benchmark service when you switch a benchmark from TCP to something like
`unix:/tmp/lasso.sock`.

### Docker example

```shell
# Move the client-facing BencherServer to port 60051 and expose it on the host
docker run \
  -e BENCHER_SERVER_PORT=60051 \
  -p 60051:60051 \
  --restart always -d bencher:latest
```

```shell
# Move both the BencherServer and the Lasso service to non-default ports
docker run \
  -e BENCHER_SERVER_PORT=60051 \
  -e BENCHER_LASSO_PORT=60053 \
  -p 60051:60051 \
  --restart always -d bencher:latest
```

```shell
# Switch the Lasso benchmark and BencherServer wiring to a Unix domain socket
docker run \
  -e BENCHER_LASSO_HOST=unix:/tmp/lasso.sock \
  --restart always -d bencher:latest
```

### Apptainer / Singularity example

```shell
# Pass environment variables via APPTAINERENV_ prefix
export APPTAINERENV_BENCHER_SERVER_PORT=60051
apptainer instance start container.sif bencher
```

```shell
# Or inline
APPTAINERENV_BENCHER_SERVER_PORT=60051 \
APPTAINERENV_BENCHER_LASSO_PORT=60053 \
  apptainer instance start container.sif bencher
```

# Apptainer / Singularity Container

You can build an Apptainer container from the Docker image:

```shell
Bootstrap: docker
From: gaunab/bencher:latest
Namespace:
Stage: build

%environment
    export LANG=C.UTF-8
    export PATH="/root/.local/bin:$PATH"

%post
    cd /opt
    git clone your-repo
    cd your-repo
    pip install bencherscaffold # you'll need bencherscaffold to call bencher
    pip install your-dependencies

%startscript
    bash -c "python3.11 /entrypoint.py"

%runscript
    bash -c "your-command-to-run-your-app"
```

This will create an Apptainer container with the Docker image `gaunab/bencher:latest` and the repository `your-repo`
with the dependencies `your-dependencies` installed.

## Usage

### Starting the instance

```shell
apptainer build container.sif your-apptainer-file
```

### Start the Apptainer instance

This starts all the benchmarks in the container (as defined in the `startscript` of the Apptainer file).

```shell
apptainer instance start container.sif your-instance-name
```

### Running multiple instances on the same host (HPC array jobs)

By default, `apptainer instance start` does **not** give each instance its own network
namespace — all instances on the same physical host share the host's network stack. Since
every benchmark service binds a fixed port (see [Port Configuration](#port-configuration)),
running more than one instance concurrently on the same node (e.g. multiple SLURM array
tasks landing on the same node) means their gRPC servers all listen on the *same* port (e.g. `50051`, `50057`, ...) at
once. A client connecting to `127.0.0.1:<port>` can then be
routed by the kernel to a **different instance's** server than the one it started. Since
gRPC calls have no deadline by default, a misrouted request just hangs forever instead of
erroring — this can look like a mysterious multi-day stall in a specific benchmark with no
corresponding error in any log.

Fix: pass `--net --network=none` to `apptainer instance start` so each instance gets its own
private network namespace (loopback-only, but fully isolated from every other instance on
the host):

```shell
apptainer instance start --fakeroot --net --network=none container.sif your-instance-name
```

Verified: two concurrent instances of the same container, both started with
`--net --network=none`, can each bind port `50051` independently with no error — the host's
own network view shows nothing on that port from either instance, confirming true isolation.
`--fakeroot` is required alongside `--net` on clusters where the user isn't in `/etc/subuid`
(root-mapped namespace mode already covers the network namespace creation).

### Run your command that depends on the benchmarks

This runs your command in the instance `your-instance-name` as defined in the `runscript` of the Apptainer file.

```shell
apptainer run instance://your-instance-name
```

### Evaluating a benchmark

We show how to run all benchmarks in the [`bencherclient`](https://github.com/lpapenme/bencherclient) repository.
You don't need to use this repository, it is mainly used to test the benchmarks.
The general setup to evaluate a benchmark is as follows.
First, install the [`bencherscaffold`](https://github.com/lpapenme/BencherScaffold) package:

```shell
pip install git+https://github.com/lpapenme/BencherScaffold
```

Then, you can use the following code to evaluate a benchmark:

```python
from bencherscaffold.client import BencherClient
from bencherscaffold.protoclasses.bencher_pb2 import Value, ValueType

# Create a client to communicate with the Bencher server
# By default, it connects to 127.0.0.1:50051
client = BencherClient()

# Create a list of values to evaluate
values = [Value(type=ValueType.CONTINUOUS, value=0.5) for _ in range(180)]
# The benchmark name is the name of the benchmark you want to evaluate
benchmark_name = 'lasso-dna'

# Evaluate the benchmark with the given values
# This will send the values to the server and return the result
# If the server is not running, it will raise an error
result = client.evaluate_point(
    benchmark_name=benchmark_name,
    point=values,
)
print(f"Result: {result}")
```

### Benchmark metadata and constraints

`get_benchmark_metadata` (bencherscaffold 0.7.1 and later) returns what is fixed
about a benchmark: its dimensions, type, objectives, constraints, and whether it is
stochastic. It does not change between calls, so fetch it once at the start of a run.

Evaluations report only raw constraint values. The bounds that decide feasibility are
in the metadata: a value `c` is feasible when `lower <= c <= upper`, and a bound that
is not set means unbounded on that side.

> [!IMPORTANT]
> Always check `HasField('lower')` and `HasField('upper')` before using a bound. An
> unset bound reads as `0.0` rather than raising an error, so skipping the check
> silently gives wrong feasibility results. For example, a constraint with only
> `upper = 5` would be treated as `0 <= c <= 5`.

To check whether a point is feasible:

```python
metadata = client.get_benchmark_metadata('gramacy')

point = [Value(type=ValueType.CONTINUOUS, value=0.5) for _ in range(metadata.dimensions)]
result = client.evaluate_point(benchmark_name='gramacy', point=point)

def is_feasible(spec, value):
    above_lower = not spec.HasField('lower') or value >= spec.lower
    below_upper = not spec.HasField('upper') or value <= spec.upper
    return above_lower and below_upper

values = {constraint.name: constraint.value for constraint in result.constraints}
feasible = all(is_feasible(spec, values[spec.name]) for spec in metadata.constraints)
```

`dimensions` is also unset for benchmarks that accept any dimension (`bbob-*`, `pbo-*`).
For multi-objective benchmarks, each entry in `metadata.objectives` carries a
`reference_point_coordinate`, its coordinate of the default hypervolume reference point.
All objectives are minimized.

### Available Benchmarks

The urban mobility benchmarks (`1ramp_*`, `2corridor_*`, etc.) follow a templated naming convention:
`BASE-NAME_DATE_HOUR_EVAL-TYPE` [^14].

- **`BASE-NAME`**: Defines the traffic scenario (`1ramp`, `2corridor`, `3junction`, `4smallRegion`, `5fullRegion`).
- **`DATE`**: A date in `yymmdd` format, from `221008` to `221021`.
- **`HOUR`**: The time of day (`06-07`, `08-09`, or `17-18`).
- **`EVAL-TYPE`**: The evaluation metric (`count` or `speed`).

For example, a valid benchmark name is `1ramp_221008_08-09_count`.

### Reproducibility

Bencher pins benchmark *code and data* in the container image, so every user
evaluates the same function. Two caveats are worth knowing before you report
numbers.

**Stochastic benchmarks vary between identical calls.** The `Noisy` column below
marks them. `BenchmarkRequest` carries an optional `random_seed` (bencherscaffold
0.6.4 and later) which makes a run repeatable:

```python
client.evaluate_point(benchmark_name='mujoco-swimmer', point=point, random_seed=7)
```

**Seeded rollouts are reproducible on one machine, not across architectures.**
The physics simulations amplify floating-point differences, so the same seed on
a different CPU gives a different answer. Measured between macOS/arm64 and the
linux/amd64 container at seed 7:

| benchmark       | arm64               | linux/amd64             |
|-----------------|---------------------|-------------------------|
| `mujoco-hopper` | -145.43122334242307 | -146.28735420150608     |
| `mujoco-walker` | 4.309704043416025   | **-1.7118133581203339** |

`mujoco-walker` changes sign. This is inherent to chaotic dynamics in floating
point, not something Bencher can pin down. In practice it rarely bites, because
the supported way to run Bencher is the published `linux/amd64` image — but do
not compare rollout numbers gathered on different hardware, and say which
architecture you used when publishing them.

The deterministic benchmarks have no such caveat: `bbob-*`, `pbo-*`, `graph-*`,
`maxsat*`, `lasso-*`, `svm` and `mopta08` reproduce bit-for-bit across
architectures, and the test suite pins 64 of them to recorded values.

The following benchmarks are available:

| Benchmark Name             | # Dimensions | Type        | Source(s)        | Noisy    | Constrained |
|----------------------------|--------------|-------------|------------------|----------|-------------|
| lasso-dna                  | 180          | continuous  | [^1],[^5]        | &#x2612; | &#x2612;    |
| lasso-simple               | 60           | continuous  | [^1]             | &#x2612; | &#x2612;    |
| lasso-medium               | 100          | continuous  | [^1]             | &#x2612; | &#x2612;    |
| lasso-high                 | 300          | continuous  | [^1],[^5]        | &#x2612; | &#x2612;    |
| lasso-hard                 | 1000         | continuous  | [^1],[^5]        | &#x2612; | &#x2612;    |
| lasso-leukemia             | 7129         | continuous  | [^1]             | &#x2612; | &#x2612;    |
| lasso-rcv1                 | 47236        | continuous  | [^1],[^2]        | &#x2612; | &#x2612;    |
| lasso-diabetes             | 8            | continuous  | [^1]             | &#x2612; | &#x2612;    |
| lasso-breastcancer         | 10           | continuous  | [^1]             | &#x2612; | &#x2612;    |
| mopta08                    | 124          | continuous  | [^4],[^5], [^15] | &#x2612; | &#x2612;    |
| mopta08-constrained        | 124          | continuous  | [^15]            | &#x2612; | &#x2611;    |
| gramacy                    | 2            | continuous  | [^16]            | &#x2612; | &#x2611;    |
| pressure-vessel            | 4            | continuous  | [^17],[^18]      | &#x2612; | &#x2611;    |
| maxsat60                   | 60           | binary      | [^6],[^7]        | &#x2612; | &#x2612;    |
| maxsat125                  | 125          | binary      | [^7]             | &#x2612; | &#x2612;    |
| robotpushing               | 14           | continuous  | [^3]             | &#x2611; | &#x2612;    |
| lunarlander                | 12           | continuous  | [^3]             | &#x2612; | &#x2612;    |
| rover                      | 60           | continuous  | [^3]             | &#x2611; | &#x2612;    |
| mujoco-ant                 | 888          | continuous  | [^9],[^5]        | &#x2611; | &#x2612;    |
| mujoco-hopper              | 33           | continuous  | [^9],[^5]        | &#x2611; | &#x2612;    |
| mujoco-walker              | 102          | continuous  | [^9],[^5]        | &#x2611; | &#x2612;    |
| mujoco-halfcheetah         | 102          | continuous  | [^9],[^5]        | &#x2611; | &#x2612;    |
| mujoco-swimmer             | 16           | continuous  | [^9],[^5]        | &#x2611; | &#x2612;    |
| mujoco-humanoid            | 6392         | continuous  | [^9],[^5]        | &#x2611; | &#x2612;    |
| svm                        | 388          | continuous  | [^4],[^5],[^8]   | &#x2612; | &#x2612;    |
| svmmixed                   | 53           | mixed       | [^6],[^7]        | &#x2612; | &#x2612;    |
| 1ramp_*                    | 3            | integer     | [^14]            | &#x2612; | &#x2612;    |
| 2corridor_*                | 21           | integer     | [^14]            | &#x2612; | &#x2612;    |
| 3junction_*                | 44           | integer     | [^14]            | &#x2612; | &#x2612;    |
| 4smallRegion_*             | 151          | integer     | [^14]            | &#x2612; | &#x2612;    |
| 5fullRegion_*              | 10100        | integer     | [^14]            | &#x2612; | &#x2612;    |
| pestcontrol                | 25           | categorical | [^10],[^13]      | &#x2611; | &#x2612;    |
| bbob-sphere                | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-ellipsoid             | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-rastrigin             | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-buecherastrigin       | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-linearslope           | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-attractivesector      | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-stepellipsoid         | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-rosenbrock            | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-rosenbrockrotated     | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-ellipsoidrotated      | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-discus                | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-bentcigar             | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-sharpridge            | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-differentpowers       | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-rastriginrotated      | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-weierstrass           | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-schaffers10           | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-schaffers1000         | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-griewankrosenbrock    | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-schwefel              | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-gallagher101          | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-gallagher21           | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-katsuura              | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| bbob-lunacekbirastrigin    | any          | continuous  | [^11],[^12]      | &#x2612; | &#x2612;    |
| pbo-onemax                 | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-leadingones            | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-linear                 | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-onemaxdummy1           | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-onemaxdummy2           | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-onemaxneutrality       | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-onemaxepistasis        | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-onemaxruggedness1      | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-onemaxruggedness2      | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-onemaxruggedness3      | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-leadingonesdummy1      | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-leadingonesdummy2      | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-leadingonesneutrality  | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-leadingonesepistasis   | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-leadingonesruggedness1 | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-leadingonesruggedness2 | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-leadingonesruggedness3 | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-labs                   | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-isingring              | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-isingtorus             | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-isingtriangular        | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-mis                    | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-nqueens                | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-concatenatedtrap       | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| pbo-nklandscapes           | any          | binary      | [^11]            | &#x2612; | &#x2612;    |
| graph-maxcut2000           | 800          | binary      | [^11]            | &#x2612; | &#x2612;    |
| graph-maxcut2001           | 800          | binary      | [^11]            | &#x2612; | &#x2612;    |
| graph-maxcut2002           | 800          | binary      | [^11]            | &#x2612; | &#x2612;    |
| graph-maxcut2003           | 800          | binary      | [^11]            | &#x2612; | &#x2612;    |
| graph-maxcut2004           | 800          | binary      | [^11]            | &#x2612; | &#x2612;    |
| graph-maxcoverage2100      | 450          | binary      | [^11]            | &#x2612; | &#x2612;    |
| graph-maxcoverage2101      | 450          | binary      | [^11]            | &#x2612; | &#x2612;    |

# Citation
If you use this repository or the benchmarks in your research, please cite the following [paper](https://arxiv.org/abs/2505.21321):

```bibtex
@misc{papenmeier2025bencher,
    title = {Bencher: Simple and Reproducible Benchmarking for Black-Box Optimization},
    author = {Leonard Papenmeier and Luigi Nardi},
    year = {2025},
    eprint = {2505.21321},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url = {https://arxiv.org/abs/2505.21321},
}
```

# Building on MacOS (under development)

`brew install swig gfortran openblas pkg-config glfw libomp`

To allow the build tools to find OpenBLAS, you must run:
`brew info openblas | grep PKG_CONFIG_PATH`

and set the `PKG_CONFIG_PATH` environment variable accordingly, e.g.:
`export PKG_CONFIG_PATH="/opt/homebrew/opt/openblas/lib/pkgconfig"`

## Mujoco

Download `https://github.com/google-deepmind/mujoco/releases/download/2.1.1/mujoco-2.1.1-macos-universal2.dmg` and mount it.

Then, copy the dynamic library and headers to `~/.mujoco/mujoco210/`:

```
mkdir -p ~/.mujoco/mujoco210/bin
cp /Volumes/MuJoCo/MuJoCo.framework/Versions/Current/libmujoco.2.1.1.dylib ~/.mujoco/mujoco210/bin/
ln -sf ~/.mujoco/mujoco210/bin/libmujoco.2.1.1.dylib ~/.mujoco/mujoco210/bin/libmujoco.dylib
mkdir -p ~/.mujoco/mujoco210/bin/MuJoCo.framework/Versions/A/
ln -s ~/.mujoco/mujoco210/bin/libmujoco.2.1.1.dylib ~/.mujoco/mujoco210/bin/MuJoCo.framework/Versions/A/libmujoco.2.1.1.dylib
cp -r /Volumes/MuJoCo/MuJoCo.framework/Versions/Current/Headers ~/.mujoco/mujoco210/include
```

You probably have to allow access to the library in the Security & Privacy settings.

```
export CC=/opt/homebrew/opt/llvm/bin/clang 
```

## Toubleshooting

One main problem during the compilation occurs if you use a x86_64 Python on an ARM Mac.

[^1]: [`LassoBench`](https://github.com/ksehic/LassoBench) (`
Šehić Kenan, Gramfort Alexandre, Salmon Joseph and Nardi Luigi, "LassoBench: A High-Dimensional Hyperparameter Optimization Benchmark Suite for Lasso", AutoML conference, 2022.`)
[^2]: The LassoBench paper states 19,959 features, but the number of features in the RCV1 dataset is 47,236.
[^3]: [`TurBO`](https://github.com/uber-research/TuRBO) (
`David Eriksson, Michael Pearce, Jacob Gardner, Ryan D Turner and Matthias Poloczek, "Scalable Global Optimization via Local Bayesian Optimization." NeurIPS 2019`)
[^4]: [`SAASBO`](https://github.com/martinjankowiak/saasbo)
`David Eriksson and Martin Jankowiak, "High-dimensional Bayesian optimization with sparse axis-aligned subspaces", UAI 2021`
[^5]: [`BAxUS`](https://github.com/lpapenme/BAxUS)
`Leonard Papenmeier, Luigi Nardi, and Matthias Poloczek, "Increasing the Scope as You Learn: Adaptive Bayesian Optimization in Nested Subspaces", NeurIPS 2022`
[^6]: [`BODi`](https://github.com/aryandeshwal/BODi)
`Aryan Deshwal, Sebastian Ament, Maximilian Balandat, Eytan Bakshy, Janardhan Rao Doppa, and David Eriksson, "Bayesian Optimization over High-Dimensional Combinatorial Spaces via Dictionary-based Embeddings", AISTATS 2023`
[^7]: [`Bounce`](https://github.com/lpapenme/bounce)
`Leonard Papenmeier, Luigi Nardi and Matthias Poloczek, "Bounce: Reliable High-Dimensional Bayesian Optimization for Combinatorial and Mixed Spaces", NeurIPS 2023`
[^8]: The SVM benchmark is not included in the repository and was obtained by corresponding with the authors of the
paper.
[^9]: [`LA-MCTS`](https://github.com/facebookresearch/LA-MCTS)
`Linnan Wang, Rodrigo Fonseca, and Yuandong Tian, "Learning Search Space Partition for Black-box Optimization using Monte Carlo Tree Search", NeurIPS 2020`
[^10]: Oh, Changyong, et al. "Combinatorial bayesian optimization using the graph cartesian product." Advances in Neural
Information Processing Systems 32 (2019).
[^11]: de Nobel, Jacob, et al. "Iohexperimenter: Benchmarking platform for iterative optimization heuristics."
Evolutionary Computation 32.3 (2024): 205-210.
[^12]: Hansen, Nikolaus, et al. "COCO: A platform for comparing continuous optimizers in a black-box setting."
Optimization Methods and Software 36.1 (2021): 114-144.
[^13]: Each category has 5 possible values. The benchmark expects an integer between 0 and 4 for each category.
[^14]: Ryu, Seunghee, et al. "BO4Mob: Bayesian Optimization Benchmarks for High-Dimensional Urban Mobility Problem."
*arXiv preprint arXiv:2510.18824* (2025). For 1ramp, values should be integers between 1 and 2500. For the other
scenarios, values should be integers between 1 and 2000.
[^15]: Jones, Donald; Anjos, Miguel. (2025). MOPTA 2008 Jones Benchmark, [dataset]. https://doi.org/10.7488/ds/7894.
[^16]: Gramacy, Robert B., et al. "Modeling an augmented Lagrangian for blackbox constrained optimization." *Technometrics* 58.1 (2016): 1-11. https://doi.org/10.48550/arXiv.1403.4890
[^17]: Coello Coello, Carlos A., and Efrén Mezura Montes. "Constraint-handling in genetic algorithms through the use of dominance-based tournament selection." *Advanced Engineering Informatics* 16.3 (2002): 193-203.
[^18]: [`BoTorch`](https://github.com/pytorch/botorch) test functions. For pressure-vessel, Bencher rounds the shell and head thickness (x1, x2) to multiples of 0.0625 in the constraints as well as the objective; BoTorch rounds them in the objective only.
