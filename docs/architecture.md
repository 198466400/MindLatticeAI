# MindLatticeAI Architecture

MindLatticeAI is a cognitive operating layer for AI applications. It does not treat orchestration as a static chain. It treats every request as an experiment whose result updates future planning, routing, prompting, memory, and policy decisions.

## Core Mission

```text
Request
  |
  v
Intent Parser
  |
  v
Planner: generate a candidate strategy
  |
  v
Policy Engine: enforce budgets, safety, routing preferences
  |
  v
Execution Graph Builder: compile strategy into a DAG
  |
  v
Graph Engine: execute tools, models, reflection, evaluation, learning
  |
  v
Memory + Replay + Telemetry
  |
  v
Response
```

## Dependency Flow

```text
schemas
  |
  +--> planner ----+
  +--> policy -----+--> core.Agent --> graph.Executor
  +--> prompts ----+       |             |
  +--> providers --+       |             +--> tools
  +--> memory -----+       |
  +--> learner ----+       +--> telemetry
  +--> reflection -+       +--> replay
  +--> cache ------+
  +--> plugins ----+
  +--> security ---+
```

The package keeps shared data models in `schemas.py` so subsystems can evolve independently while still passing validated execution artifacts.

## Class-Level Design

| Module | Main classes | Responsibility |
| --- | --- | --- |
| `core.agent` | `Agent` | Orchestrates the full experiment loop |
| `core.config` | `RuntimeConfig` | Runtime flags and storage paths |
| `planner.intent` | `IntentParser` | Infers task type, tools, risk, constraints |
| `planner.strategy` | `AdaptivePlanner` | Emits strategy steps and prompt genome choice |
| `policy.engine` | `PolicyEngine` | Applies budgets, tool controls, routing preferences |
| `graph.builder` | `ExecutionGraphBuilder` | Compiles strategy steps into DAG nodes and edges |
| `graph.engine` | `ExecutionGraphEngine`, `CheckpointStore` | Executes DAG nodes, retries, checkpoints |
| `router.model_router` | `ModelRouter` | Scores models by quality, latency, cost, availability, history |
| `tools.registry` | `Tool`, `ToolRegistry` | Registers and executes tools asynchronously |
| `memory.store` | `MemorySystem` | Short, long, semantic, episodic, and graph memory |
| `reflection.engine` | `ReflectionEngine` | Revises draft outputs and estimates hallucination risk |
| `reflection.evaluator` | `Evaluator` | Produces execution quality score |
| `learner.engine` | `LearningEngine` | Updates adaptive statistics from execution signals |
| `prompts.genome` | `PromptGenomeRegistry` | Selects, mutates, and scores prompt genomes |
| `telemetry.tracer` | `ExecutionTracer` | Captures traces and graph DOT visualization |
| `cache.stores` | `ResponseCache`, `SemanticCache` | Exact and lexical semantic caches |
| `replay.engine` | `ReplayEngine` | Stores replay snapshots for debugging |
| `plugins.hooks` | `PluginManager` | Emits customization hooks |
| `providers.*` | `ModelProvider`, provider classes | Local and external model providers |
| `security.manager` | `ApiKeyVault`, `SandboxPolicy` | Secrets and tool allow/deny checks |
| `benchmarks.suite` | `BenchmarkSuite` | Evaluates the agent across benchmark cases |

## Data Models

Pydantic models are used for:

- `AIRequest` and `AIResponse`
- `Intent`, `Strategy`, `PlanStep`, `PolicyDecision`
- `ExecutionGraph`, `GraphNode`, `GraphEdge`
- `ModelProfile`, `ModelResponse`
- `PromptGenome`
- `ToolResult`
- `ReflectionResult`, `EvaluationResult`
- `ExecutionMetrics`
- `MemoryRecord`
- `LearningSignal`
- `ExecutionTrace`, `TraceEvent`

These models make execution artifacts replayable, serializable, inspectable, and suitable for research datasets.

## Execution Graph Requirement

Each request is compiled into a DAG:

```text
optional tool nodes
  |
  v
model.main
  |
  v
reflect.self_check
  |
  v
evaluate.score
  |            |
  v            v
memory.write  learn.update
  |            |
  +------------+
       |
       v
final.response
```

Node types:

- `tool_call`
- `model_call`
- `reflection`
- `evaluation`
- `memory_write`
- `learning`
- `finalize`

The schema also defines `intent`, `plan`, and `policy` node types for deployments that want to compile the entire pre-execution phase into the graph.

Execution states:

- `pending`
- `running`
- `retrying`
- `checkpointed`
- `succeeded`
- `failed`
- `skipped`

Failure recovery:

- Nodes can retry up to their policy-approved retry limit.
- Successful nodes are checkpointed.
- A graph with failed required dependencies stops with a `GraphExecutionError`.
- Future durable stores can resume by graph id, node id, strategy id, and request fingerprint.

## Learning System

The learning loop records:

```text
latency_ms
cost_usd
quality_score
success
user_feedback
hallucination_probability
tool_efficiency_score
model_id
strategy_id
prompt_genome_id
```

It updates:

```text
strategy_stats
prompt_stats
model_stats
tool_stats
memory_importance_bias
```

The current implementation uses exponential moving averages. The interface can be upgraded to contextual bandits, Bayesian optimization, or offline reinforcement learning over replay traces.

## Prompt Genome

A prompt genome contains:

```text
role
instruction
context
constraints
examples
output_format
safety_rules
self_evaluation_rules
generation
score
metadata
```

Selection is score-based. Mutation creates a new generation with inherited behavior plus a change reason. Production systems can maintain a prompt population per task family.

## Memory System

Memory layers:

- Short-term: session-scoped working memory
- Long-term: persistent high-value outcomes
- Semantic: vector-like recall over content
- Episodic: execution event memory
- Knowledge graph: subject-predicate-object relationships

Memory operations:

- Decay: exponential importance decay
- Compression: archive low-priority short-term records
- Deduplication: keep highest-importance duplicate
- Conflict resolution: select most important and newest record
- Importance scoring: combine quality and hallucination risk

## Model Routing

The router scores candidates using:

- task compatibility
- cost constraint
- latency budget
- quality score
- historical model score
- availability
- policy preferences

This makes routing an adaptive decision rather than a static provider mapping.

## Plugin Hooks

Plugins may implement:

```text
before_plan()
after_plan()
before_execute()
after_execute()
before_reflect()
after_reflect()
before_learn()
after_learn()
```

The plugin manager invokes sync or async hooks.

## Human Authorization and Escalated Privileges

The human operator remains the final decision-maker for routine experiments. Escalated privileges are granted only through authenticated Administrator approval; the AI Overseer may recommend or request escalation but cannot grant it, change policy, or execute the requested action. Approval is required for safety-policy or guardrail changes, privileged configuration updates, and results flagged for review. It is scoped to one action and configuration, enforced server-side, and recorded with the operator, approver, evidence, and outcome. A browser role selector is not authorization.

### Cognitive triad review model

The Operator supplies intent, hypothesis, and experiment design. The Overseer reviews risk and blind spots but has recommendation-only authority. The Auditor validates evidence coverage, provenance, assumptions, and policy compliance. These are distinct review responsibilities, not a consensus vote that can override the human gate. Missing evidence, contradictory findings, or a flagged risk blocks acceptance until a human resolves it. The Auditor must not share the Overseer's credentials, writable state, or execution tools.

A consensus score is a transparent count of required checks that pass, not model confidence. Evidence coverage is the fraction of required, provenance-backed run fields present. A risk index is a versioned and empirically calibrated policy heuristic, never a safety guarantee. Confidence intervals are shown only when computed from an appropriate set of independent repeated trials; deterministic or single-run output must be labeled as not estimable. Keep unresolved disagreements as explicit records with their evidence and resolution, not hidden in an aggregate score.

The current browser dashboard is an illustrative implementation: its Overseer and Auditor are local deterministic checks, its decisions are ephemeral, and it has no login, independent services, persistent evidence store, or authorization boundary. Its displayed metrics must not be represented as validated AI assessments, production approvals, or deployment safety evidence.

### Open-source deployment profile

A deployable version should use this trust-boundary sequence:

1. An authenticated Operator submits a versioned, schema-validated experiment request to a server-side API.
2. A policy service checks role, scope, quotas, and required approvals before dispatch. An Administrator approves privileged changes through a separate authenticated path; the API records the approval against the exact request hash.
3. A disposable, non-root simulator runs with resource limits, no hardware credentials, and default-deny network egress. It receives only the validated experiment input and returns a bounded result artifact.
4. The Overseer receives read-only run evidence and emits a versioned recommendation. A separate Auditor identity verifies the evidence manifest and policy trace without access to execution controls.
5. The human decision and any required Administrator approval are appended to a tamper-evident audit record. A decision never dispatches commands to physical hardware in this project profile.

Use least-privilege service identities, tenant-scoped authorization on every request, request and artifact size limits, timeouts, rate limits, structured input validation, and redaction of secrets and personal data. Do not expose credentials in prompts, client bundles, logs, example configs, or public test fixtures. Pin dependencies and publish an SBOM, license, provenance, and reproducible release instructions. Keep user-submitted traces private by default and document retention and deletion behavior before collecting them.

Before any real-world use, require a separate threat model, security review, independent statistical validation, calibrated thresholds, hardware-in-the-loop testing, and supervised trials. Administrator approval cannot bypass non-overridable safety holds. The simulator must remain isolated from robot control; no UI or model output is itself an authorization to actuate hardware.

## Observability

The telemetry system captures:

- execution traces
- graph visualization in DOT format
- cost tracking
- latency
- node failures
- strategy performance signals

The replay system stores request, response, graph, and trace snapshots for debugging and research datasets.

