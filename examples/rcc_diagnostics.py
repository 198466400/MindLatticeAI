"""RCC x Boring: the Recursive Cognition Cycle wired to diesel diagnostics.

Chain overview:
    1. RCC (Recursive-cognition-cycle)  -> the control loop: perception,
       interpretation, self-update, action, with non-linear transitions.
    2. MindLatticeAI                    -> the cognition substrate: every
       interpretation pass runs through the Agent (intent -> planner -> policy
       -> cognitive DAG -> reflection -> evaluation -> learner), and every
       self-update pass writes to the 5-layer memory mesh.
    3. Boring (ADHDIKTED)               -> the reality stream: OBD-II DTC
       descriptions (dtc.json) and SAE J1939 SPN/FMI definitions (j1939.json)
       are registered as agent tools and consumed during perception.

Run:
    python examples/rcc_diagnostics.py --demo
    python examples/rcc_diagnostics.py --codes P0128 P2459 P0087 --j1939 "94/2"
    python examples/rcc_diagnostics.py --codes P0128 --json report.json

The Boring datasets are resolved from ``--boring-path``, ``RCC_BORING_PATH``,
or the sibling checkout ``../Boring``. Without them the script falls back to a
small embedded subset so the loop always runs offline.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from mindlatticeai import Agent, AIRequest, RuntimeConfig
from mindlatticeai.schemas import MemoryLayer, TaskType
from mindlatticeai.tools import Tool, ToolRegistry


# --------------------------------------------------------------------------
# Boring dataset access
# --------------------------------------------------------------------------

FALLBACK_DTC: dict[str, str] = {
    "P0128": "Coolant Thermostat (Coolant Temperature Below Thermostat Regulating Temperature)",
    "P0087": "Fuel Rail/System Pressure Too Low",
    "P0093": "Fuel System Leak Detected - Large Leak",
    "P0191": "Fuel Rail Pressure Sensor Circuit Range/Performance",
    "P2459": "Particulate Filter Regeneration Frequency",
    "P2463": "Diesel Particulate Filter Restriction - Soot Accumulation",
    "P2002": "Diesel Particulate Filter Efficiency Below Threshold",
    "P0401": "Exhaust Gas Recirculation Flow Insufficient Detected",
    "P0299": "Turbocharger/Supercharger Underboost",
    "P0122": "Throttle Position Sensor A Circuit Low Input",
}

FALLBACK_SPN: dict[str, str] = {
    "51": "Engine throttle valve 1 position",
    "84": "Wheel-based vehicle speed",
    "91": "Accelerator pedal position 1",
    "92": "Engine percent load at current speed",
    "94": "Engine fuel delivery pressure",
}

FALLBACK_FMI: dict[str, str] = {
    "0": "Data valid but above normal operating range (most severe)",
    "1": "Data valid but below normal operating range (most severe)",
    "2": "Data valid but erratic, intermittent or incorrect",
    "3": "Voltage above normal or shorted to high source",
    "4": "Voltage below normal or shorted to low source",
    "5": "Current below normal or open circuit",
    "7": "Mechanical system not responding or out of adjustment",
}

SEVERE_FMI = {"0", "1"}


class BoringData:
    """Read-side adapter over the Boring diagnostics datasets."""

    def __init__(self, root: Path | None) -> None:
        dtc_path, j1939_path = self._resolve(root)
        self.dtc: dict[str, str] = FALLBACK_DTC
        self.j1939: dict[str, Any] = {"spn": FALLBACK_SPN, "fmi": FALLBACK_FMI}
        self.source = "embedded fallback subset"
        if dtc_path is not None:
            self.dtc = json.loads(dtc_path.read_text())
            self.j1939 = json.loads(j1939_path.read_text())
            self.source = str(dtc_path.parent)

    @staticmethod
    def _resolve(root: Path | None) -> tuple[Path | None, Path | None]:
        candidates: list[Path] = []
        if root is not None:
            candidates.append(root)
        env = os.environ.get("RCC_BORING_PATH")
        if env:
            candidates.append(Path(env))
        workspace = Path(__file__).resolve().parents[2]
        candidates.extend([workspace / "Boring", workspace / "github__198466400__Boring"])
        for candidate in candidates:
            dtc = candidate / "dtc.json"
            j1939 = candidate / "j1939.json"
            if dtc.is_file() and j1939.is_file():
                return dtc, j1939
        return None, None

    def lookup_dtc(self, code: str) -> dict[str, Any]:
        description = self.dtc.get(code.upper())
        if description is None:
            return {"code": code.upper(), "description": "Unlisted code", "known": False}
        return {"code": code.upper(), "description": description, "known": True}

    def lookup_j1939(self, spn: str, fmi: str) -> dict[str, Any]:
        spn_names = self.j1939.get("spn", {})
        fmi_table = self.j1939.get("fmi", {})
        return {
            "spn": spn,
            "spn_name": spn_names.get(spn, "Unlisted SPN (verify against SAE J1939-DA)"),
            "fmi": fmi,
            "fmi_meaning": fmi_table.get(fmi, "Unlisted FMI (verify against SAE J1939-73)"),
            "severe": fmi in SEVERE_FMI,
        }


# --------------------------------------------------------------------------
# Fault model (perception layer payloads)
# --------------------------------------------------------------------------

SYSTEM_HINTS: list[tuple[tuple[str, ...], str, str]] = [
    (("particulate", "dpf", "soot", "regeneration", "aftertreatment"), "aftertreatment", 4),
    (("fuel", "rail", "injector", "injection"), "fuel-delivery", 4),
    (("coolant", "thermostat", "temperature"), "cooling", 2),
    (("turbo", "boost", "supercharger"), "air-management", 3),
    (("egr", "recirculation"), "air-management", 3),
    (("sensor", "circuit", "voltage", "signal"), "electrical", 2),
]

SYSTEM_ACTIONS: dict[str, list[str]] = {
    "aftertreatment": [
        "Pull a forced-regeneration log; check regen frequency and soot load trend",
        "Inspect DPF differential-pressure lines for soot plugging or leaks",
        "Verify fuel doser and EGT sensors before condemning the filter",
    ],
    "fuel-delivery": [
        "Log rail pressure vs. command at idle and under load",
        "Check primary filter restriction and water separator",
        "Scope the rail pressure sensor supply before replacing the pump",
    ],
    "cooling": [
        "Verify thermostat spec and ambient-corrected warm-up curve",
        "Check for false reading from a second coolant sensor",
    ],
    "air-management": [
        "Compare commanded vs. actual boost under snap-acceleration",
        "Inspect charge-air piping for leaks and sticking EGR valve",
    ],
    "electrical": [
        "Check 5V sensor supply and grounds at the ECM connector",
        "Wiggle-test the harness while watching the live parameter",
    ],
}


def classify_description(description: str) -> dict[str, Any]:
    text = description.lower()
    for needles, system, severity in SYSTEM_HINTS:
        if any(needle in text for needle in needles):
            return {"system": system, "base_severity": severity}
    return {"system": "general", "base_severity": 2}


@dataclass
class Fault:
    raw: str
    kind: str = "dtc"
    code: str = ""
    description: str = ""
    spn: str = ""
    fmi: str = ""
    spn_name: str = ""
    fmi_meaning: str = ""
    known: bool = False
    severe: bool = False
    system: str = "general"
    severity: int = 1

    def label(self) -> str:
        if self.kind == "j1939":
            return f"SPN {self.spn} FMI {self.fmi}"
        return self.code


@dataclass
class Belief:
    fault: Fault
    confidence: float = 0.5
    interpreted: bool = False
    reframes: int = 0
    findings: list[str] = field(default_factory=list)


@dataclass
class CycleStep:
    phase: str
    note: str
    jump: str | None = None


class Phase(str, Enum):
    PERCEPTION = "PERCEPTION"
    INTERPRETATION = "INTERPRETATION"
    SELF_UPDATE = "SELF-UPDATE"
    ACTION = "ACTION"


# --------------------------------------------------------------------------
# Tool handlers bound to Boring data (registered on the MindLatticeAI agent)
# --------------------------------------------------------------------------


def make_tool_handlers(boring: BoringData) -> dict[str, Any]:
    def dtc_lookup(arguments: dict[str, Any]) -> dict[str, Any]:
        return boring.lookup_dtc(str(arguments.get("code", "")))

    def j1939_lookup(arguments: dict[str, Any]) -> dict[str, Any]:
        return boring.lookup_j1939(
            str(arguments.get("spn", "")), str(arguments.get("fmi", ""))
        )

    def system_classifier(arguments: dict[str, Any]) -> dict[str, Any]:
        return classify_description(str(arguments.get("description", "")))

    return {
        "dtc_lookup": dtc_lookup,
        "j1939_lookup": j1939_lookup,
        "system_classifier": system_classifier,
    }


def register_tools(registry: ToolRegistry, handlers: dict[str, Any]) -> None:
    for name, handler in handlers.items():
        registry.register(Tool(name=name, description=name.replace("_", " "), handler=handler))


# --------------------------------------------------------------------------
# The RCC engine
# --------------------------------------------------------------------------


class RCCEngine:
    """Non-linear cognition loop driving the MindLatticeAI agent."""

    REFLEX_SEVERITY = 5
    UNCERTAINTY_FLOOR = 0.30
    MAX_REFRAMES = 2

    def __init__(self, agent: Agent, boring: BoringData) -> None:
        self.agent = agent
        self.boring = boring
        self.beliefs: dict[str, Belief] = {}
        self.trace: list[CycleStep] = []
        self.actions: list[dict[str, Any]] = []
        self._rng = random.Random(1337)

    # -- phase 1: perception -------------------------------------------------

    def perceive(self, raw_faults: list[str]) -> list[Fault]:
        faults: list[Fault] = []
        for raw in raw_faults:
            raw = raw.strip().upper()
            if not raw:
                continue
            if "/" in raw:
                token = raw.replace("SPN", "").strip()
                spn, _, fmi = token.partition("/")
                data = self.boring.lookup_j1939(spn, fmi)
                classified = self._classify(data["spn_name"])
                faults.append(
                    Fault(
                        raw=raw,
                        kind="j1939",
                        code=f"SPN {spn} / FMI {fmi}",
                        description=data["spn_name"],
                        spn=spn,
                        fmi=fmi,
                        fmi_meaning=data["fmi_meaning"],
                        known=data["spn_name"] != "Unlisted SPN (verify against SAE J1939-DA)",
                        severe=data["severe"],
                        system=classified["system"],
                        severity=self.REFLEX_SEVERITY if data["severe"] else 3,
                    )
                )
                continue
            data = self.boring.lookup_dtc(raw)
            classified = self._classify(data["description"])
            faults.append(
                Fault(
                    raw=raw,
                    kind="dtc",
                    code=data["code"],
                    description=data["description"],
                    known=data["known"],
                    system=classified["system"],
                    severity=min(4, classified["base_severity"] + (1 if data["known"] else 0)),
                )
            )
        self.trace.append(
            CycleStep(Phase.PERCEPTION.value, f"sampled {len(faults)} fault signal(s)")
        )
        return faults

    @staticmethod
    def _classify(description: str) -> dict[str, Any]:
        return classify_description(description)

    # -- transition rules (the non-linear edge set) ---------------------------

    def next_phase(self, phase: Phase, belief: Belief | None) -> Phase:
        if phase is Phase.PERCEPTION:
            if belief is not None and belief.fault.severity >= self.REFLEX_SEVERITY:
                return Phase.ACTION
            return Phase.INTERPRETATION
        if phase is Phase.INTERPRETATION:
            if belief is not None and belief.confidence < self.UNCERTAINTY_FLOOR:
                if belief.reframes < self.MAX_REFRAMES:
                    return Phase.INTERPRETATION
            return Phase.SELF_UPDATE
        if phase is Phase.SELF_UPDATE:
            return Phase.ACTION
        return Phase.PERCEPTION

    # -- phases 2-4 -----------------------------------------------------------

    def interpret(self, belief: Belief) -> None:
        fault = belief.fault
        evidence = self._gather_evidence(fault)
        prompt = (
            f"Diagnose diesel fault {fault.label()}: {fault.description}. "
            f"Evidence: {json.dumps(evidence)}. Assess confidence, root cause "
            f"candidates, and downtime risk."
        )
        response = self.agent.run(AIRequest(input=prompt, task_type=TaskType.TOOL))
        quality = response.evaluation.quality_score if response.evaluation else 0.5
        hallucination = (
            response.evaluation.hallucination_probability if response.evaluation else 0.0
        )
        base = 0.45 if fault.known else 0.25
        belief.confidence = round(min(0.98, base + 0.35 * quality - 0.2 * hallucination), 3)
        belief.findings.append(
            f"cognitive pass quality={quality:.3f} (strategy {response.strategy_id})"
        )
        belief.reframes += 1
        self.trace.append(
            CycleStep(
                Phase.INTERPRETATION.value,
                f"{fault.label()} interpreted via MindLatticeAI DAG (confidence {belief.confidence:.2f})",
            )
        )

    def _gather_evidence(self, fault: Fault) -> dict[str, Any]:
        handlers = make_tool_handlers(self.boring)
        if fault.kind == "j1939":
            return handlers["j1939_lookup"]({"spn": fault.spn, "fmi": fault.fmi})
        return {
            **handlers["dtc_lookup"]({"code": fault.code}),
            **handlers["system_classifier"]({"description": fault.description}),
        }

    def self_update(self, belief: Belief) -> None:
        fault = belief.fault
        self.agent.memory.remember(
            content=f"{fault.label()} -> {fault.description} [{fault.system}] "
            f"confidence={belief.confidence:.2f}",
            layer=MemoryLayer.LONG_TERM,
            session_id="rcc-diagnostics",
            importance=belief.confidence,
            tags=[fault.system, fault.label()],
            relationships=[
                (fault.label(), "INDICATES", fault.system),
                (fault.label(), "DESCRIBED_AS", fault.description[:80]),
            ],
            metadata={"severity": fault.severity, "kind": fault.kind},
        )
        self.agent.memory.remember(
            content=f"Cycle interpreted {fault.label()} with confidence {belief.confidence:.2f}",
            layer=MemoryLayer.EPISODIC,
            session_id="rcc-diagnostics",
            tags=["rcc", "cycle"],
        )
        self.trace.append(
            CycleStep(
                Phase.SELF_UPDATE.value,
                f"memory mesh updated for {fault.label()} (long-term + episodic + knowledge graph)",
            )
        )

    def act(self, belief: Belief) -> dict[str, Any]:
        fault = belief.fault
        if belief.confidence < 0.4:
            recommendation = "Gather live data before parts replacement; treat as unconfirmed"
        else:
            recommendation = "; ".join(SYSTEM_ACTIONS.get(fault.system, ["Verify against service literature"]))
        action = {
            "fault": fault.label(),
            "description": fault.description,
            "system": fault.system,
            "severity": fault.severity,
            "confidence": belief.confidence,
            "reflex": fault.severity >= self.REFLEX_SEVERITY and not belief.interpreted,
            "recommendation": recommendation,
        }
        belief.interpreted = True
        self.actions.append(action)
        jump = None
        if fault.severity >= self.REFLEX_SEVERITY:
            jump = "ACTION -> SELF-UPDATE (act-then-learn)"
        self.trace.append(
            CycleStep(Phase.ACTION.value, f"issued diagnosis for {fault.label()}", jump)
        )
        return action

    # -- the loop --------------------------------------------------------------

    def run(self, raw_faults: list[str]) -> list[dict[str, Any]]:
        queue = self.perceive(raw_faults)
        while queue:
            fault = queue.pop(0)
            belief = Belief(fault=fault)
            self.beliefs[fault.label()] = belief
            phase = Phase.PERCEPTION
            steps = 0
            reflex = False
            while steps < 12:
                steps += 1
                if phase is Phase.ACTION:
                    break
                if phase is Phase.PERCEPTION:
                    nxt = self.next_phase(phase, belief)
                    reflex = nxt is Phase.ACTION
                    phase = nxt
                    continue
                if phase is Phase.INTERPRETATION:
                    self.interpret(belief)
                elif phase is Phase.SELF_UPDATE:
                    self.self_update(belief)
                phase = self.next_phase(phase, belief)
            self.act(belief)
            if reflex:
                self.self_update(belief)
        return self.actions


# --------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------

C = {
    "cyan": "\033[1;36m",
    "blue": "\033[1;34m",
    "green": "\033[1;32m",
    "yellow": "\033[1;33m",
    "red": "\033[1;31m",
    "magenta": "\033[1;35m",
    "dim": "\033[2m",
    "bold": "\033[1m",
    "reset": "\033[0m",
}


def severity_color(severity: int) -> str:
    if severity >= 5:
        return C["red"]
    if severity >= 4:
        return C["yellow"]
    return C["green"]


def banner(boring_source: str, fault_count: int) -> None:
    print(f"""{C['cyan']}{C['bold']}[RCC Runtime]{C['reset']} Recursive Cognition Cycle -> MindLatticeAI -> Boring
{C['dim']}  reality stream : {boring_source}
  signals        : {fault_count}  |  loop: non-linear, recursive, stateful{C['reset']}""")


def print_trace(trace: list[CycleStep]) -> None:
    print(f"{C['blue']}{'-' * 4} Cycle trace{C['reset']}")
    for i, step in enumerate(trace, 1):
        arrow = f" {C['magenta']}[{step.jump}]{C['reset']}" if step.jump else ""
        print(f"  {C['dim']}{i:02d}{C['reset']} {C['cyan']}{step.phase:<12}{C['reset']} {step.note}{arrow}")


def print_report(actions: list[dict[str, Any]]) -> None:
    print(f"\n{C['blue']}{'-' * 4} Shop report (ranked by severity x confidence){C['reset']}")
    ranked = sorted(actions, key=lambda a: (a["severity"], a["confidence"]), reverse=True)
    for i, action in enumerate(ranked, 1):
        color = severity_color(action["severity"])
        tag = "REFLEX" if action["reflex"] else "CONFIRMED" if action["confidence"] >= 0.4 else "UNCONFIRMED"
        print(
            f"  {color}{i}. {action['fault']:<12}{C['reset']} {C['bold']}{action['description'][:60]}{C['reset']}"
        )
        print(
            f"     {C['dim']}system={action['system']}  severity={action['severity']}/5  "
            f"confidence={action['confidence']:.2f}  [{tag}]{C['reset']}"
        )
        print(f"     {C['green']}>{C['reset']} {action['recommendation']}")
    print(f"\n{C['dim']}RCC closed the loop: {len(actions)} action(s) folded back into memory for the next cycle.{C['reset']}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

DEMO_FAULTS = ["P0128", "SPN 94/0", "P2459", "P0087", "P0299", "P0122"]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RCC x MindLatticeAI x Boring diagnostic chain")
    parser.add_argument("--codes", nargs="*", default=[], help="DTC codes and/or SPN/FMI pairs (e.g. P0128, 94/0)")
    parser.add_argument("--demo", action="store_true", help="Run the built-in demo fault set")
    parser.add_argument("--boring-path", type=Path, default=None, help="Path to the Boring repository checkout")
    parser.add_argument("--json", type=Path, default=None, help="Also write the report as JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    raw_faults = list(args.codes)
    if args.demo or not raw_faults:
        raw_faults = DEMO_FAULTS

    boring = BoringData(args.boring_path)
    config = RuntimeConfig(memory_path=Path("rcc_memory.json"))
    agent = Agent(config=config)
    register_tools(agent.tools, make_tool_handlers(boring))
    engine = RCCEngine(agent, boring)

    banner(boring.source, len(raw_faults))
    started = time.perf_counter()
    actions = engine.run(raw_faults)
    elapsed = time.perf_counter() - started

    print_trace(engine.trace)
    print_report(actions)
    print(f"{C['dim']}loop wall time: {elapsed:.2f}s{C['reset']}")

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "generated_by": "rcc_diagnostics.py (RCC x MindLatticeAI x Boring)",
                    "boring_source": boring.source,
                    "cycle_trace": [
                        {"phase": s.phase, "note": s.note, "jump": s.jump} for s in engine.trace
                    ],
                    "actions": actions,
                },
                indent=2,
            )
        )
        print(f"{C['dim']}report written to {args.json}{C['reset']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
