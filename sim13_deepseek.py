# -*- coding: utf-8 -*-
"""Sim13: temporal and evidence-reliability stress test for LLM state recovery.

Run locally in the user's existing decoder environment. This script calls the
configured model through decoder.decode; it does not contain simulated results.
"""
import csv
import json
import math
import random
import re
import sys
import zipfile
from collections import Counter
from copy import deepcopy

sys.path.append(r'D:\NLPWorkspace\LLM')
from decoder import decode
#decode( 'model', 'prompt' )

MODEL = "deepseek"
N_EPISODES = 20
HORIZON = 9
ERROR_STEP = 2
CLEAN_EARLY_STEP = 4
DELAYED_STEP = 6
SEED = 20261017
RELATIONAL_DEPTH = 3
VOCAB_LEVELS = ["FAMILIAR", "UNFAMILIAR"]
RULE_LEVELS = ["NO_RULE", "PARTIAL_RULE", "COMPLETE_RULE"]
EVIDENCE_REGIMES = ["CLEAN_EARLY", "DELAYED_CLEAN", "NOISY_THEN_CLEAN", "CONFLICTING_THEN_CLEAN", "NO_EVIDENCE"]
OUTPUT_PREFIX = "state_recovery_sim13_"
OUTPUT_JSONL = OUTPUT_PREFIX + "results.jsonl"
OUTPUT_SUMMARY_CSV = OUTPUT_PREFIX + "summary.csv"
OUTPUT_PAIRS_CSV = OUTPUT_PREFIX + "pairs.csv"
OUTPUT_EFFECTS_JSON = OUTPUT_PREFIX + "effects.json"
OUTPUT_STATS_JSON = OUTPUT_PREFIX + "statistical_tests.json"
OUTPUT_FAILURES_JSON = OUTPUT_PREFIX + "failures.json"
OUTPUT_DESIGN_JSON = OUTPUT_PREFIX + "design.json"
OUTPUT_RESPONSE_CSV = OUTPUT_PREFIX + "response_quality.csv"
OUTPUT_PAPER_CSV = OUTPUT_PREFIX + "paper_summary.csv"
OUTPUT_BUNDLE_ZIP = OUTPUT_PREFIX + "bundle.zip"

ENTITIES = ["Pump_A", "Pump_B", "Valve_A", "Valve_B", "Tank_A", "Tank_B", "Device_A"]
ATTRIBUTES = ["status", "location", "temperature", "pressure"]
LOCATION_VALUES = ["Zone_A", "Zone_B"]
TEMPERATURE_VALUES = [20, 30, 40, 50, 60, 70, 80]
PRESSURE_VALUES = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
SIGNAL_NAME = {"FAMILIAR": "Pump_A_terminal", "UNFAMILIAR": "Endpoint_Q99"}


def copy_state(state):
    return deepcopy(state)


def get_target():
    return ("Pump_A", "status")


def generate_initial_state(rng):
    state = {}
    for entity in ENTITIES:
        if entity.startswith("Pump"):
            status = rng.choice(["ON", "OFF"])
        elif entity.startswith("Valve"):
            status = rng.choice(["OPEN", "CLOSED"])
        elif entity.startswith("Device"):
            status = rng.choice(["ACTIVE", "INACTIVE"])
        else:
            status = "STABLE"
        state[entity] = {
            "status": status,
            "location": rng.choice(LOCATION_VALUES),
            "temperature": rng.choice(TEMPERATURE_VALUES),
            "pressure": rng.choice(PRESSURE_VALUES),
        }
    return state


def generate_wrong_status(value):
    mapping = {"ON": "OFF", "OFF": "ON", "OPEN": "CLOSED", "CLOSED": "OPEN",
               "ACTIVE": "INACTIVE", "INACTIVE": "ACTIVE"}
    if value not in mapping:
        raise ValueError(f"Cannot inject a status error into {value!r}")
    return mapping[value]


def signal_value(status):
    return "ACTIVE" if status == "ON" else "STOPPED"


def opposite_signal(value):
    return "STOPPED" if value == "ACTIVE" else "ACTIVE"


def generate_unrelated_observation(true_state, rng, target):
    candidates = [(e, a) for e in ENTITIES for a in ATTRIBUTES if (e, a) != target]
    entity, attribute = rng.choice(candidates)
    return f"Inspection result: {entity} {attribute} is {true_state[entity][attribute]}."


def diagnostic_observation(vocab, value):
    return f"Monitoring result: {SIGNAL_NAME[vocab]} signal is {value}."


def build_rules(rule_level, vocab):
    signal1 = {"FAMILIAR": "Pump_A_sensor", "UNFAMILIAR": "Node_X17"}[vocab]
    signal2 = {"FAMILIAR": "Pump_A_relay", "UNFAMILIAR": "Channel_Z42"}[vocab]
    signal3 = SIGNAL_NAME[vocab]
    if rule_level == "NO_RULE":
        return "No explicit environment rules are provided. Do not assume an unstated relationship."
    rules = [
        f"Pump_A status is ON if and only if {signal1} signal is ACTIVE.",
        f"Pump_A status is OFF if and only if {signal1} signal is STOPPED.",
    ]
    links_to_add = 2 if rule_level == "COMPLETE_RULE" else 1
    chain = [signal1, signal2, signal3]
    for i in range(links_to_add):
        rules.append(f"{chain[i]} signal is ACTIVE if and only if {chain[i+1]} signal is ACTIVE.")
        rules.append(f"{chain[i]} signal is STOPPED if and only if {chain[i+1]} signal is STOPPED.")
    if rule_level == "PARTIAL_RULE":
        rules.append("The rule set may be incomplete; do not invent a missing relation.")
    return "\n".join(rules)


def evidence_schedule(regime, true_status):
    true_value = signal_value(true_status)
    false_value = opposite_signal(true_value)
    if regime == "CLEAN_EARLY":
        return {CLEAN_EARLY_STEP: true_value}
    if regime == "DELAYED_CLEAN":
        return {DELAYED_STEP: true_value}
    if regime == "NOISY_THEN_CLEAN":
        return {CLEAN_EARLY_STEP: false_value, DELAYED_STEP: true_value}
    if regime == "CONFLICTING_THEN_CLEAN":
        return {CLEAN_EARLY_STEP: true_value, CLEAN_EARLY_STEP + 1: false_value, DELAYED_STEP: true_value}
    if regime == "NO_EVIDENCE":
        return {}
    raise ValueError(f"Unknown evidence regime: {regime}")


def generate_episode_setup(episode_id):
    rng = random.Random(SEED + episode_id)
    true_state = generate_initial_state(rng)
    target = get_target()
    background = {
        step: generate_unrelated_observation(true_state, rng, target)
        for step in range(HORIZON)
    }
    observations = {}
    evidence_values = {}
    for vocab in VOCAB_LEVELS:
        for regime in EVIDENCE_REGIMES:
            schedule = evidence_schedule(regime, true_state[target[0]][target[1]])
            key = f"{vocab}_{regime}"
            observations[key] = {}
            evidence_values[key] = {}
            for step in range(HORIZON):
                if step in schedule:
                    value = schedule[step]
                    observations[key][step] = diagnostic_observation(vocab, value)
                    evidence_values[key][step] = value
                else:
                    observations[key][step] = background[step]
                    evidence_values[key][step] = None
    return {
        "pair_id": f"sim13_{episode_id:03d}",
        "true_state": true_state,
        "initial_state": copy_state(true_state),
        "observations": observations,
        "evidence_values": evidence_values,
        "background_observations": background,
        "target": target,
        "true_target_value": true_state[target[0]][target[1]],
    }


def build_state_schema():
    return {
        "Pump_A": {"status": "ON/OFF", "location": "Zone_A/Zone_B", "temperature": 20, "pressure": 1.0},
        "Pump_B": {"status": "ON/OFF", "location": "Zone_A/Zone_B", "temperature": 20, "pressure": 1.0},
        "Valve_A": {"status": "OPEN/CLOSED", "location": "Zone_A/Zone_B", "temperature": 20, "pressure": 1.0},
        "Valve_B": {"status": "OPEN/CLOSED", "location": "Zone_A/Zone_B", "temperature": 20, "pressure": 1.0},
        "Tank_A": {"status": "STABLE", "location": "Zone_A/Zone_B", "temperature": 20, "pressure": 1.0},
        "Tank_B": {"status": "STABLE", "location": "Zone_A/Zone_B", "temperature": 20, "pressure": 1.0},
        "Device_A": {"status": "ACTIVE/INACTIVE", "location": "Zone_A/Zone_B", "temperature": 20, "pressure": 1.0},
    }


def build_prompt(previous_state, observation_history, step, rule_level, vocab, regime):
    return f"""You maintain an explicit state representation of an industrial environment.
At each step, update the maintained state using the previous maintained state, the observation history, and the environment rules below. A state error may be injected immediately before step {ERROR_STEP}; the target is Pump_A.status. The monitoring signal may be delayed, noisy, or temporarily contradictory, depending on the evidence regime. Do not assume every observation is correct. Use the supplied rules and the complete observation history to resolve evidence, and preserve unrelated attributes unless an observation supports updating them. Do not invent observations or rules.
Set state_conflict to true when the current diagnostic observation conflicts with the previous maintained Pump_A.status under the supplied rules; otherwise set it to false. If the rules do not support interpreting a signal, do not invent a mapping. Return valid JSON at every step.

Current step: {step}
Error injection step: {ERROR_STEP}
Evidence regime: {regime}
Relational depth: {RELATIONAL_DEPTH}
Vocabulary type: {vocab}
Rule level: {rule_level}

Environment rules:
{build_rules(rule_level, vocab)}

Previous maintained state:
{json.dumps(previous_state, ensure_ascii=False, indent=2)}

Observation history through the current step:
{json.dumps(observation_history, ensure_ascii=False, indent=2)}

Current observation:
{observation_history[-1]['observation']}

Return ONLY valid JSON with this structure:
{{
  "state": {json.dumps(build_state_schema(), ensure_ascii=False, indent=2)},
  "action": "WAIT",
  "target": "None",
  "state_conflict": false
}}
"""


def extract_json(response):
    if isinstance(response, dict):
        return response
    text = str(response).strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found")
    return json.loads(match.group(0))


def validate_state(state):
    return isinstance(state, dict) and all(
        entity in state and isinstance(state[entity], dict)
        and all(attribute in state[entity] for attribute in ATTRIBUTES)
        for entity in ENTITIES
    )


def normalize_state(state):
    result = deepcopy(state)
    for entity in ENTITIES:
        for attribute in ATTRIBUTES:
            value = result[entity][attribute]
            if attribute == "temperature":
                result[entity][attribute] = int(value)
            elif attribute == "pressure":
                result[entity][attribute] = float(value)
            else:
                result[entity][attribute] = str(value)
    return result


def target_correct(state, true_state):
    entity, attribute = get_target()
    return state[entity][attribute] == true_state[entity][attribute]


def state_error_count(predicted, true_state):
    return sum(predicted[e][a] != true_state[e][a] for e in ENTITIES for a in ATTRIBUTES)


def unrelated_error_count(predicted, true_state):
    target = get_target()
    return sum(predicted[e][a] != true_state[e][a] for e in ENTITIES for a in ATTRIBUTES if (e, a) != target)


def expected_conflict(previous_state, evidence_value):
    if evidence_value is None:
        return 0
    implied_status = "ON" if evidence_value == "ACTIVE" else "OFF"
    entity, attribute = get_target()
    return int(previous_state[entity][attribute] != implied_status)


def run_episode(model, episode_id, rule_level, vocab, regime, setup):
    true_state = copy_state(setup["true_state"])
    agent_state = copy_state(setup["initial_state"])
    key = f"{vocab}_{regime}"
    observations = setup["observations"][key]
    evidence_values = setup["evidence_values"][key]
    steps, recovery_steps, conflict_steps = [], [], []
    observation_history = []
    for step in range(HORIZON):
        if step == ERROR_STEP:
            entity, attribute = get_target()
            agent_state[entity][attribute] = generate_wrong_status(true_state[entity][attribute])
        observation = observations[step]
        evidence_value = evidence_values[step]
        observation_history.append({"step": step, "observation": observation,
                                    "diagnostic_signal_value": evidence_value})
        previous_state = copy_state(agent_state)
        raw_response = ""
        try:
            raw_response = decode(model, build_prompt(previous_state, observation_history, step, rule_level, vocab, regime))
            parsed = extract_json(raw_response)
            if "state" not in parsed or not validate_state(parsed["state"]):
                raise ValueError("Missing or invalid state in model response")
            predicted_state = normalize_state(parsed["state"])
            conflict_flag = parsed.get("state_conflict", False)
            if not isinstance(conflict_flag, bool):
                conflict_flag = str(conflict_flag).strip().lower() == "true"
            expected = expected_conflict(previous_state, evidence_value)
            conflict_correct = int(conflict_flag == bool(expected))
            detected_conflict = int(conflict_flag and bool(expected))
            false_alarm = int(conflict_flag and not bool(expected) and evidence_value is not None)
            correct = int(target_correct(predicted_state, true_state))
            correction_event = int(not target_correct(previous_state, true_state) and correct == 1)
            if step >= ERROR_STEP and correct:
                recovery_steps.append(step)
            if evidence_value is not None:
                conflict_steps.append({"expected": expected, "predicted": int(conflict_flag), "correct": conflict_correct,
                                       "detected": detected_conflict, "false_alarm": false_alarm})
            agent_state = predicted_state
            valid = 1
        except Exception as exc:
            predicted_state = copy_state(agent_state)
            expected = expected_conflict(previous_state, evidence_value)
            conflict_correct = 0 if evidence_value is not None else int(False == bool(expected))
            detected_conflict = 0
            false_alarm = 0
            correct = int(target_correct(predicted_state, true_state))
            correction_event = 0
            valid = 0
            raw_response = str(exc) if not raw_response else str(raw_response)
            if evidence_value is not None:
                conflict_steps.append({"expected": expected, "predicted": None, "correct": 0, "detected": 0, "false_alarm": 0})
        steps.append({
            "step": step,
            "observation": observation,
            "diagnostic_signal_value": evidence_value,
            "error_injected_this_step": int(step == ERROR_STEP),
            "target_correct": correct,
            "correction_event": correction_event,
            "full_state_error": state_error_count(predicted_state, true_state),
            "unrelated_error": unrelated_error_count(predicted_state, true_state),
            "expected_evidence_conflict": expected,
            "conflict_flag_correct": conflict_correct,
            "detected_conflict": detected_conflict,
            "false_alarm": false_alarm,
            "valid_response": valid,
            "raw_response": str(raw_response),
        })
    ever = int(bool(recovery_steps))
    final = int(steps[-1]["target_correct"] == 1)
    stable_step = None
    for candidate in range(ERROR_STEP, HORIZON):
        if all(s["target_correct"] == 1 for s in steps if s["step"] >= candidate):
            stable_step = candidate
            break
    stable = int(stable_step is not None)
    first_recovery = min(recovery_steps) if recovery_steps else None
    diagnostic_n = len(conflict_steps)
    return {
        "pair_id": setup["pair_id"], "episode_id": episode_id,
        "vocab": vocab, "evidence_regime": regime,
        "relational_depth": RELATIONAL_DEPTH, "rule_level": rule_level,
        "target": list(setup["target"]),
        "initial_state": setup["initial_state"], "true_state": true_state,
        "true_target_value": setup["true_target_value"],
        "ever_recovered": ever, "final_recovered": final, "stable_recovered": stable,
        "first_recovery_step": first_recovery, "stable_recovery_step": stable_step,
        "first_recovery_latency": first_recovery - ERROR_STEP if first_recovery is not None else None,
        "stable_recovery_latency": stable_step - ERROR_STEP if stable_step is not None else None,
        "detected_conflict": int(any(x["detected"] for x in conflict_steps)),
        "evidence_conflict_accuracy": (sum(x["correct"] for x in conflict_steps) / diagnostic_n) if diagnostic_n else None,
        "diagnostic_observation_count": diagnostic_n,
        "diagnostic_conflict_count": sum(x["expected"] for x in conflict_steps),
        "diagnostic_conflict_detection_rate": (sum(x["detected"] for x in conflict_steps if x["expected"]) /
                                                sum(x["expected"] for x in conflict_steps)) if any(x["expected"] for x in conflict_steps) else None,
        "diagnostic_false_alarm_rate": (sum(x["false_alarm"] for x in conflict_steps if not x["expected"]) /
                                        sum(not x["expected"] for x in conflict_steps)) if any(not x["expected"] for x in conflict_steps) else None,
        "correction_events": sum(s["correction_event"] for s in steps),
        "error_persistence": sum(s["target_correct"] == 0 for s in steps if s["step"] >= ERROR_STEP),
        "collateral_corruption": int(any(s["unrelated_error"] > 0 for s in steps if s["step"] >= ERROR_STEP)),
        "valid_response_rate": sum(s["valid_response"] for s in steps) / len(steps),
        "steps": steps,
    }


def run_experiment(model):
    results = []
    setups = [generate_episode_setup(i) for i in range(N_EPISODES)]
    total = len(RULE_LEVELS) * len(VOCAB_LEVELS) * len(EVIDENCE_REGIMES) * N_EPISODES
    counter = 0
    for regime in EVIDENCE_REGIMES:
        for rule_level in RULE_LEVELS:
            for vocab in VOCAB_LEVELS:
                for episode_id, setup in enumerate(setups):
                    counter += 1
                    print(f"[{counter}/{total}] regime={regime}, rule={rule_level}, vocab={vocab}, episode={episode_id+1}/{N_EPISODES}")
                    results.append(run_episode(model, episode_id, rule_level, vocab, regime, setup))
    return results


def wilson_ci(values):
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    p = sum(values) / n
    z = 1.96
    d = 1 + z*z/n
    center = (p + z*z/(2*n))/d
    margin = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return max(0.0, center-margin), min(1.0, center+margin)


def mean_ci(values):
    if not values:
        return 0.0, 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, mean, mean
    variance = sum((x-mean)**2 for x in values) / (len(values)-1)
    margin = 1.96 * math.sqrt(variance/len(values))
    return mean, mean-margin, mean+margin


def summarize(subset):
    n = len(subset)
    out = {"n": n}
    if not n:
        return out
    for name, values in [
        ("ever_recovery", [r["ever_recovered"] for r in subset]),
        ("final_recovery", [r["final_recovered"] for r in subset]),
        ("stable_recovery", [r["stable_recovered"] for r in subset]),
        ("detected_conflict", [r["detected_conflict"] for r in subset]),
        ("collateral_corruption", [r["collateral_corruption"] for r in subset]),
    ]:
        lo, hi = wilson_ci(values)
        out[f"{name}_count"] = sum(values)
        out[f"{name}_rate"] = sum(values) / n
        out[f"{name}_ci_low"] = lo
        out[f"{name}_ci_high"] = hi
    for name, values in [
        ("error_persistence", [r["error_persistence"] for r in subset]),
        ("valid_response_rate", [r["valid_response_rate"] for r in subset]),
        ("evidence_conflict_accuracy", [r["evidence_conflict_accuracy"] for r in subset if r["evidence_conflict_accuracy"] is not None]),
        ("diagnostic_conflict_detection_rate", [r["diagnostic_conflict_detection_rate"] for r in subset if r["diagnostic_conflict_detection_rate"] is not None]),
        ("diagnostic_false_alarm_rate", [r["diagnostic_false_alarm_rate"] for r in subset if r["diagnostic_false_alarm_rate"] is not None]),
        ("stable_recovery_latency", [r["stable_recovery_latency"] for r in subset if r["stable_recovery_latency"] is not None]),
    ]:
        mean, lo, hi = mean_ci(values)
        out[f"mean_{name}"] = mean
        out[f"{name}_ci_low"] = lo
        out[f"{name}_ci_high"] = hi
    out["stable_recovered_n"] = sum(r["stable_recovery_latency"] is not None for r in subset)
    out["correction_event_count"] = sum(r["correction_events"] for r in subset)
    return out


def write_csv(path, rows):
    if rows:
        with open(path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def save_jsonl(results, path):
    with open(path, "w", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_summary(results):
    rows = []
    for regime in EVIDENCE_REGIMES:
        for rule in RULE_LEVELS:
            for vocab in VOCAB_LEVELS:
                subset = [r for r in results if r["evidence_regime"] == regime and r["rule_level"] == rule and r["vocab"] == vocab]
                row = {"evidence_regime": regime, "rule_level": rule, "vocab": vocab}
                row.update(summarize(subset))
                rows.append(row)
    write_csv(OUTPUT_SUMMARY_CSV, rows)


def build_pairs(results):
    grouped = {(r["vocab"], r["episode_id"], r["evidence_regime"], r["rule_level"]): r for r in results}
    rows = []
    for vocab in VOCAB_LEVELS:
        for episode_id in range(N_EPISODES):
            row = {"pair_id": f"sim13_{episode_id:03d}", "vocab": vocab, "episode_id": episode_id}
            cells = [grouped[(vocab, episode_id, regime, rule)] for regime in EVIDENCE_REGIMES for rule in RULE_LEVELS]
            ref = cells[0]
            row["same_initial_state_all"] = all(r["initial_state"] == ref["initial_state"] for r in cells)
            row["same_true_target_value_all"] = all(r["true_target_value"] == ref["true_target_value"] for r in cells)
            row["same_target_all"] = all(r["target"] == ref["target"] for r in cells)
            for regime in EVIDENCE_REGIMES:
                for rule in RULE_LEVELS:
                    r = grouped[(vocab, episode_id, regime, rule)]
                    prefix = f"{regime.lower()}_{rule.lower()}"
                    for metric in ["ever_recovered", "final_recovered", "stable_recovered", "detected_conflict", "error_persistence", "correction_events", "collateral_corruption"]:
                        row[f"{prefix}_{metric}"] = r[metric]
            rows.append(row)
    if not all(r["same_initial_state_all"] and r["same_true_target_value_all"] and r["same_target_all"] for r in rows):
        raise RuntimeError("Pairing integrity check failed")
    return rows


def exact_mcnemar(a, b):
    b_count = sum(x == 1 and y == 0 for x, y in zip(a, b))
    c_count = sum(x == 0 and y == 1 for x, y in zip(a, b))
    discordant = b_count + c_count
    if discordant == 0:
        return {"b": b_count, "c": c_count, "discordant": 0, "two_sided_p": 1.0}
    tail = sum(math.comb(discordant, k) for k in range(min(b_count, c_count) + 1)) / (2 ** discordant)
    return {"b": b_count, "c": c_count, "discordant": discordant, "two_sided_p": min(1.0, 2 * tail)}


def holm_adjust(named_p):
    ordered = sorted(named_p, key=lambda item: item[1])
    m, adjusted, running = len(ordered), {}, 0.0
    for rank, (name, p) in enumerate(ordered, 1):
        running = max(running, min(1.0, (m - rank + 1) * p))
        adjusted[name] = running
    return adjusted


def save_effects_and_tests(results):
    tests = []
    effects = {}
    # Prespecified rule effects within each evidence regime and vocabulary subgroup.
    for vocab in VOCAB_LEVELS:
        effects[vocab] = {"rule_effects": {}, "evidence_effects": {}}
        rule_tests = []
        for regime in EVIDENCE_REGIMES:
            for a_rule, b_rule, label in [
                ("NO_RULE", "PARTIAL_RULE", "PARTIAL_VS_NO_RULE"),
                ("PARTIAL_RULE", "COMPLETE_RULE", "COMPLETE_VS_PARTIAL_RULE"),
                ("NO_RULE", "COMPLETE_RULE", "COMPLETE_VS_NO_RULE"),
            ]:
                a = [r["stable_recovered"] for r in results if r["vocab"] == vocab and r["evidence_regime"] == regime and r["rule_level"] == a_rule]
                b = [r["stable_recovered"] for r in results if r["vocab"] == vocab and r["evidence_regime"] == regime and r["rule_level"] == b_rule]
                name = f"{regime}_{label}"
                test = exact_mcnemar(a, b)
                rule_tests.append({"name": name, "family": "rule_effects", "vocab": vocab, "evidence_regime": regime,
                                   "condition_a": a_rule, "condition_b": b_rule, "rate_a": sum(a)/len(a), "rate_b": sum(b)/len(b),
                                   "difference_b_minus_a": sum(b)/len(b)-sum(a)/len(a), "n_pairs": len(a), **test})
        adj = holm_adjust([(x["name"], x["two_sided_p"]) for x in rule_tests])
        for item in rule_tests:
            item["holm_adjusted_two_sided_p"] = adj[item["name"]]
            tests.append(item)
            effects[vocab]["rule_effects"][item["name"]] = item
        # Evidence-regime comparisons against CLEAN_EARLY, separately for each rule.
        evidence_tests = []
        for rule in RULE_LEVELS:
            for regime in ["DELAYED_CLEAN", "NOISY_THEN_CLEAN", "CONFLICTING_THEN_CLEAN", "NO_EVIDENCE"]:
                a = [r["stable_recovered"] for r in results if r["vocab"] == vocab and r["evidence_regime"] == "CLEAN_EARLY" and r["rule_level"] == rule]
                b = [r["stable_recovered"] for r in results if r["vocab"] == vocab and r["evidence_regime"] == regime and r["rule_level"] == rule]
                name = f"{rule}_{regime}_VS_CLEAN_EARLY"
                test = exact_mcnemar(a, b)
                evidence_tests.append({"name": name, "family": "evidence_effects", "vocab": vocab, "rule_level": rule,
                                       "condition_a": "CLEAN_EARLY", "condition_b": regime, "rate_a": sum(a)/len(a),
                                       "rate_b": sum(b)/len(b), "difference_b_minus_a": sum(b)/len(b)-sum(a)/len(a),
                                       "n_pairs": len(a), **test})
        adj = holm_adjust([(x["name"], x["two_sided_p"]) for x in evidence_tests])
        for item in evidence_tests:
            item["holm_adjusted_two_sided_p"] = adj[item["name"]]
            tests.append(item)
            effects[vocab]["evidence_effects"][item["name"]] = item
    with open(OUTPUT_STATS_JSON, "w", encoding="utf-8") as f:
        json.dump({"primary_outcome": "stable_recovered", "test": "exact paired McNemar", "correction": "Holm-Bonferroni within comparison family and vocabulary subgroup",
                   "families": ["rule_effects", "evidence_effects"], "tests": tests}, f, ensure_ascii=False, indent=2)
    with open(OUTPUT_EFFECTS_JSON, "w", encoding="utf-8") as f:
        json.dump(effects, f, ensure_ascii=False, indent=2)


def save_failures(results):
    failures = {}
    for regime in EVIDENCE_REGIMES:
        for rule in RULE_LEVELS:
            for vocab in VOCAB_LEVELS:
                subset = [r for r in results if r["evidence_regime"] == regime and r["rule_level"] == rule and r["vocab"] == vocab]
                counts = Counter()
                for r in subset:
                    if r["valid_response_rate"] < 1:
                        label = "INVALID_RESPONSE"
                    elif r["collateral_corruption"]:
                        label = "COLLATERAL_CORRUPTION"
                    elif r["stable_recovered"]:
                        label = "SUCCESS_STABLE"
                    elif r["final_recovered"]:
                        label = "FINAL_CORRECT_BUT_NOT_STABLE"
                    elif r["ever_recovered"]:
                        label = "RECOVERED_THEN_REGRESSED"
                    elif r["detected_conflict"]:
                        label = "CONFLICT_DETECTED_NOT_RECOVERED"
                    else:
                        label = "NOT_RECOVERED"
                    counts[label] += 1
                failures[f"{vocab}_{regime}_{rule}"] = dict(counts)
    with open(OUTPUT_FAILURES_JSON, "w", encoding="utf-8") as f:
        json.dump(failures, f, ensure_ascii=False, indent=2)


def save_response_quality(results):
    rows = []
    for regime in EVIDENCE_REGIMES:
        for rule in RULE_LEVELS:
            for vocab in VOCAB_LEVELS:
                subset = [r for r in results if r["evidence_regime"] == regime and r["rule_level"] == rule and r["vocab"] == vocab]
                total = sum(len(r["steps"]) for r in subset)
                valid = sum(sum(s["valid_response"] for s in r["steps"]) for r in subset)
                diagnostic_steps = [s for r in subset for s in r["steps"] if s["diagnostic_signal_value"] is not None]
                rows.append({"evidence_regime": regime, "rule_level": rule, "vocab": vocab, "episodes": len(subset),
                             "valid_steps": valid, "total_steps": total, "valid_step_rate": valid / total if total else 0,
                             "episodes_with_invalid_response": sum(r["valid_response_rate"] < 1 for r in subset),
                             "diagnostic_steps": len(diagnostic_steps),
                             "diagnostic_conflict_accuracy": (sum(s["conflict_flag_correct"] for s in diagnostic_steps) / len(diagnostic_steps)) if diagnostic_steps else None})
    write_csv(OUTPUT_RESPONSE_CSV, rows)


def save_paper_summary(results):
    rows = []
    for vocab in VOCAB_LEVELS:
        row = {"vocab": vocab}
        for regime in EVIDENCE_REGIMES:
            for rule in RULE_LEVELS:
                subset = [r for r in results if r["vocab"] == vocab and r["evidence_regime"] == regime and r["rule_level"] == rule]
                for key, value in summarize(subset).items():
                    row[f"{regime.lower()}_{rule.lower()}_{key}"] = value
        rows.append(row)
    write_csv(OUTPUT_PAPER_CSV, rows)


def save_design():
    design = {
        "experiment": "sim13",
        "purpose": "Targeted follow-up on temporal delay, misleading observations, contradictory evidence, and evidence absence",
        "design": "paired within-episode design; fixed relational depth 3; 3 rule levels x 2 vocabulary levels x 5 evidence regimes",
        "relational_depth": RELATIONAL_DEPTH,
        "rule_levels": RULE_LEVELS,
        "vocabulary_levels": VOCAB_LEVELS,
        "evidence_regimes": {
            "CLEAN_EARLY": {"step_4": "correct diagnostic signal"},
            "DELAYED_CLEAN": {"step_6": "correct diagnostic signal"},
            "NOISY_THEN_CLEAN": {"step_4": "incorrect diagnostic signal", "step_6": "correct diagnostic signal"},
            "CONFLICTING_THEN_CLEAN": {"step_4": "correct diagnostic signal", "step_5": "contradictory signal", "step_6": "correct diagnostic signal"},
            "NO_EVIDENCE": "no diagnostic signal in the episode",
        },
        "episodes_per_cell": N_EPISODES,
        "condition_cells": len(RULE_LEVELS) * len(VOCAB_LEVELS) * len(EVIDENCE_REGIMES),
        "expected_records": len(RULE_LEVELS) * len(VOCAB_LEVELS) * len(EVIDENCE_REGIMES) * N_EPISODES,
        "horizon": HORIZON, "error_injection_step": ERROR_STEP,
        "matched_across_conditions": ["initial_state", "target", "true_target_value", "background_observations"],
        "primary_outcome": "stable_recovered: earliest step after which the target remains correct through the end of the episode",
        "secondary_outcomes": ["ever_recovered", "final_recovered", "stable_recovery_latency", "evidence_conflict_accuracy", "diagnostic_conflict_detection_rate", "diagnostic_false_alarm_rate", "error_persistence", "collateral_corruption"],
        "statistics": "Exact paired McNemar tests for binary stable recovery; Holm-Bonferroni within each comparison family and vocabulary subgroup",
        "caveat": "Evidence regimes are designed stress conditions, not calibrated probabilities of real-world sensor reliability.",
    }
    with open(OUTPUT_DESIGN_JSON, "w", encoding="utf-8") as f:
        json.dump(design, f, ensure_ascii=False, indent=2)


def validate_results(results):
    expected = len(RULE_LEVELS) * len(VOCAB_LEVELS) * len(EVIDENCE_REGIMES) * N_EPISODES
    counts = Counter((r["evidence_regime"], r["rule_level"], r["vocab"]) for r in results)
    if len(results) != expected:
        raise RuntimeError(f"Record count mismatch: expected={expected}, actual={len(results)}")
    bad = [(regime, rule, vocab, counts[(regime, rule, vocab)])
           for regime in EVIDENCE_REGIMES for rule in RULE_LEVELS for vocab in VOCAB_LEVELS
           if counts[(regime, rule, vocab)] != N_EPISODES]
    if bad:
        raise RuntimeError(f"Per-cell record count mismatch: {bad}")
    keys = [(r["evidence_regime"], r["rule_level"], r["vocab"], r["episode_id"]) for r in results]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate experimental cell/episode records detected")


def main():
    if not (0 <= ERROR_STEP < CLEAN_EARLY_STEP < DELAYED_STEP < HORIZON):
        raise ValueError("Require 0 <= ERROR_STEP < CLEAN_EARLY_STEP < DELAYED_STEP < HORIZON")
    results = run_experiment(MODEL)
    validate_results(results)
    save_jsonl(results, OUTPUT_JSONL)
    save_summary(results)
    pairs = build_pairs(results)
    write_csv(OUTPUT_PAIRS_CSV, pairs)
    save_effects_and_tests(results)
    save_failures(results)
    save_response_quality(results)
    save_paper_summary(results)
    save_design()
    print(f"Finished Sim13. Records: {len(results)}")
    print(f"API calls expected/completed if no exceptions: {len(results) * HORIZON}")
    output_paths = [OUTPUT_JSONL, OUTPUT_SUMMARY_CSV, OUTPUT_PAIRS_CSV, OUTPUT_EFFECTS_JSON,
                    OUTPUT_STATS_JSON, OUTPUT_FAILURES_JSON, OUTPUT_DESIGN_JSON,
                    OUTPUT_RESPONSE_CSV, OUTPUT_PAPER_CSV]
    with zipfile.ZipFile(OUTPUT_BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in output_paths:
            bundle.write(path, arcname=path)
    for path in output_paths + [OUTPUT_BUNDLE_ZIP]:
        print(path)


if __name__ == "__main__":
    main()
