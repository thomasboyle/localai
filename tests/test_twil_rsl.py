"""Focused unit & end-to-end tests for TwIL Recursive Self-Learning (mcp/twil_rsl.py)."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_mod(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rsl = _load_mod("_test_twil_rsl", "mcp/twil_rsl.py")


# ---------------------------------------------------------------------------
# 1. Sandbox AST safety & isolation
# ---------------------------------------------------------------------------

def test_sandbox_blocks_unsafe_code_and_enforces_timeout():
    v = rsl.SandboxedVerifier(timeout_s=1.0)

    unsafe_samples = [
        "import os\nos.listdir('.')",
        "from subprocess import run\nrun(['echo', 'hi'])",
        "open('/etc/passwd').read()",
        "__import__('os').getcwd()",
        "eval('1+1')",
        "().__class__.__bases__[0].__subclasses__()",
        "from . import foo",
    ]
    for code in unsafe_samples:
        err = rsl.check_safe_ast(code)
        assert err is not None, f"expected AST rejection for: {code}"
        res = v.run_python(code)
        assert not res.ok and "safety:" in res.error

    # Pure math/stdlib computation passes cleanly
    ok_res = v.run_python("import math\nfrom fractions import Fraction\nprint(Fraction(1, 3) + Fraction(1, 6), math.gcd(24, 36))")
    assert ok_res.ok and "1/2 12" in ok_res.stdout

    # Infinite loop hits hard timeout
    loop_res = v.run_python("while True:\n    pass", timeout_s=0.4)
    assert not loop_res.ok and "timeout" in loop_res.error


# ---------------------------------------------------------------------------
# 2. All 4 zero-data task modalities + anti-gaming validation
# ---------------------------------------------------------------------------

def test_zero_data_task_modalities_and_anti_gaming():
    v = rsl.SandboxedVerifier(timeout_s=3.0)

    # Deduction: exact output oracle + string literal extraction
    ded_task, msg = v.build_deduction_task(
        program_code="def f(n):\n    return sum(i * i for i in range(1, n + 1))",
        input_expr="5",
        domain="math",
        difficulty=2,
        generation=1,
    )
    assert ded_task is not None and msg == "ok"
    ok, _, _ = v.verify_solution(ded_task, '<think>1+4+9+16+25=55</think>\n{"answer": 55}')
    assert ok
    ok_bad, fb, _ = v.verify_solution(ded_task, '{"answer": 54}')
    assert not ok_bad and "55" in fb

    # String-valued deduction task: bare string in JSON must not raise NameError
    str_task, _ = v.build_deduction_task(
        program_code="def f(s):\n    return s[::-1]",
        input_expr="'twil'",
        domain="algorithms",
        difficulty=1,
        generation=1,
    )
    assert str_task is not None
    ok_str, _, _ = v.verify_solution(str_task, '{"answer": "liwt"}')
    assert ok_str

    # Abduction: any valid pre-image passes (e.g. -7 for f(x)=x*x when witness was 7)
    abd_task, msg = v.build_abduction_task(
        program_code="def f(x):\n    return x * x + 1",
        witness_input_expr="7",
        domain="math",
        difficulty=3,
        generation=1,
    )
    assert abd_task is not None and msg == "ok"
    ok_alt, _, _ = v.verify_solution(abd_task, '{"answer": -7}')
    assert ok_alt
    ok_wrong, _, _ = v.verify_solution(abd_task, '{"answer": 6}')
    assert not ok_wrong

    # Induction: general solution passes, hardcoded public-only cheats fail on hidden tests
    ind_task, msg = v.build_induction_task(
        description="Return the sum of even numbers in a list of integers.",
        spec_code="def solve(nums):\n    return sum(x for x in nums if x % 2 == 0)",
        public_inputs=["[1, 2, 3, 4]", "[5, 7]"],
        hidden_inputs=["[0, -2, 8]", "[-3, -4, 10]"],
        domain="algorithms",
        difficulty=2,
        generation=1,
    )
    assert ind_task is not None and msg == "ok"
    good_code = "```python\ndef solve(nums):\n    return sum(v for v in nums if v % 2 == 0)\n```"
    cheat_code = "```python\ndef solve(nums):\n    return 6 if nums == [1, 2, 3, 4] else 0\n```"
    assert v.verify_solution(ind_task, good_code)[0] is True
    assert v.verify_solution(ind_task, cheat_code)[0] is False

    # Trivial constant induction spec is rejected
    triv_ind, triv_msg = v.build_induction_task(
        description="Always return 1.",
        spec_code="def solve(x):\n    return 1",
        public_inputs=["1", "2"],
        hidden_inputs=["3", "4"],
        domain="algorithms",
        difficulty=1,
        generation=1,
    )
    assert triv_ind is None and "constant" in triv_msg

    # Proof check: valid property passes; trivial always-True verifier is rejected by decoy gate
    prf_task, msg = v.build_proof_check_task(
        description="Find a 2-tuple (a, b) of positive integers with a < b and a*a + b*b == 25.",
        verifier_code="def verify(ans):\n    return isinstance(ans, tuple) and len(ans) == 2 and 0 < ans[0] < ans[1] and ans[0]**2 + ans[1]**2 == 25",
        witness_answer_expr="(3, 4)",
        domain="math",
        difficulty=3,
        generation=1,
    )
    assert prf_task is not None and msg == "ok"
    assert v.verify_solution(prf_task, '{"answer": "(3, 4)"}')[0] is True
    assert v.verify_solution(prf_task, '{"answer": "(4, 3)"}')[0] is False

    triv_prf, triv_prf_msg = v.build_proof_check_task(
        description="Anything works",
        verifier_code="def verify(ans):\n    return True",
        witness_answer_expr="42",
        domain="math",
        difficulty=1,
        generation=1,
    )
    assert triv_prf is None and "trivial verifier" in triv_prf_msg


# ---------------------------------------------------------------------------
# 3. Execution-guided recursive solving (depth 0 fail -> depth 1 pass)
# ---------------------------------------------------------------------------

class _RepairMockLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any):
        self.calls += 1
        last = messages[-1]["content"]
        if "Deterministic verification FAILED" in last:
            return rsl.LLMResponse(content='{"answer": 55}', reasoning="fixed sum", completion_tokens=80)
        return rsl.LLMResponse(content='{"answer": 30}', reasoning="missed 5*5", completion_tokens=120)


def test_recursive_solver_repairs_failure_from_sandbox_feedback(tmp_path):
    v = rsl.SandboxedVerifier()
    task, _ = v.build_deduction_task(
        program_code="def f(n):\n    return sum(i * i for i in range(1, n + 1))",
        input_expr="5",
        domain="math",
        difficulty=2,
        generation=1,
    )
    assert task is not None
    bank = rsl.CognitiveBank(tmp_path / "rsl")
    llm = _RepairMockLLM()
    best, rollouts = asyncio.run(rsl.solve_task_recursive(llm, v, bank, task, refine_depth=2))
    assert best.passed is True
    assert best.depth == 1
    assert len(rollouts) == 2
    assert rollouts[0].passed is False and "55" in rollouts[0].verifier_feedback


# ---------------------------------------------------------------------------
# 4. End-to-end recursive self-learning: frozen-weight conditioning improves
#    verified validation accuracy across generations & unlocks parked tasks
# ---------------------------------------------------------------------------

class _ConditionedFrozenLLM:
    """Simulates a frozen-weight model whose pass@1 accuracy genuinely depends on
    whether the right general principle is present in its retrieved context."""

    def __init__(self) -> None:
        self.proposal_idx = 0
        self.propose_queue = [
            # Task 1 (math/proof_check): modular inverse / CRT reasoning
            json.dumps({
                "description": "Find the smallest positive integer x such that x % 5 == 3 and x % 7 == 4.",
                "verifier_code": "def verify(ans):\n    return isinstance(ans, int) and ans > 0 and ans % 5 == 3 and ans % 7 == 4 and ans < 35",
                "witness_answer_expr": "18",
            }),
            # Task 2 (algorithms/induction): prefix-sum subarray count with zero-prefix initialization
            json.dumps({
                "description": "Count contiguous subarrays whose elements sum to k.",
                "spec_code": (
                    "def solve(nums, k):\n"
                    "    counts = {0: 1}\n"
                    "    acc = 0\n"
                    "    total = 0\n"
                    "    for x in nums:\n"
                    "        acc += x\n"
                    "        total += counts.get(acc - k, 0)\n"
                    "        counts[acc] = counts.get(acc, 0) + 1\n"
                    "    return total\n"
                ),
                "public_inputs": ["([1, 1, 1], 2)", "([1, 2, 3], 3)"],
                "hidden_inputs": ["([0, 0], 0)", "([3, -3, 3], 3)", "([-1, -1, 1], 0)"],
            }),
        ]

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any):
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]

        # Proposer role: respond matching the requested modality
        if "Curriculum Proposer" in sys_msg:
            if "Modality: induction" in user_msg:
                payload = self.propose_queue[1]
            else:
                payload = self.propose_queue[0]
            self.proposal_idx += 1
            return rsl.LLMResponse(content=payload, completion_tokens=150)

        # Reflector role: extract general principles & a verified helper primitive from contrastive pairs
        if "Contrastive Self-Distillation Engine" in sys_msg:
            muts = []
            if "x % 5 == 3" in user_msg:
                muts.append({
                    "op": "add_principle",
                    "domain": "math",
                    "title": "Enumerate congruence residues by larger modulus",
                    "rule": "For simultaneous modular congruences x % m1 == r1 and x % m2 == r2, step by the larger modulus (m2*k + r2) and check mod m1 instead of guessing.",
                    "failure_mode": "off-by-one residue guess",
                    "tags": ["modular", "congruence", "remainder", "crt"],
                })
            if "contiguous subarrays" in user_msg:
                muts.append({
                    "op": "add_principle",
                    "domain": "algorithms",
                    "title": "Seed prefix-sum frequency map with {0: 1}",
                    "rule": "When counting subarrays summing to k via prefix sums, initialize counts = {0: 1} before iterating so subarrays starting at index 0 are counted.",
                    "failure_mode": "missing zero-prefix subarrays",
                    "tags": ["prefix", "subarray", "sum", "counts"],
                })
                muts.append({
                    "op": "add_primitive",
                    "domain": "algorithms",
                    "name": "count_subarrays_sum",
                    "signature": "def count_subarrays_sum(nums, k) -> int",
                    "code": (
                        "def count_subarrays_sum(nums, k):\n"
                        "    counts = {0: 1}\n"
                        "    acc = 0\n"
                        "    ans = 0\n"
                        "    for x in nums:\n"
                        "        acc += x\n"
                        "        ans += counts.get(acc - k, 0)\n"
                        "        counts[acc] = counts.get(acc, 0) + 1\n"
                        "    return ans\n"
                    ),
                    "self_test": "assert count_subarrays_sum([1, 2, 3], 3) == 2\nassert count_subarrays_sum([0, 0], 0) == 3",
                    "tags": ["prefix", "subarray"],
                })
            return rsl.LLMResponse(content=json.dumps({"mutations": muts}), completion_tokens=180)

        # Solver role: frozen capability conditioned strictly on retrieved context OR execution feedback
        all_text = "\n".join(m["content"] for m in messages)
        is_repair = "Deterministic verification FAILED" in user_msg

        if "x % 5 == 3 and x % 7 == 4" in all_text:
            has_principle = "larger modulus" in sys_msg
            if has_principle or is_repair:
                return rsl.LLMResponse(content='{"answer": 18}', completion_tokens=90 if has_principle else 180)
            return rsl.LLMResponse(content='{"answer": 13}', completion_tokens=140)

        if "x % 5 == 2 and x % 7 == 5" in all_text:
            # Previously parked harder modular congruence problem: unlocked ONLY once CRT principle is promoted!
            if "larger modulus" in sys_msg:
                return rsl.LLMResponse(content='{"answer": 12}', completion_tokens=95)
            return rsl.LLMResponse(content='{"answer": 17}', completion_tokens=150)

        if "contiguous subarrays" in all_text:
            has_principle = "{0: 1}" in sys_msg
            if has_principle or is_repair:
                code = (
                    "```python\ndef solve(nums, k):\n"
                    "    counts = {0: 1}\n    acc = 0\n    total = 0\n"
                    "    for x in nums:\n        acc += x\n        total += counts.get(acc - k, 0)\n"
                    "        counts[acc] = counts.get(acc, 0) + 1\n    return total\n```"
                )
                return rsl.LLMResponse(content=code, completion_tokens=110)
            # Buggy baseline missing {0: 1} initialization
            buggy = (
                "```python\ndef solve(nums, k):\n"
                "    counts = {}\n    acc = 0\n    total = 0\n"
                "    for x in nums:\n        acc += x\n        total += counts.get(acc - k, 0)\n"
                "        counts[acc] = counts.get(acc, 0) + 1\n    return total\n```"
            )
            return rsl.LLMResponse(content=buggy, completion_tokens=160)

        return rsl.LLMResponse(content='{"answer": 0}', completion_tokens=50)


def test_recursive_self_learning_improves_accuracy_and_unlocks_parked_task(tmp_path):
    bank = rsl.CognitiveBank(tmp_path / ".agent" / "rsl")
    verifier = rsl.SandboxedVerifier(timeout_s=3.0)

    # Pre-seed a parked frontier task (simulating a task Generation 0 could not solve)
    parked_task, msg = verifier.build_proof_check_task(
        description="Find the smallest positive integer x such that x % 5 == 2 and x % 7 == 5.",
        verifier_code="def verify(ans):\n    return isinstance(ans, int) and ans > 0 and ans % 5 == 2 and ans % 7 == 5 and ans < 35",
        witness_answer_expr="12",
        domain="math",
        difficulty=4,
        generation=0,
    )
    assert parked_task is not None and msg == "ok"
    bank.park_frontier_task(parked_task)

    llm = _ConditionedFrozenLLM()
    events: list[dict[str, Any]] = []
    learner = rsl.RecursiveSelfLearner(llm, bank, verifier, on_event=events.append)

    # Start Generation 1 on math:proof_check
    for k, cell in bank.curriculum.cells.items():
        if k != "math:proof_check":
            cell.total_tasks = 2

    # Generation 1: proposes & verifies its own math/proof_check task, fails baseline, repairs, distills, promotes!
    rec1 = asyncio.run(learner.run_generation(rsl.RSLConfig(tasks_per_gen=1, k_rollouts=1, refine_depth=1)))
    assert rec1.promoted is True
    assert rec1.generation == 1
    assert rec1.before_pass_rate == 0.0
    assert rec1.after_pass_rate == 1.0
    assert rec1.regressions == 0
    assert rec1.improvements >= 1
    assert len(bank.active_principles()) == 1
    assert (bank.snapshots_dir / "gen_0001.json").is_file()

    # Generation 2: revisits the previously-parked task and solves it thanks to Gen 1's principle,
    # AND learns a new induction principle + verified helper primitive!
    # Force next slot to algorithms:induction to test induction + primitive verification
    bank.curriculum.cells["algorithms:induction"].total_tasks = 0
    for k, cell in bank.curriculum.cells.items():
        if k != "algorithms:induction":
            cell.total_tasks = 5
    rec2 = asyncio.run(learner.run_generation(rsl.RSLConfig(tasks_per_gen=1, k_rollouts=1, refine_depth=1, revisit_limit=2)))
    assert rec2.parked_solved == 1
    assert rec2.promoted is True
    assert rec2.generation == 2
    assert rec2.after_pass_rate == 1.0
    assert rec2.after_pass_rate > rec2.before_pass_rate
    assert len(bank.active_primitives()) == 1
    assert bank.active_primitives()[0].name == "count_subarrays_sum"
    assert (bank.snapshots_dir / "gen_0002.json").is_file()

    # Rollback cleanly restores Generation 1 snapshot
    assert bank.rollback(1) is True
    assert bank.generation == 1
    assert len(bank.active_primitives()) == 0
    assert len(bank.active_principles()) == 1


# ---------------------------------------------------------------------------
# 5. Anti-collapse guarantee: Monotonic Gate rejects bad/regressing updates
#    and promotes lossless efficiency / compression wins
# ---------------------------------------------------------------------------

def test_monotonic_gate_prevents_regression_and_rewards_compression():
    cfg = rsl.RSLConfig(min_token_saving=0.10, max_allowed_regressions=0)
    before = rsl.EvalSummary(
        pass_rate=0.75, passed=3, total=4, mean_tokens=200.0,
        per_task={"t1": True, "t2": True, "t3": True, "t4": False},
        per_task_tokens={"t1": 200, "t2": 200, "t3": 200, "t4": 200},
        per_task_principles={},
    )

    # Case A: Regression -> MUST reject
    worse = rsl.EvalSummary(
        pass_rate=0.50, passed=2, total=4, mean_tokens=150.0,
        per_task={"t1": True, "t2": False, "t3": True, "t4": False},
        per_task_tokens={"t1": 150, "t2": 150, "t3": 150, "t4": 150},
        per_task_principles={},
    )
    ok, reason, regs, _ = rsl.RecursiveSelfLearner.decide_promotion(
        before, worse, before_principle_count=3, after_principle_count=4, cfg=cfg
    )
    assert not ok and regs == 1 and "regressed" in reason

    # Case B: Equal accuracy, same tokens, more principles -> MUST reject bloat
    bloat = rsl.EvalSummary(
        pass_rate=0.75, passed=3, total=4, mean_tokens=198.0,
        per_task={"t1": True, "t2": True, "t3": True, "t4": False},
        per_task_tokens={"t1": 198, "t2": 198, "t3": 198, "t4": 198},
        per_task_principles={},
    )
    ok, _, _, _ = rsl.RecursiveSelfLearner.decide_promotion(
        before, bloat, before_principle_count=3, after_principle_count=4, cfg=cfg
    )
    assert not ok

    # Case C: Equal accuracy, zero regressions, strict token reduction -> PROMOTE
    faster = rsl.EvalSummary(
        pass_rate=0.75, passed=3, total=4, mean_tokens=160.0,
        per_task={"t1": True, "t2": True, "t3": True, "t4": False},
        per_task_tokens={"t1": 160, "t2": 160, "t3": 160, "t4": 160},
        per_task_principles={},
    )
    ok, reason, regs, _ = rsl.RecursiveSelfLearner.decide_promotion(
        before, faster, before_principle_count=3, after_principle_count=3, cfg=cfg
    )
    assert ok and regs == 0 and "efficiency" in reason

    # Case D: Equal accuracy, zero regressions, fewer principles (merge) -> PROMOTE
    ok, reason, regs, _ = rsl.RecursiveSelfLearner.decide_promotion(
        before, bloat, before_principle_count=4, after_principle_count=2, cfg=cfg
    )
    assert ok and regs == 0 and "compression" in reason


# ---------------------------------------------------------------------------
# 6. LiveSession._system() integration (zero diff when empty; injects when promoted)
# ---------------------------------------------------------------------------

def test_live_session_system_prompt_integrates_rsl_playbook_cleanly(tmp_path):
    agent_mod = _load_mod("agent", "mcp/agent.py")
    live_mod = _load_mod("live", "mcp/live.py")

    ws = agent_mod.Workspace(tmp_path)
    cfg = agent_mod.Config(url="http://127.0.0.1:8081/v1", workdir=tmp_path)
    tb = agent_mod.ToolBox()
    perms = agent_mod.Permissions("ask")

    sess = live_mod.LiveSession(cfg, ws, tb, perms, on_event=lambda e: None)
    base_sys = sess._system()
    assert "Self-learned TwIL reasoning playbook" not in base_sys

    # Persist a promoted CognitiveBank in the workspace and refresh
    bank = rsl.load_workspace_bank(tmp_path)
    bank.generation = 1
    bank.apply_mutations([{
        "op": "add_principle",
        "domain": "math",
        "title": "Check boundary conditions",
        "rule": "Verify n=0, n=1, and negative inputs before finalizing any closed-form formula.",
    }], generation=1)
    bank.save(snapshot=True)

    sess.refresh_rsl_playbook()
    updated_sys = sess._system()
    assert "Self-learned TwIL reasoning playbook (gen 1" in updated_sys
    assert "Check boundary conditions" in updated_sys
    # Stable across calls (preserves llama.cpp KV prefix cache)
    assert sess._system() == updated_sys


# ---------------------------------------------------------------------------
# 7. Timed Neural Enhancement Pass + Safe Mid-Run Stop + Start -> End Score
# ---------------------------------------------------------------------------

def test_timed_enhancement_pass_quantifies_start_and_end_values(tmp_path):
    bank = rsl.CognitiveBank(tmp_path / ".agent" / "rsl")
    verifier = rsl.SandboxedVerifier(timeout_s=3.0)
    llm = _ConditionedFrozenLLM()
    for k, cell in bank.curriculum.cells.items():
        if k != "math:proof_check":
            cell.total_tasks = 2

    learner = rsl.RecursiveSelfLearner(llm, bank, verifier)
    report = asyncio.run(
        learner.run_timed_pass(
            rsl.TimedPassConfig(
                duration_seconds=30.0,
                rsl_cfg=rsl.RSLConfig(tasks_per_gen=1, k_rollouts=1, refine_depth=1),
                max_generations=1,
            )
        )
    )
    assert report.stopped_safely is True
    assert report.stop_reason == "max_generations"
    assert report.start_generation == 0
    assert report.end_generation == 1
    assert report.generations_promoted == 1
    assert report.eval_total >= 1
    assert report.start_value == 0.0
    assert report.end_value == 100.0
    assert report.delta == 100.0
    assert report.principles_before == 0 and report.principles_after == 1

    # Persisted cleanly in bank.json & status_summary()
    reloaded = rsl.CognitiveBank(tmp_path / ".agent" / "rsl")
    assert reloaded.last_pass is not None
    assert reloaded.last_pass.start_value == 0.0
    assert reloaded.last_pass.end_value == 100.0
    assert reloaded.status_summary()["last_pass"]["delta"] == 100.0


class _SlowOnSecondGenLLM(_ConditionedFrozenLLM):
    """Completes Gen 1 normally, then blocks on Gen 2's proposer to test safe mid-flight stop."""

    def __init__(self) -> None:
        super().__init__()
        self.propose_calls = 0
        self.gen2_started = asyncio.Event()

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any):
        if "Curriculum Proposer" in messages[0]["content"]:
            self.propose_calls += 1
            if self.propose_calls >= 2:
                self.gen2_started.set()
                await asyncio.sleep(10.0)
        return await super().generate(messages, **kwargs)


def test_timed_enhancement_pass_stops_safely_mid_generation_and_preserves_gain(tmp_path):
    bank = rsl.CognitiveBank(tmp_path / ".agent" / "rsl")
    verifier = rsl.SandboxedVerifier(timeout_s=3.0)
    llm = _SlowOnSecondGenLLM()
    for k, cell in bank.curriculum.cells.items():
        if k != "math:proof_check":
            cell.total_tasks = 2

    async def _run():
        stop_ev = asyncio.Event()
        learner = rsl.RecursiveSelfLearner(llm, bank, verifier)

        async def _trigger_stop():
            await llm.gen2_started.wait()
            await asyncio.sleep(0.05)
            stop_ev.set()

        stopper = asyncio.create_task(_trigger_stop())
        report = await learner.run_timed_pass(
            rsl.TimedPassConfig(
                duration_seconds=60.0,
                rsl_cfg=rsl.RSLConfig(tasks_per_gen=1, k_rollouts=1, refine_depth=1),
            ),
            stop_event=stop_ev,
        )
        await stopper
        return report

    report = asyncio.run(_run())
    assert report.stopped_safely is True
    assert report.stop_reason == "stopped"
    assert report.elapsed_seconds < 4.0  # Did NOT wait for the 10s blocked Gen 2 call
    # Gen 1's promoted state is intact and quantified cleanly!
    assert bank.generation == 1
    assert len(bank.active_principles()) == 1
    assert report.start_generation == 0 and report.end_generation == 1
    assert report.start_value == 0.0
    assert report.end_value == 100.0
    assert report.delta == 100.0


# ---------------------------------------------------------------------------
# 8. Per-model isolation & live model switching
# ---------------------------------------------------------------------------

def test_per_model_bank_isolation_and_live_session_switching(tmp_path):
    assert rsl.normalize_model_key(r"D:\Models\TwIL-8B-Q4_K_M-balanced.gguf") == "twil-8b-q4_k_m-balanced"
    assert rsl.normalize_model_key("/models/TwIL-8B-Q4_K_M-balanced.gguf") == "twil-8b-q4_k_m-balanced"
    assert rsl.normalize_model_key("/models/Inkling-2-Mini-UD-Q4_K_M.gguf") == "inkling-2-mini-ud-q4_k_m"
    assert rsl.normalize_model_key("local") == "default"
    assert rsl.normalize_model_key("") == "default"

    twil_path = "/models/TwIL-8B-Q4_K_M-balanced.gguf"
    inkling_path = "/models/Inkling-2-Mini-UD-Q4_K_M.gguf"
    untrained_path = "/models/Nanbeige4-3B-Q8_0.gguf"

    twil_bank = rsl.load_workspace_bank(tmp_path, model_id=twil_path)
    twil_bank.generation = 2
    twil_bank.apply_mutations([{
        "op": "add_principle",
        "domain": "math",
        "title": "TwIL modular residue rule",
        "rule": "Step by the larger modulus when solving simultaneous modular congruences.",
    }], generation=2)
    twil_bank.save(snapshot=True)

    inkling_bank = rsl.load_workspace_bank(tmp_path, model_id=inkling_path)
    inkling_bank.generation = 1
    inkling_bank.apply_mutations([{
        "op": "add_principle",
        "domain": "algorithms",
        "title": "Inkling DP sentinel rule",
        "rule": "Initialize dynamic programming tables with explicit sentinel bounds before loops.",
    }], generation=1)
    inkling_bank.save(snapshot=True)

    assert twil_bank.bank_file == tmp_path / ".agent" / "rsl" / "models" / "twil-8b-q4_k_m-balanced" / "bank.json"
    assert inkling_bank.bank_file == tmp_path / ".agent" / "rsl" / "models" / "inkling-2-mini-ud-q4_k_m" / "bank.json"

    listed = {item["model_key"]: item["generation"] for item in rsl.list_model_banks(tmp_path)}
    assert listed == {"twil-8b-q4_k_m-balanced": 2, "inkling-2-mini-ud-q4_k_m": 1}

    # LiveSession swaps playbooks cleanly when switching models
    agent_mod = _load_mod("agent", "mcp/agent.py")
    live_mod = _load_mod("live", "mcp/live.py")
    ws = agent_mod.Workspace(tmp_path)
    cfg = agent_mod.Config(url="http://127.0.0.1:8081/v1", workdir=tmp_path)
    sess = live_mod.LiveSession(cfg, ws, agent_mod.ToolBox(), agent_mod.Permissions("ask"), on_event=lambda e: None)

    sess.set_rsl_model(twil_path)
    s_twil = sess._system()
    assert "TwIL modular residue rule" in s_twil
    assert "Inkling DP sentinel rule" not in s_twil

    sess._warmed_key = "cached-prefix"
    sess.set_rsl_model(inkling_path)
    s_inkling = sess._system()
    assert sess._warmed_key == ""
    assert "Inkling DP sentinel rule" in s_inkling
    assert "TwIL modular residue rule" not in s_inkling

    sess.set_rsl_model(untrained_path)
    s_untrained = sess._system()
    assert "Self-learned TwIL reasoning playbook" not in s_untrained


def test_per_model_pass_history_accumulates_and_migrates_legacy(tmp_path):
    twil_path = "/models/TwIL-8B-Q4_K_M-balanced.gguf"
    inkling_path = "/models/Inkling-2-Mini-UD-Q4_K_M.gguf"
    verifier = rsl.SandboxedVerifier(timeout_s=3.0)

    # Run two timed passes on TwIL and confirm pass_history accumulates in order
    bank_a = rsl.load_workspace_bank(tmp_path, model_id=twil_path)
    llm_a = _ConditionedFrozenLLM()
    for k, cell in bank_a.curriculum.cells.items():
        if k != "math:proof_check":
            cell.total_tasks = 2
    learner_a = rsl.RecursiveSelfLearner(llm_a, bank_a, verifier)
    rep1 = asyncio.run(
        learner_a.run_timed_pass(
            rsl.TimedPassConfig(
                duration_seconds=20.0,
                rsl_cfg=rsl.RSLConfig(tasks_per_gen=1, k_rollouts=1, refine_depth=1),
                max_generations=1,
            )
        )
    )
    # Second pass on algorithms:induction
    bank_a.curriculum.cells["algorithms:induction"].total_tasks = 0
    for k, cell in bank_a.curriculum.cells.items():
        if k != "algorithms:induction":
            cell.total_tasks = 5
    rep2 = asyncio.run(
        learner_a.run_timed_pass(
            rsl.TimedPassConfig(
                duration_seconds=20.0,
                rsl_cfg=rsl.RSLConfig(tasks_per_gen=1, k_rollouts=1, refine_depth=1),
                max_generations=1,
            )
        )
    )

    reloaded_a = rsl.load_workspace_bank(tmp_path, model_id=twil_path)
    st_a = reloaded_a.status_summary()
    assert st_a["pass_count"] == 2
    assert len(st_a["pass_history"]) == 2
    assert st_a["pass_history"][0]["end_generation"] == rep1.end_generation
    assert st_a["pass_history"][1]["end_generation"] == rep2.end_generation
    assert st_a["best_end_value"] == 100.0

    # Inkling bank remains completely isolated with 0 passes
    bank_b = rsl.load_workspace_bank(tmp_path, model_id=inkling_path)
    assert bank_b.status_summary()["pass_count"] == 0
    assert bank_b.status_summary()["pass_history"] == []

    # Legacy bank.json with last_pass but no pass_history migrates cleanly on load
    raw = json.loads(reloaded_a.bank_file.read_text(encoding="utf-8"))
    raw.pop("pass_history", None)
    reloaded_a.bank_file.write_text(json.dumps(raw), encoding="utf-8")
    migrated = rsl.load_workspace_bank(tmp_path, model_id=twil_path)
    assert migrated.status_summary()["pass_count"] == 1
    assert len(migrated.status_summary()["pass_history"]) == 1

    # list_model_banks exposes per-model pass_history
    listed = {m["model_key"]: m for m in rsl.list_model_banks(tmp_path)}
    assert "twil-8b-q4_k_m-balanced" in listed
    assert listed["twil-8b-q4_k_m-balanced"]["pass_count"] == 1


def test_proposer_repair_retry_aliases_and_difficulty_scaled_budgets(tmp_path):
    pol = rsl.PolicyParams()
    t_easy, m_easy = rsl.scaled_solve_budgets(pol, 2)
    t_hard, m_hard = rsl.scaled_solve_budgets(pol, 8)
    assert t_easy == 640 and m_easy == 1408
    assert t_hard == 2048 and m_hard == 2816

    class _RetryProposerLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, messages: list[dict[str, str]], **kwargs: Any):
            self.calls += 1
            assert kwargs.get("think_budget", 9999) <= 384
            if self.calls == 1:
                return rsl.LLMResponse(content='{"code": "def f(x): return 1/0", "input": "2"}', completion_tokens=40)
            # Second attempt fixes the runtime error and uses alias keys `code` and `input`
            assert "failed deterministic sandbox validation" in messages[-1]["content"]
            return rsl.LLMResponse(content='{"code": "def f(x): return x * 3 + 1", "input": "4"}', completion_tokens=45)

    bank = rsl.CognitiveBank(tmp_path / "rsl")
    llm = _RetryProposerLLM()
    learner = rsl.RecursiveSelfLearner(llm, bank)
    task, msg = asyncio.run(learner.propose_task(rsl.CellState(domain="math", task_type="deduction", difficulty=2)))
    assert task is not None and msg == "ok" and llm.calls == 2
    assert task.reference_code == "13"


def test_extract_json_recovers_multiline_python_and_zero_promo_reports_verified_baseline(tmp_path):
    raw_multiline = '{\n  "program_code": "def f(n):\n    return n * n",\n  "input_expr": "6"\n}'
    parsed = rsl.extract_json_object(raw_multiline)
    assert parsed is not None
    assert "return n * n" in parsed["program_code"]

    # Fast ZPD escalation from default difficulty 5
    cell = rsl.CellState(domain="math", task_type="deduction")
    assert cell.difficulty == 5
    cell.record(1.0)
    assert cell.difficulty == 7
    cell.record(0.0)
    assert cell.difficulty == 6

    # Even with 0 promotions (100% baseline pass), report records real verified tasks & 100% score
    class _AlwaysSolvesLLM:
        async def generate(self, messages: list[dict[str, str]], **kwargs: Any):
            if "Curriculum Proposer" in messages[0]["content"]:
                return rsl.LLMResponse(content=raw_multiline, completion_tokens=30)
            return rsl.LLMResponse(content='{"answer": 36}', completion_tokens=20)

    bank = rsl.load_workspace_bank(tmp_path, model_id="/models/TwIL-8B-Q4_K_M-balanced.gguf")
    for k, c in bank.curriculum.cells.items():
        if k != "math:deduction":
            c.total_tasks = 2
    learner = rsl.RecursiveSelfLearner(_AlwaysSolvesLLM(), bank)
    report = asyncio.run(
        learner.run_timed_pass(
            rsl.TimedPassConfig(
                duration_seconds=30.0,
                rsl_cfg=rsl.RSLConfig(tasks_per_gen=1, k_rollouts=1, refine_depth=0),
                max_generations=1,
            )
        )
    )
    assert report.generations_promoted == 0
    assert report.tasks_proposed == 1 and report.tasks_verified == 1 and report.tasks_rejected == 0
    assert report.eval_total == 1
    assert report.start_value == 100.0 and report.end_value == 100.0 and report.delta == 0.0


def test_openai_payload_sets_llama_cpp_reasoning_budget_and_proposer_disables_thinking(tmp_path):
    p_solve = rsl.OpenAICompatClient.build_payload(
        "local", [{"role": "user", "content": "hi"}], max_tokens=1408, think_budget=640, enable_thinking=True
    )
    assert p_solve["reasoning_budget"] == 640
    assert p_solve["reasoning_budget_tokens"] == 640
    assert p_solve["chat_template_kwargs"]["enable_thinking"] is True
    assert p_solve["chat_template_kwargs"]["reasoning_effort"] == "low"

    p_prop = rsl.OpenAICompatClient.build_payload(
        "local", [{"role": "user", "content": "hi"}], max_tokens=1024, think_budget=256, enable_thinking=False
    )
    assert p_prop["chat_template_kwargs"]["enable_thinking"] is False
    assert p_prop["reasoning_budget"] == 256
    assert p_prop["reasoning_budget_tokens"] == 256

    class _OverflowThinkLLM:
        async def generate(self, messages: list[dict[str, str]], **kwargs: Any):
            assert kwargs.get("enable_thinking") is False
            return rsl.LLMResponse(content="", reasoning="thinking forever without closing...", completion_tokens=1024)

    bank = rsl.CognitiveBank(tmp_path / "rsl")
    learner = rsl.RecursiveSelfLearner(_OverflowThinkLLM(), bank)
    task, msg = asyncio.run(learner.propose_task(rsl.CellState(domain="math", task_type="deduction", difficulty=5)))
    assert task is None
    assert "empty content" in msg and "reasoning chars" in msg


def test_sandbox_self_check_batched_induction_and_curriculum_rotation(monkeypatch):
    v = rsl.SandboxedVerifier(timeout_s=5.0)
    ok, ms, msg = v.self_check()
    assert ok is True and msg == "ok" and ms >= 0

    # Induction task must batch all 4 inputs into ONE single run_python invocation
    calls = 0
    orig_run = v.run_python

    def _counted_run(*a, **kw):
        nonlocal calls
        calls += 1
        return orig_run(*a, **kw)

    monkeypatch.setattr(v, "run_python", _counted_run)
    ind_task, ind_msg = v.build_induction_task(
        description="Double each integer.",
        spec_code="def solve(nums):\n    return [x * 2 for x in nums]",
        public_inputs=["[1, 2]", "[3]"],
        hidden_inputs=["[0, -1]", "[10, 20]"],
        domain="algorithms",
        difficulty=5,
        generation=1,
    )
    assert ind_task is not None and ind_msg == "ok"
    assert calls == 1

    # Legacy untouched difficulty=2 cell upgrades to difficulty=5 on load
    upgraded = rsl.CellState.from_dict({"domain": "math", "task_type": "deduction", "difficulty": 2, "total_tasks": 0})
    assert upgraded.difficulty == 5

    # Curriculum rotates away from cells whose proposals were rejected (proposal_attempts > 0)
    cur = rsl.CurriculumController()
    first_batch = [f"{c.domain}:{c.task_type}" for c in cur.select_slots(3)]
    for k in first_batch:
        cur.cells[k].proposal_attempts += 1
    second_batch = [f"{c.domain}:{c.task_type}" for c in cur.select_slots(3)]
    assert set(first_batch).isdisjoint(set(second_batch))


def test_expr_sanitization_abduction_decoy_gate_and_atomic_mutation_isolation(tmp_path):
    # 1. Sanitizer cleans inline comments & assignments, rejects f(...) and comparisons
    cleaned, err = rsl.sanitize_proposed_expr("x = [6, 10, 15]  # gcd=1, total=31")
    assert err is None and cleaned == "[6, 10, 15]"
    assert rsl.sanitize_proposed_expr("f(7)")[1] is not None
    assert rsl.sanitize_proposed_expr("f(30) == (10, 42)")[1] is not None

    # 2. Abduction rejects trivial targets satisfied by multiple standard decoys
    v = rsl.SandboxedVerifier(timeout_s=5.0)
    triv_abd, msg = v.build_abduction_task(
        program_code="def f(x):\n    if x <= 1:\n        return (0, 0)\n    return (x, x + 1)",
        witness_input_expr="0",
        domain="math",
        difficulty=5,
        generation=1,
    )
    assert triv_abd is None and "trivial abduction target" in msg

    # 3. Scaled budgets cap legacy think_budget=4096 at 2048 for diff 9
    legacy_pol = rsl.PolicyParams(think_budget=4096, max_tokens=8192)
    t9, m9 = rsl.scaled_solve_budgets(legacy_pol, 9)
    assert t9 == 2048 and m9 == 2816

    # 4. Atomic mutation fallback rescues a good mutation bundled with a noisy one
    t_anchor, _ = v.build_deduction_task(
        program_code="def f(x):\n    return x + 1", input_expr="9", domain="math", difficulty=5, generation=1
    )
    t_new, _ = v.build_deduction_task(
        program_code="def f(x):\n    return x * 2", input_expr="7", domain="math", difficulty=5, generation=1
    )
    assert t_anchor is not None and t_new is not None

    bank = rsl.CognitiveBank(tmp_path / "rsl_iso")
    t_anchor.status = "anchor"
    bank.add_validation_task(t_anchor)

    class _MixedBundleLLM:
        async def generate(self, messages: list[dict[str, str]], **kwargs: Any):
            sys_m = messages[0]["content"]
            usr_m = messages[-1]["content"]
            if "Curriculum Proposer" in sys_m:
                assert kwargs.get("enable_thinking") is True and kwargs.get("think_budget") == 384
                return rsl.LLMResponse(content='{"program_code": "def f(x): return x * 2", "input_expr": "7"}', completion_tokens=30)
            if "Contrastive Self-Distillation Engine" in sys_m:
                return rsl.LLMResponse(content=json.dumps({
                    "mutations": [
                        {"op": "add_principle", "domain": "math", "title": "Good double rule", "rule": "Multiply carefully by 2 on doubling tasks.", "tags": ["double"]},
                        {"op": "add_principle", "domain": "math", "title": "Bad noisy rule", "rule": "Always subtract one on addit tasks.", "tags": ["addit", "noisy"]},
                    ]
                }), completion_tokens=40)
            # Solver: anchor breaks if noisy rule is present; new task passes if good rule is present (or on repair)
            all_t = "\n".join(m["content"] for m in messages)
            if "return x + 1" in all_t:
                return rsl.LLMResponse(content='{"answer": 9}' if "Bad noisy rule" in sys_m else '{"answer": 10}', completion_tokens=20)
            if "return x * 2" in all_t:
                if "Good double rule" in sys_m or "Deterministic verification FAILED" in usr_m:
                    return rsl.LLMResponse(content='{"answer": 14}', completion_tokens=20)
                return rsl.LLMResponse(content='{"answer": 12}', completion_tokens=20)
            return rsl.LLMResponse(content='{"answer": 0}', completion_tokens=10)

    # Set math:deduction to difficulty 7 so proposer uses enable_thinking=True
    for k, c in bank.curriculum.cells.items():
        if k == "math:deduction":
            c.difficulty = 7
            c.total_tasks = 0
        else:
            c.total_tasks = 5

    learner = rsl.RecursiveSelfLearner(_MixedBundleLLM(), bank, v)
    rec = asyncio.run(learner.run_generation(rsl.RSLConfig(tasks_per_gen=1, k_rollouts=1, refine_depth=1)))
    assert rec.promoted is True
    assert "isolated" in rec.reason
    assert rec.after_pass_rate == 1.0 and rec.regressions == 0
    assert [p.title for p in bank.active_principles()] == ["Good double rule"]


def test_relevance_threshold_blocks_unrelated_rules_and_helpers(tmp_path):
    bank = rsl.CognitiveBank(tmp_path / "rsl_rel")
    bank._reranker = None  # deterministic lexical + structural test
    bank.apply_mutations([
        {
            "op": "add_principle",
            "domain": "general",
            "title": "Monotonic stack discipline",
            "rule": "Pop while current >= stack top to maintain strictly decreasing stack for next greater element.",
            "tags": ["algorithm", "stack"],
        },
        {
            "op": "add_principle",
            "domain": "math",
            "title": "Modular congruence stepping",
            "rule": "Step by the larger modulus when solving simultaneous modular congruences.",
            "tags": ["modular", "remainder", "crt"],
        },
        {
            "op": "add_primitive",
            "domain": "algorithms",
            "name": "next_warmer_days",
            "signature": "def next_warmer_days(temps) -> list[int]",
            "code": "def next_warmer_days(temps):\n    return [0] * len(temps)",
            "self_test": "assert next_warmer_days([1, 2]) == [0, 0]",
            "tags": ["stack", "temperatures"],
        },
    ], generation=1)

    # 1. Modular arithmetic prompt -> gets modular rule ONLY (blocks stack rule & helper)
    ps, fns = bank.retrieve("Find smallest positive integer x such that x % 5 == 3 and x % 7 == 4.", domain="math")
    assert [p.title for p in ps] == ["Modular congruence stepping"]
    assert fns == []

    # 2. Monotonic stack / temperatures prompt -> gets stack rule & next_warmer_days helper ONLY
    ps2, fns2 = bank.retrieve("Given daily temperatures, use a stack to find the next greater warmer day.", domain="algorithms")
    assert [p.title for p in ps2] == ["Monotonic stack discipline"]
    assert [fn.name for fn in fns2] == ["next_warmer_days"]

    # 3. Completely unrelated prompt -> injects ZERO rules or helpers (no prompt pollution)
    ps3, fns3 = bank.retrieve("Compute the determinant of a 3x3 orthogonal matrix.", domain="math")
    assert ps3 == [] and fns3 == []









