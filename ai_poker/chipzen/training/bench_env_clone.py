from __future__ import annotations

import argparse
import copy
import pickle
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE
for _p in (str(_HERE), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from ChipzenEnv import ChipzenPokerEnv, make_heads_up_holdem_env  # type: ignore
    HAS_REAL_ENV = True
except Exception:
    HAS_REAL_ENV = False
    ChipzenPokerEnv = Any  # type: ignore

    def make_heads_up_holdem_env(start_stack: int = 10000, small_blind: int = 50, big_blind: int = 100) -> Any:
        raise RuntimeError("Run inside your repo so ChipzenEnv is importable.")


# ---------------------------------------------------------------------------
# Objective Memory Measurement Helpers
# ---------------------------------------------------------------------------


def deep_graph_bytes(obj: Any, seen: Optional[Set[int]] = None) -> int:
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return 0
    seen.add(obj_id)

    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            size += deep_graph_bytes(k, seen) + deep_graph_bytes(v, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            size += deep_graph_bytes(item, seen)
    elif hasattr(obj, "__dict__"):
        size += deep_graph_bytes(vars(obj), seen)
    elif hasattr(obj, "__slots__"):
        for slot in obj.__slots__:
            if hasattr(obj, slot):
                size += deep_graph_bytes(getattr(obj, slot), seen)
    return size


def pickle_bytes(obj: Any) -> int:
    try:
        return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    except Exception:
        return -1


# ---------------------------------------------------------------------------
# Environment Inspection & Diagnostics
# ---------------------------------------------------------------------------

DEALER_ATTRS = (
    "deck",
    "cards",
    "board",
    "community_cards",
    "stacks",
    "button",
    "pot",
    "bets",
    "folded",
    "all_in",
    "street",
    "phase",
    "action_history",
)

SIG_FIELDS = (
    "deck_sig",
    "board_sig",
    "obs_board",
    "stacks_sig",
    "phase",
    "to_call",
    "actor",
    "done",
    "payouts",
    "steps_taken",
    "stop_reason",
)


def _preview(val: Any, max_len: int = 120) -> str:
    try:
        if isinstance(val, (list, tuple)):
            items = [str(x) for x in val[:8]]
            suffix = f" ... (len={len(val)})" if len(val) > 8 else ""
            s = f"{type(val).__name__}[{', '.join(items)}{suffix}]"
        else:
            s = repr(val)
    except Exception as exc:
        s = f"<repr error: {exc}>"
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def inspect_env_objects(cz_env: Any, obs: Dict[str, Any], state: Any, done: Sequence[bool], payouts: Sequence[float]) -> None:
    print("\n=== ENV DIAGNOSTICS ===")
    print(f"cz_env: type={type(cz_env).__name__} attrs={sorted(vars(cz_env).keys()) if hasattr(cz_env, '__dict__') else 'N/A'}")
    if hasattr(cz_env, "__dict__"):
        for k, v in vars(cz_env).items():
            if k != "dealer":
                print(f"  env.{k}: {type(v).__name__} = {_preview(v)}")

    dealer = getattr(cz_env, "dealer", None)
    print(f"dealer: type={type(dealer).__name__ if dealer is not None else None}")
    if dealer is not None and hasattr(dealer, "__dict__"):
        for k, v in sorted(vars(dealer).items()):
            print(f"  dealer.{k}: {type(v).__name__} = {_preview(v)}")

    print(f"obs: type={type(obs).__name__} keys={list(obs.keys()) if isinstance(obs, dict) else 'N/A'}")
    if isinstance(obs, dict):
        for k, v in obs.items():
            print(f"  obs[{k!r}]: {type(v).__name__} = {_preview(v)}")

    print(f"state: type={type(state).__name__ if state is not None else None}")
    if state is not None and hasattr(state, "__dict__"):
        for k, v in sorted(vars(state).items()):
            print(f"  state.{k}: {type(v).__name__} = {_preview(v)}")

    print(f"done={list(done)} payouts={list(payouts)}")
    print("=======================\n")


@dataclass
class DealerSnapshot:
    attrs: Dict[str, Any]


@dataclass
class DealerAndStateSnapshot:
    dealer_attrs: Dict[str, Any]
    obs: Dict[str, Any]
    state: Any
    done: List[bool]
    payouts: List[float]


@dataclass
class ReplayJournal:
    start_stack: int
    small_blind: int
    big_blind: int
    button: int
    actions: List[Any]


def capture_dealer_attrs(cz_env: Any) -> Dict[str, Any]:
    dealer = getattr(cz_env, "dealer", None)
    if dealer is None:
        return {}
    snap: Dict[str, Any] = {}
    for attr in DEALER_ATTRS:
        if hasattr(dealer, attr):
            val = getattr(dealer, attr)
            if not callable(val):
                snap[attr] = copy.deepcopy(val)
    return snap


def restore_dealer_attrs(cz_env: Any, attrs: Dict[str, Any]) -> None:
    dealer = getattr(cz_env, "dealer", None)
    if dealer is None:
        return
    for attr, val in attrs.items():
        if hasattr(dealer, attr):
            try:
                setattr(dealer, attr, copy.deepcopy(val))
            except Exception:
                pass


def extract_signature(
    cz_env: Any,
    obs: Dict[str, Any],
    state: Any,
    done: Sequence[bool],
    payouts: Sequence[float],
    steps_taken: int = 0,
    stop_reason: str = "",
) -> Tuple[Any, ...]:
    dealer = getattr(cz_env, "dealer", None)
    deck_sig = None
    board_sig = None
    stacks_sig = None
    if dealer is not None:
        for attr in ("deck", "cards"):
            if hasattr(dealer, attr):
                raw = getattr(dealer, attr)
                deck_sig = tuple(str(c) for c in raw) if isinstance(raw, (list, tuple)) else str(raw)
                break
        for attr in ("board", "community_cards"):
            if hasattr(dealer, attr):
                raw = getattr(dealer, attr)
                board_sig = tuple(str(c) for c in raw) if isinstance(raw, (list, tuple)) else str(raw)
                break
        if hasattr(dealer, "stacks"):
            stacks_sig = tuple(getattr(dealer, "stacks"))

    phase = getattr(state, "phase", None) if state is not None else None
    to_call = getattr(state, "to_call", None) if state is not None else None
    actor = obs.get("action", None) if isinstance(obs, dict) else None
    obs_board = tuple(str(c) for c in (obs.get("community_cards") or [])) if isinstance(obs, dict) else ()
    return (
        deck_sig,
        board_sig,
        obs_board,
        stacks_sig,
        str(phase),
        to_call,
        actor,
        tuple(bool(x) for x in done),
        tuple(round(float(x), 6) for x in payouts),
        steps_taken,
        stop_reason,
    )


def diff_signatures(ref_sig: Tuple[Any, ...], got_sig: Tuple[Any, ...]) -> List[str]:
    diffs: List[str] = []
    for name, a, b in zip(SIG_FIELDS, ref_sig, got_sig):
        if a != b:
            diffs.append(f"{name}: ref={_preview(a, 80)} != got={_preview(b, 80)}")
    return diffs


def step_to_runout(
    cz_env: Any,
    obs: Dict[str, Any],
    state: Any,
    done: List[bool],
    payouts: List[float],
    max_steps: int = 32,
) -> Tuple[Any, Dict[str, Any], Any, List[bool], List[float], int, str]:
    steps = 0
    cur_obs = obs
    cur_state = state
    cur_done = list(done)
    cur_payouts = list(payouts)
    stop_reason = "done" if all(cur_done) else "max_steps"

    while not all(cur_done) and steps < max_steps:
        legal = cur_obs.get("legal_actions") if isinstance(cur_obs, dict) else None
        if isinstance(legal, (list, tuple)) and legal:
            act = legal[0]
        else:
            stop_reason = f"no_legal_actions(obs_keys={list(cur_obs.keys()) if isinstance(cur_obs, dict) else type(cur_obs).__name__})"
            break
        cur_obs, cur_state, cur_payouts, cur_done = cz_env.step_action(act)
        cur_done = list(cur_done) if isinstance(cur_done, (list, tuple)) else [bool(cur_done)]
        cur_payouts = list(cur_payouts) if isinstance(cur_payouts, (list, tuple)) else [float(cur_payouts)]
        steps += 1
        if all(cur_done):
            stop_reason = "done"

    return cz_env, cur_obs, cur_state, cur_done, cur_payouts, steps, stop_reason


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------


@dataclass
class BenchResult:
    name: str
    num_nodes: int
    equiv_ok: bool
    mismatches: int
    graph_bytes_total: int
    graph_bytes_per_node: float
    pickle_bytes_total: int
    pickle_bytes_per_node: float
    tracemalloc_current_kb: float
    tracemalloc_peak_kb: float
    capture_ms: float
    restore_ms: float
    first_diff: str


def run_benchmark(
    num_nodes: int = 256,
    start_stack: int = 10000,
    sb: int = 50,
    bb: int = 100,
    seed: int = 42,
    inspect_first: bool = True,
) -> List[BenchResult]:
    base_env = make_heads_up_holdem_env(start_stack=start_stack, small_blind=sb, big_blind=bb)
    base_obs, base_state = base_env.reset()
    base_done = [False] * len(base_obs.get("stacks", [True, True]))
    base_payouts = [0.0] * len(base_done)

    if inspect_first:
        inspect_env_objects(base_env, base_obs, base_state, base_done, base_payouts)

    ref_env = copy.deepcopy(base_env)
    ref_env, ref_obs, ref_state, ref_done, ref_payouts, ref_steps, ref_reason = step_to_runout(
        ref_env, dict(base_obs), copy.deepcopy(base_state), list(base_done), list(base_payouts)
    )
    ref_sig = extract_signature(ref_env, ref_obs, ref_state, ref_done, ref_payouts, ref_steps, ref_reason)
    print(f"Reference runout: steps={ref_steps} reason={ref_reason} sig={_preview(ref_sig, 200)}")

    results: List[BenchResult] = []

    def _measure(
        name: str,
        capture_fn: Callable[[int], Any],
        restore_and_run_fn: Callable[[Any], Tuple[Any, Dict[str, Any], Any, List[bool], List[float]]],
    ) -> None:
        tracemalloc.start()
        t0 = time.perf_counter()
        snapshots = [capture_fn(i) for i in range(num_nodes)]
        capture_ms = (time.perf_counter() - t0) * 1000.0

        current_b, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        seen_ids: Set[int] = set()
        g_bytes = sum(deep_graph_bytes(s, seen_ids) for s in snapshots)
        p_bytes = sum(max(0, pickle_bytes(s)) for s in snapshots)

        mismatches = 0
        first_diff = ""
        t1 = time.perf_counter()
        for idx, snap in enumerate(snapshots):
            env_i, obs_i, state_i, done_i, pay_i = restore_and_run_fn(snap)
            env_i, obs_i, state_i, done_i, pay_i, steps_i, reason_i = step_to_runout(
                env_i, obs_i, state_i, done_i, pay_i
            )
            sig_i = extract_signature(env_i, obs_i, state_i, done_i, pay_i, steps_i, reason_i)
            if sig_i != ref_sig:
                mismatches += 1
                if not first_diff:
                    diffs = diff_signatures(ref_sig, sig_i)
                    first_diff = f"node={idx}: " + (" | ".join(diffs) if diffs else "unknown_diff")
        restore_ms = (time.perf_counter() - t1) * 1000.0

        results.append(
            BenchResult(
                name=name,
                num_nodes=num_nodes,
                equiv_ok=(mismatches == 0),
                mismatches=mismatches,
                graph_bytes_total=g_bytes,
                graph_bytes_per_node=g_bytes / max(num_nodes, 1),
                pickle_bytes_total=p_bytes,
                pickle_bytes_per_node=p_bytes / max(num_nodes, 1),
                tracemalloc_current_kb=current_b / 1024.0,
                tracemalloc_peak_kb=peak_b / 1024.0,
                capture_ms=capture_ms,
                restore_ms=restore_ms,
                first_diff=first_diff,
            )
        )

    # 1. Baseline: full deepcopy(cz_env) per node
    _measure(
        "A_full_deepcopy_env",
        capture_fn=lambda _i: copy.deepcopy(base_env),
        restore_and_run_fn=lambda env_copy: (
            env_copy,
            dict(base_obs),
            copy.deepcopy(base_state),
            list(base_done),
            list(base_payouts),
        ),
    )

    # 2. Dealer-only snapshot + reusable scratch env
    scratch_env_b = copy.deepcopy(base_env)
    _measure(
        "B_dealer_snap_pooled_env",
        capture_fn=lambda _i: DealerSnapshot(attrs=capture_dealer_attrs(base_env)),
        restore_and_run_fn=lambda snap: (
            (restore_dealer_attrs(scratch_env_b, snap.attrs), scratch_env_b)[1],
            dict(base_obs),
            copy.deepcopy(base_state),
            list(base_done),
            list(base_payouts),
        ),
    )

    # 3. Dealer + obs/state/done/payouts snapshot + reusable scratch env
    scratch_env_c = copy.deepcopy(base_env)
    _measure(
        "C_dealer_and_state_snap",
        capture_fn=lambda _i: DealerAndStateSnapshot(
            dealer_attrs=capture_dealer_attrs(base_env),
            obs=copy.deepcopy(base_obs),
            state=copy.deepcopy(base_state),
            done=list(base_done),
            payouts=list(base_payouts),
        ),
        restore_and_run_fn=lambda snap: (
            (restore_dealer_attrs(scratch_env_c, snap.dealer_attrs), scratch_env_c)[1],
            dict(snap.obs),
            snap.state,
            list(snap.done),
            list(snap.payouts),
        ),
    )

    # 4. Action journal (minimal replay from reset)
    button = int(getattr(getattr(base_env, "dealer", None), "button", 0) or 0)
    _measure(
        "D_action_journal_replay",
        capture_fn=lambda _i: ReplayJournal(
            start_stack=start_stack,
            small_blind=sb,
            big_blind=bb,
            button=button,
            actions=[],
        ),
        restore_and_run_fn=lambda journal: (
            make_heads_up_holdem_env(
                start_stack=journal.start_stack,
                small_blind=journal.small_blind,
                big_blind=journal.big_blind,
            ),
            dict(base_obs),
            copy.deepcopy(base_state),
            list(base_done),
            list(base_payouts),
        ),
    )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark cz_env clone/restore memory footprints.")
    parser.add_argument("--nodes", type=int, default=256)
    parser.add_argument("--stack", type=int, default=10000)
    parser.add_argument("--sb", type=int, default=50)
    parser.add_argument("--bb", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-inspect", action="store_true")
    args = parser.parse_args()

    if not HAS_REAL_ENV:
        print("WARNING: ChipzenEnv not found in sys.path; cannot execute live benchmark.")
        return

    rows = run_benchmark(
        num_nodes=args.nodes,
        start_stack=args.stack,
        sb=args.sb,
        bb=args.bb,
        seed=args.seed,
        inspect_first=not args.no_inspect,
    )
    print(
        f"\n{'Approach':<26} {'Eq':<10} {'Graph/Node(B)':<14} {'Pkl/Node(B)':<13} "
        f"{'Peak(KB)':<11} {'Cap(ms)':<9} {'Rest(ms)':<9}"
    )
    print("-" * 102)
    for r in rows:
        eq = "OK" if r.equiv_ok else f"ERR({r.mismatches})"
        print(
            f"{r.name:<26} {eq:<10} {r.graph_bytes_per_node:<14.1f} {r.pickle_bytes_per_node:<13.1f} "
            f"{r.tracemalloc_peak_kb:<11.1f} {r.capture_ms:<9.1f} {r.restore_ms:<9.1f}"
        )
        if r.first_diff:
            print(f"  -> {r.first_diff}")


if __name__ == "__main__":
    main()