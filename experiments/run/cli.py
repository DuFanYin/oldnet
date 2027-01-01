"""experiments.run's command line: main() makes a run, report_dir() writes the report of one again (--report)."""

import shutil
import sys
import time
from pathlib import Path

from common.budget import recovery_of, stage_bytes_of
from common.record import ExperimentRecord, give_back, new_run_dir
from common.signals import end_on
from experiments.run import MIB, PROG, RUNS, stage_of
from experiments.run.budget import RunBudget, check_budget, release_timeout_s, storage_each, stored_of
from experiments.run.host import NodeCpus, check_host, choose_cpus, pin_runner
from experiments.run.launchers import HostShare, launcher_of
from experiments.run.options import Options, options_of, parser, refusal
from experiments.run.plan_file import plan_lines, write_plan
from experiments.run.references import prompt_tokens, references
from experiments.run.report import report, write_counts
from experiments.run.run import Run, run
from experiments.run.seen import load, save


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    given = parser().parse_args(arguments)
    if given.report:
        return report_dir(given.report, given.report_to)
    o = options_of(given)
    check_host(o)
    cpus = choose_cpus(o.cpus) if o.emulate else None
    end_on(PROG)
    d = new_run_dir(RUNS, "%m%d-%H%M%S" + (f"-{o.name}".replace("%", "%%") if o.name else ""))
    budget = check_budget(o, d)
    prompts = [prompt_tokens(said, o.model) for said in o.prompts]
    for k, want in enumerate(references(o, prompts, budget.splits)):  # what the report checks the run against
        (d / f"reference{k}.txt").write_text(" ".join(map(str, want)) + "\n")
    rec = ExperimentRecord(d, "run.log")
    try:
        share = share_of(o, cpus, budget, sum(len(p) + o.n_gen for p in prompts)) if cpus else None
        if share:
            log_emulated(o, share, rec)
            rec.log(pin_runner(share.cpus.cpus()))
        lines = plan_lines(o, d, budget.memory, budget.says)
        with launcher_of(o, d, rec, lines, share) as launcher:
            log_t0 = time.monotonic_ns()  # CLOCK_MONOTONIC, as the processes' device_ns
            plan = write_plan(plan_lines(o, d, budget.memory, budget.says, launcher, log_t0), d / "plan.txt")
            r = Run(o, d, launcher, plan, log_t0, rec)
            save(
                run(
                    r,
                    prompts,
                    release_timeout_s(budget.text),
                    recovery_of(budget.text),
                    " ".join(arguments),
                    " ".join(sys.argv),
                ),
                d,
            )
            # the report, from the files and what the run saw, before the emulator goes down
            return write_summary(d, rec)
    finally:
        for i in range(o.N):  # the nodes' storage: the requests' logs can be large, however the run ended
            shutil.rmtree(d / f"n{i}" / "logs", ignore_errors=True)
        rec.close()
        give_back(d)


def share_of(o: Options, cpus: NodeCpus, budget: RunBudget, tokens: int) -> HostShare:
    """What an emulated run whose requests have so many tokens in all takes of the host. Held at the most: a node its
    stage's peak and what its storage comes to hold, which is memory too, or what the run was told a node holds; a
    requester and a probe end, of which each of the nodes' threads has one, no more than a node is let"""
    if budget.memory is None:
        raise RuntimeError(f"--emulate {o.emulate}: a device without a memory")
    storage = storage_each(tokens, budget.text) if o.node_storage is None else o.node_storage
    others = (len(o.prompts) + len(cpus.cpus())) * budget.memory * MIB
    if o.node_holds is None:
        stages = stage_bytes_of(budget.text)
        peaks = sum(stages[stage_of(i, o.stages, o.P)]["peak"] for i in range(o.N))
        nodes = peaks + o.N * stored_of(tokens, budget.text) * MIB
    else:
        nodes = o.N * o.node_holds * MIB
    holds = nodes + others
    return HostShare(cpus, budget.memory, storage, round(holds))


def log_emulated(o: Options, share: HostShare, rec: ExperimentRecord) -> None:
    rec.log(
        f"  the nodes' CPUs: {share.cpus.text} ({share.cpus.why}); storage "
        f"{o.storage_mbs:g} MB/s and {o.storage_ms:g} ms a read or write"
    )
    if o.dilation != 1:
        rec.log(
            f"  time dilated {o.dilation:g} times: every process keeps the device's clock, the links are "
            f"{o.dilation:g} times slower; every time below is the device's"
        )


def write_summary(d: Path, rec: ExperimentRecord) -> int:
    """the report of the run that just ended, to summary.txt, counts.tsv and its record; its exit status"""
    seen = load(d)
    if seen is None:
        raise RuntimeError(f"{d}: seen.json is not what was written")
    ok, lines, counts = report(seen, d)
    write_counts(d, counts)
    (d / "summary.txt").write_text("\n".join([seen.command, *seen.lines, *lines]) + "\n")
    for line in lines:
        rec.log(line)
    return 0 if ok else 1


def report_dir(d: Path, out: Path | None = None) -> int:
    """--report: the summary's report again from run directory d's files and seen.json, to out (default
    d/summary-report.txt) and printed; nothing run. A run recorded in another form is not read: the report it wrote
    then, its summary.txt, is its report."""
    d = d.resolve()
    seen = load(d)
    if seen is None:
        raise refusal(
            f"--report {d}: not a run recorded as they are now (experiments/run/seen.py, common/line.h), and "
            f"another is not read: its report is the summary.txt it wrote"
        )
    ok, lines, _ = report(seen, d)
    text = "\n".join([seen.command, *seen.lines, *lines]) + "\n"
    out = out or d / "summary-report.txt"
    out.write_text(text)
    give_back(out)
    print(text, end="", flush=True)
    return 0 if ok else 1
