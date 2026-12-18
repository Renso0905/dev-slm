"""Run the public 5P technical review. All output goes into a new directory under runs."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from challenge5n.probes import require

from .evidence import CONFIG, ROOT, SUBMISSION, check_boundary, check_files, pinned, read


def pipeline(root, workspace):
    require(sys.modules.get("entailment_lab", True) is None, "Use the isolation guard")
    require(Path.cwd().resolve() == ROOT and root.resolve().is_relative_to((ROOT / "runs").resolve()), "Use local runs")
    spec = read(CONFIG)
    check_boundary(spec)
    check_files(ROOT, spec["pins"])
    src = workspace / "dev-slm-5o/runs/repair5o"
    j = workspace / "dev-slm-5j/runs/corpus_5j"
    proto = pinned(src / "results/audit.json", SUBMISSION)
    tok = workspace / "dev-slm/shards/dev500m_v3_v8k/tokenizer.json"
    root.mkdir(parents=True)
    dest = root / "replay"
    dest.mkdir()
    for name in ("reference", "initial", "full1", "full2", "factorial.json", "baseline.log", "results"):
        entry = src / name
        if entry.is_dir():
            shutil.copytree(entry, dest / name)
        else:
            shutil.copyfile(entry, dest / name)
    (root / "source").mkdir()
    shutil.copyfile(j.parent / "proof/accounting.json", root / "source/accounting.json")

    def command(name, *args):
        print(name, flush=True)
        with (root / (name + ".log")).open("xb") as log:
            subprocess.run([sys.executable, "-B", "-u", *args], check=True, stdout=log, stderr=subprocess.STDOUT)

    command(
        "replay",
        "-m",
        "benchmark5o.report",
        dest,
        tok,
        proto["reference"]["completion"]["log"],
        proto["initial"]["completion"]["log"],
        proto["supporting_sha256"]["factorial.json"],
    )
    command(
        "forward",
        "tests/audit5j.py",
        j,
        root / "source",
        workspace / "dev-slm-5i/runs/proof/unit_request.json",
        workspace / "dev-slm-source5i/runs/provenance",
    )
    command("capabilities", "-m", "tools.phase5k", "--proof", j.parent / "proof")
    command("workshop", "-m", "tools.experience5l.catalog", tok, workspace / "dev-slm-5l/runs/workshop_5l", "--verify")
    (root / "check").mkdir()
    for suffix, d in (("", root), ("-repeat", root / "check")):
        command("pressure" + suffix, "-m", "protocol5p.pressure", tok, d / "pressure.json")
        command("comparison" + suffix, "-m", "protocol5p.query", tok, d)
    command("summary", "-m", "protocol5p.report", root, workspace, "--write")
    command("verify", "-m", "protocol5p.report", root, workspace)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("workspace", type=Path)
    args = p.parse_args()
    pipeline(args.out, args.workspace.resolve())
