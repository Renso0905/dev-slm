"""Opt in via PYTHONPATH during Phase 5I. Inherited by spawned Python workers."""

import sys

sys.modules["entailment_lab"] = None


def guard(event, args):
    if event in {"open", "os.listdir", "os.scandir"} and args:
        if "entailment-lab" in str(args[0]).lower().replace("_", "-"):
            raise PermissionError("External suite blocked")


sys.addaudithook(guard)
