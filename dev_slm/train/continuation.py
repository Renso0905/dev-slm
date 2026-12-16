"""Matched self-supervised 10M continuation or 2M random initialization on the Stage 2 shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from dev_slm.architecture import build_reader
from dev_slm.config import READ_MODES, RECURSIVE_M3_TIERS, SCN_LAYOUTS, SCN_MODES, estimate_recursive_params, scn_layout
from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.data.sharding import MemmapShardDataset
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore, extract_index_terms, pack_chunk_episodes
from dev_slm.memory.association import AssociationGraph, evidence_groups
from dev_slm.model import RecursiveSLM
from dev_slm.model.context_field import ContextField
from dev_slm.model.cooperation import CooperativeBranch, branch_ramp, make_read_update
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.optim import HybridMuonAdamW, WSDSchedule

SOURCE = Path("runs/m3_10m_v8k_stage2_100m")
SHARDS = Path("shards/dev100m_v3_v8k_stage2")
STORE = Path("stores/dev100m_v3_v8k_stage2_store")
HISTORY, PREFIX, TARGET = 640, 64, 384
WINDOW = HISTORY + PREFIX + TARGET
BUDGET = 96


def supervised_window(windows, reg_ids):
    """Targets begin after the visible prefix. The final input never sees its own label."""
    return prefix_targets(windows[:, HISTORY:], reg_ids, PREFIX)


def prefix_targets(windows, reg_ids, prefix):
    visible, labels = windows[:, :prefix], windows[:, prefix:]
    registers = visible.new_tensor(reg_ids).expand(len(windows), -1)
    inputs = torch.cat([visible, registers, labels[:, :-1]], dim=1)
    allow = torch.from_numpy(build_prefix_lm_allow_mask(inputs.shape[1], prefix)).to(windows.device)
    return inputs, labels, allow


def filter_sources(store, ids, window):
    """Apply the same full self-window exclusion to initial and expanded evidence."""
    raw = np.asarray(window, dtype=np.uint32).tobytes()
    return [i for i in ids if not store._is_episode_contained_in_u32_bytes(i, raw)]


@torch.no_grad()
def verify_expansion(reader, query, ids, window, visible, stats):
    """Choose a read by its likelihood on eight *already observed* prefix tokens."""
    if not ids:
        return ids
    reader.trace = []
    expanded = reader._search(query, query, ids, set(extract_index_terms(query)), 1)
    stats["bridge_searches"] += len(reader.trace)
    expanded = filter_sources(reader.episodic_store, expanded, window)
    if not set(expanded).difference(ids):
        return ids
    stats["verified"] += 1

    def score(selected):
        memory = reader._encode_selected(visible[:-8].tolist(), query, selected)
        logits, _, _ = reader.model.forward_logits(visible[None, :-1], num_loops=reader.eval_loops, encoded_mem=memory)
        return F.cross_entropy(logits[0, -8:].float(), visible[-8:])

    if score(expanded) < score(ids):
        stats["accepted"] += 1
        return expanded
    return ids


@torch.no_grad()
def read_batch(reader, windows, tokens, stats, *, integrated, explore):
    """Query only the observed prefix, before accessing the next-token targets."""
    store = reader.episodic_store
    tok = reader.tokenizer
    visible = tokens[:, HISTORY : HISTORY + PREFIX]
    queries = [tok.decode(row[HISTORY + 8 : HISTORY + PREFIX - 8].tolist()) for row in windows]
    if integrated:
        dense = reader.model.encode_query_vector(visible[:, 8:-8]).float().cpu().numpy()
        hits = [reader._association.retrieve(q, v, budget=BUDGET) for q, v in zip(queries, dense, strict=True)]
    else:
        hits = store.retrieve_two_hop_batch(queries, hop1_k=4, hop2_k=4, max_query_terms=16)
    scratch = TokenIdEpisodicStore(max_episodes=8 * len(windows))
    rows = []
    for n, (query, ids) in enumerate(zip(queries, hits, strict=True)):
        ids = filter_sources(store, ids, windows[n])
        if integrated and explore and n == 0:
            ids = verify_expansion(reader, query, ids, windows[n], visible[n], stats)
        groups = evidence_groups(store, ids, query, budget=BUDGET) if integrated else [[e] for e in ids]
        packed = []
        for group in groups:
            seq = tuple(x for e in group for x in store.get(e).token_ids)
            packed.append(scratch.add_episode(" ".join(store.get(e).text for e in group), seq))
            stats["bound_groups"] += int(len(group) > 1)
        stats["nonempty_reads"] += int(bool(packed))
        rows.append([packed])
    return pack_chunk_episodes(
        scratch, rows, chunk_size=PREFIX + TARGET + len(tok.reg_ids), k_mem=BUDGET, pad_id=tok.pad_id
    )


@torch.no_grad()
def history_cache(model, history, loops, integrated):
    """Detached history never crosses a batch boundary. Both arms see 512 past KV positions."""
    if integrated:
        field = ContextField(model, loops)
        field.ingest_batch(history)
        if field.positions != 512 or field.compactions != 1:
            raise RuntimeError("Unexpected field size")
        return field.cache
    return model.forward_hidden(history[:, -512:], num_loops=loops, use_cache=True)[1]


def next_loss(model, inputs, labels, allow, loops, cache=None, memory=None):
    if cache is not None:
        allow = F.pad(allow, (cache.prelude_kv[0].shape[2], 0), value=True)
    q_len = inputs.shape[1] - labels.shape[1] + 1
    hidden, _, _ = model.forward_hidden(
        inputs,
        num_loops=loops,
        attention_allow_mask=allow,
        past_cache=cache,
        mem_batch=memory,
        checkpoint_loops=False,
        mem_query_len=q_len,
    )
    logits = model.embedder.project_logits(hidden[:, -labels.shape[1] :])
    return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten())


def next_loss_and_tok0(model, inputs, labels, allow, loops, memory, foils):
    """Exact same NTP cross-entropy loss plus detached Token-0 endpoint telemetry."""
    q_len = inputs.shape[1] - labels.shape[1] + 1
    hidden, _, _ = model.forward_hidden(
        inputs,
        num_loops=loops,
        attention_allow_mask=allow,
        mem_batch=memory,
        checkpoint_loops=False,
        mem_query_len=q_len,
    )
    logits = model.embedder.project_logits(hidden[:, -labels.shape[1] :]).float()
    loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    with torch.no_grad():
        per_pos = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
        tok0_nll = float(per_pos[:, 0].mean().item())
        prose_nll = float(per_pos[:, 1:].mean().item()) if labels.shape[1] > 1 else 0.0
        lp0 = F.log_softmax(logits[:, 0, :], dim=-1)
        idx = torch.arange(labels.shape[0], device=labels.device)
        margin = lp0[idx, labels[:, 0]] - lp0[idx, foils]
        tok0_acc = float((margin > 0.0).float().mean().item())
        tok0_margin = float(margin.mean().item())
    return loss, dict(tok0_nll=tok0_nll, prose_nll=prose_nll, tok0_acc=tok0_acc, tok0_margin=tok0_margin)


@torch.no_grad()
def validation(model, val, tok, device):
    """Fixed, memory-off validation windows shared across arms. No benchmark data."""
    model.eval()
    losses = []
    for start in range(0, 64, 8):
        batch = torch.tensor(np.stack([val[i] for i in range(start, start + 8)]), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            losses.append(next_loss(model, *supervised_window(batch, tok.reg_ids), loops=8).item())
    return sum(losses) / len(losses)


def scratch_base():
    """Hash the common random initialization before adding any experimental branch."""
    # The same dimensions as M3-2M-V8K. The M11 sweep records keep this tier name.
    cfg = replace(RECURSIVE_M3_TIERS["M3-2M-V8K"], tier="M11-2M-V8K")
    model = RecursiveSLM(cfg)
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    return model, digest.hexdigest()


def attach_scn(model, percent, mode="dynamic"):
    """Preserve all loaded weights. Only the new, zero-output branch needs initialization."""
    if model.core.scn is not None or not percent:
        raise ValueError("Expected an unmodified base checkpoint and positive SCN capacity")
    cfg = replace(model.cfg, scn_percent=percent, scn_mode=mode)
    expected = estimate_recursive_params(cfg)["inference_total"]
    if expected >= 10_000_000:
        raise ValueError("M11 exceeds the 10M budget")
    reference = model.core.w_down.weight
    branch = CooperativeBranch(cfg.d_model, percent, mode, d_ff=cfg.d_ff).to(reference)
    branch.train(model.training)
    model.core.scn = branch
    model.cfg = cfg
    if sum(p.numel() for p in model.inference_parameters()) != expected:
        raise RuntimeError("Unexpected M11 inference parameter count")


def attach_read_update(model, mode):
    """Initialize M12 on an existing memory checkpoint without changing its initial reads."""
    if model.core.read_update is not None or mode == "off":
        raise ValueError("Expected a fresh M12 branch")
    cfg = replace(model.cfg, read_mode=mode)
    expected = estimate_recursive_params(cfg)["inference_total"]
    if expected >= 10_000_000:
        raise ValueError("M12 exceeds the 10M budget")
    branch = make_read_update(cfg.d_model, mode).to(model.core.w_down.weight)
    branch.train(model.training)
    model.core.read_update = branch
    model.cfg = cfg
    if sum(p.numel() for p in model.inference_parameters()) != expected:
        raise RuntimeError("Unexpected M12 inference parameter count")


READ_FREEZE = ("none", "inputs", "all")


def configure_read_training(branch, *, freeze="none", out_std=0.0):
    """M13 options on a fresh branch: a random output start and frozen weights."""
    if freeze not in READ_FREEZE or not np.isfinite(out_std) or out_std < 0:
        raise ValueError("Unsupported M13 branch option")
    if (freeze != "none" or out_std) and not hasattr(branch, "out"):
        raise ValueError("Freezing and output initialization need a weighted branch")
    if freeze == "all" and not out_std:
        raise ValueError("A frozen branch with a zero output never changes the query")
    if out_std:
        torch.nn.init.normal_(branch.out.weight, std=out_std)
    frozen = branch.input_parameters() if freeze == "inputs" else list(branch.parameters()) if freeze == "all" else []
    for param in frozen:
        param.requires_grad_(False)


def train(
    output,
    *,
    steps=512,
    batch_size=8,
    lr=None,
    seed=1701,
    integrated=True,
    device="cuda",
    curriculum=None,
    wm_rounds=0,
    wm_exchange=True,
    scn_percent=0,
    scn_mode="dynamic",
    scn_lr_mult=None,
    scratch_2m=False,
    read_mode="off",
    read_lr_mult=10.0,
    read_freeze="none",
    read_out_std=0.0,
    read_ramp=False,
    source=None,
    store=None,
):
    """`source` is a run directory with checkpoint_final.pt and episodic_keys.npz (default SOURCE).
    A source that already carries the M11 branch keeps it; `scn_percent` may then be 0 or repeat it."""
    source_dir = Path(source) if source is not None else SOURCE
    store_dir = Path(store) if store is not None else STORE
    if scratch_2m and source is not None:
        raise ValueError("A scratch run has no source checkpoint")
    if read_mode != "off" and (
        read_mode not in READ_MODES
        or scratch_2m
        or scn_percent
        or wm_rounds
        or not integrated
        or not np.isfinite(read_lr_mult)
        or read_lr_mult <= 0
    ):
        raise ValueError("M12 needs integrated 10M memory, positive branch LR and no other experimental branches")
    if scratch_2m and (not integrated or wm_rounds or curriculum != "cue_diverse_bound"):
        raise ValueError("The 2M scratch comparison uses cue_diverse_bound with integrated memory and WM off")
    if lr is None:
        lr = 0.001 if scratch_2m else 0.00006
    if steps < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Invalid budget")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if scratch_2m:
        source = None
        model, source_sha = scratch_base()
        model.to(dev).eval()
        arch, tier = "m3", model.cfg.tier
    else:
        source = source_dir / "checkpoint_final.pt"
        model, ckpt = load_checkpoint_model(source, device=dev)
        arch, tier = ckpt["arch"], ckpt["tier"]
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    inherited = model.core.scn is not None
    if inherited:
        if scn_percent not in (0, model.cfg.scn_percent) or (scn_percent and scn_mode != model.cfg.scn_mode):
            raise ValueError("The source already has a different M11 branch")
        scn_percent, scn_mode = model.cfg.scn_percent, model.cfg.scn_mode
    if scn_lr_mult is None:
        # A new branch on a trained model learns faster. A branch trained from the start does not.
        scn_lr_mult = 1.0 if scratch_2m or inherited else 10.0
    scn_layout(scn_percent, scn_mode, model.cfg.d_ff)
    if scn_percent and (wm_rounds or not np.isfinite(scn_lr_mult) or scn_lr_mult <= 0):
        raise ValueError("M11 requires WM off and a positive finite branch LR multiplier")
    output.mkdir(parents=True)
    policy = "m4_m7" if integrated else "legacy"
    if wm_rounds > 0:
        new_cfg = replace(model.cfg, memory_policy=policy, wm_rounds=wm_rounds, wm_exchange=wm_exchange)
        new_cfg.validate()
        upgraded = RecursiveSLM(new_cfg).to(dev)
        res = upgraded.load_state_dict(model.state_dict(), strict=False)
        if res.unexpected_keys or any(not k.startswith("wm_refiner.") for k in res.missing_keys):
            raise RuntimeError(f"Unexpected state mismatch adding wm_refiner: {res}")
        model = upgraded
    else:
        model.cfg = replace(model.cfg, memory_policy=policy)
        model.cfg.validate()
    if scn_percent and not inherited:
        attach_scn(model, scn_percent, scn_mode)
    if read_mode != "off":
        attach_read_update(model, read_mode)
        configure_read_training(model.core.read_update, freeze=read_freeze, out_std=read_out_std)
    elif read_freeze != "none" or read_out_std or read_ramp:
        raise ValueError("M13 branch options need a read mode")
    if (scratch_2m or "2M" in model.cfg.tier) and estimate_recursive_params(model.cfg)["inference_total"] >= 2_000_000:
        raise ValueError("Scratch comparison exceeds the 2M parameter budget")
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    if model.cfg.vocab_size != tok.vocab_size:
        raise ValueError("Mismatched tokenizer")
    manifest = json.loads((SHARDS / "manifest.json").read_text())
    train_ds = MemmapShardDataset([SHARDS / f for f in manifest["train_shards"]], window_len=WINDOW)
    val_ds = MemmapShardDataset([SHARDS / f for f in manifest["val_shards"]], window_len=WINDOW)
    plan = rng.sample(range(len(train_ds)), steps * batch_size)
    depths = [rng.randint(4, 8) for _ in range(steps)]
    lessons = None
    binding = curriculum in ("bound", "roles")
    cue_contrast = curriculum in ("cue_bound", "cue_roles")
    cue_diverse = curriculum in ("cue_diverse_bound", "cue_diverse_roles")
    if binding:
        from dev_slm.data.binding import PREFIX as BINDING_PREFIX
        from dev_slm.data.binding import Binding

        if not integrated:
            raise ValueError("M9 requires integrated memory")
        lessons = Binding(depths, seed, curriculum, tok)
    elif cue_contrast:
        from dev_slm.data.cue_contrast import PREFIX as CUE_PREFIX
        from dev_slm.data.cue_contrast import CueContrast

        if not integrated:
            raise ValueError("M10 requires integrated memory")
        mode = "bound" if curriculum == "cue_bound" else "roles"
        lessons = CueContrast(depths, seed, mode, tok)
    elif cue_diverse:
        from dev_slm.data.cue_diverse import DiverseCueContrast

        if not integrated:
            raise ValueError("M10-1b requires integrated memory")
        mode = "bound" if curriculum == "cue_diverse_bound" else "roles"
        lessons = DiverseCueContrast(depths, seed, mode, tok)
    elif curriculum is not None:
        if not integrated:
            raise ValueError("M8 uses the same integrated architecture in both arms")
        from dev_slm.data.curriculum import Curriculum

        lessons = Curriculum(depths, seed, curriculum)
    cfg = dict(
        arch=arch,
        tier=tier,
        shards_dir=str(SHARDS),
        store_dir=str(store_dir),
        init_from_checkpoint=str(source) if source else None,
        batch_size=batch_size,
        total_steps=steps,
        lr=lr,
        seed=seed,
        memory_policy=policy,
        history=HISTORY,
        prefix=PREFIX,
        target=TARGET,
        wm_rounds=wm_rounds,
        wm_exchange=wm_exchange,
    )
    if scn_percent:
        cfg.update(scn_percent=scn_percent, scn_mode=scn_mode, scn_lr_mult=scn_lr_mult, scn_inherited=inherited)
    if read_mode != "off":
        cfg.update(read_mode=read_mode, read_lr_mult=read_lr_mult)
        if read_freeze != "none" or read_out_std or read_ramp:
            cfg.update(read_freeze=read_freeze, read_out_std=read_out_std, read_ramp=read_ramp)
    report = dict(
        config=cfg,
        device=str(dev),
        vocab_size=tok.vocab_size,
        inference_params=sum(p.numel() for p in model.inference_parameters()),
        source_sha256=source_sha,
        plan_sha256=hashlib.sha256(np.array(plan, dtype="<i8").tobytes()).hexdigest(),
        history=[],
    )
    print("Loading", policy, flush=True)
    if scratch_2m:
        store = TokenIdEpisodicStore.load(store_dir)
        model.refresh_store_dense_keys(store, device=dev, pad_id=tok.pad_id)
    else:
        store = TokenIdEpisodicStore.load(store_dir, keys_path=source_dir / "episodic_keys.npz")
    if store.num_dense_keys != len(store) or not len(store):
        raise ValueError("Missing dense keys")
    reader = build_reader(model, tok, device=dev, episodic_store=store, eval_loops=4, use_cuda_graph=False)
    # Live weights change after every update, including on the no-grad retrieval passes.
    model.core.unmerge_entry_lora()
    if integrated:
        reader._association = AssociationGraph(store)
    optim = HybridMuonAdamW(
        model,
        lr=lr,
        weight_decay=0.1,
        new_branch=model.core.read_update if read_mode != "off" else model.core.scn,
        branch_lr_mult=read_lr_mult if read_mode != "off" else scn_lr_mult,
    )
    schedule = WSDSchedule(steps, steps // 10, steps // 3)
    report["initial_val_loss"] = validation(model, val_ds, tok, dev)
    print("Starting", steps, "initial val", report["initial_val_loss"], flush=True)
    stats = Counter()
    tick = perf_counter()
    losses = []
    tok0_metrics: list[dict[str, float]] = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    for step in range(steps):
        loops = depths[step]
        optim.set_lr_multiplier(schedule.lr_multiplier(step))
        if read_ramp:
            model.core.read_update.scale = branch_ramp(step / steps)
        optim.zero_grad()
        windows = np.stack([train_ds[i] for i in plan[step * batch_size : (step + 1) * batch_size]])
        procedural = lessons is not None and step in lessons.plan
        if procedural and (cue_contrast or cue_diverse):
            micro_list = lessons.micro_batches(step, tok, batch_size * TARGET, BUDGET)
            model.train()
            step_loss_val = 0.0
            n_mb = len(micro_list)
            for mb_item in micro_list:
                if cue_diverse:
                    short_mb, mem_mb, foils_mb, mb_prefix = mb_item
                else:
                    short_mb, mem_mb, foils_mb = mb_item
                    mb_prefix = CUE_PREFIX
                inputs, labels, allow = prefix_targets(torch.tensor(short_mb, device=dev), tok.reg_ids, mb_prefix)
                foils_t = torch.tensor(foils_mb, device=dev)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    mb_loss, mb_tel = next_loss_and_tok0(model, inputs, labels, allow, loops, mem_mb.to(dev), foils_t)
                (mb_loss / n_mb).backward()
                step_loss_val += mb_loss.item() / n_mb
                tok0_metrics.append(mb_tel)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            model.clamp_null_mem_bias(min_val=-2.5, max_val=1.5)
            losses.append(step_loss_val)
        else:
            if procedural and binding:
                short, batch = lessons.batch(step, tok, batch_size * TARGET, BUDGET)
                inputs, labels, allow = prefix_targets(torch.tensor(short, device=dev), tok.reg_ids, BINDING_PREFIX)
            else:
                if procedural:
                    batch = lessons.batch(step, windows, tok, prefix=PREFIX, target=TARGET, budget=BUDGET)
                tokens = torch.tensor(windows, device=dev)
                inputs, labels, allow = supervised_window(tokens, tok.reg_ids)
            cache = memory = None
            model.eval()
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                if step % 4 == 0:
                    cache = history_cache(model, tokens[:, :HISTORY], loops, integrated)
                    stats["history_rows"] += batch_size
                if procedural:
                    if batch is not None:
                        memory = batch.to(dev)
                elif step % 4 != 3:
                    batch = read_batch(reader, windows, tokens, stats, integrated=integrated, explore=step % 4 == 1)
                    if batch is not None:
                        memory = batch.to(dev)
            model.train()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = next_loss(model, inputs, labels, allow, loops, cache, memory)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            model.clamp_null_mem_bias(min_val=-2.5, max_val=1.5)
            losses.append(loss.item())
        if step == 0 or (step + 1) % 32 == 0 or step + 1 == steps:
            elapsed = perf_counter() - tick
            count = (step + 1) * batch_size * TARGET
            row = dict(step=step + 1, loss=float(np.mean(losses)), tokens=count, elapsed_s=round(elapsed, 2))
            if model.core.scn is not None:
                row["scn_out_rms"] = model.core.scn.out.weight.detach().square().mean().sqrt().item()
            if getattr(model.core.read_update, "out", None) is not None:
                row["read_out_rms"] = model.core.read_update.out.weight.detach().square().mean().sqrt().item()
            if tok0_metrics:
                row["tok0_nll"] = round(float(np.mean([m["tok0_nll"] for m in tok0_metrics])), 4)
                row["prose_nll"] = round(float(np.mean([m["prose_nll"] for m in tok0_metrics])), 4)
                row["tok0_acc"] = round(float(np.mean([m["tok0_acc"] for m in tok0_metrics])), 4)
                row["tok0_margin"] = round(float(np.mean([m["tok0_margin"] for m in tok0_metrics])), 4)
                tok0_metrics.clear()
            losses.clear()
            report["history"].append(row)
            report.update(status="running", total_tokens_seen=count, stats=dict(stats))
            if lessons is not None:
                report["curriculum"] = lessons.audit()
            (output / "train_summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            print(policy, row, dict(stats), flush=True)
    report.update(
        status="completed",
        elapsed_seconds=perf_counter() - tick,
        final_train_loss=row["loss"],
        peak_vram_gb=torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else None,
        val_loss=validation(model, val_ds, tok, dev),
    )
    torch.save(
        dict(
            arch=arch,
            tier=tier,
            model_cfg=asdict(model.cfg),
            model_state_dict=model.state_dict(),
            summary=report,
        ),
        output / "checkpoint_final.pt",
    )
    model.refresh_store_dense_keys(store, device=dev, pad_id=tok.pad_id)
    ids = np.asarray(sorted(store._dense_keys), dtype=np.int64)
    np.savez(output / "episodic_keys.npz", ids=ids, keys=np.stack([store._dense_keys[i] for i in ids]))
    (output / "train_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Completed", policy, report["val_loss"], flush=True)


def main():
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--control", action="store_true")
    parser.add_argument(
        "--curriculum",
        choices=[
            "ordered",
            "shuffled",
            "bound",
            "roles",
            "cue_bound",
            "cue_roles",
            "cue_diverse_bound",
            "cue_diverse_roles",
        ],
    )
    parser.add_argument("--wm-rounds", type=int, default=0)
    parser.add_argument("--wm-no-exchange", action="store_true")
    parser.add_argument("--scn-percent", type=int, choices=SCN_LAYOUTS, default=0)
    parser.add_argument("--scn-mode", choices=SCN_MODES, default="dynamic")
    parser.add_argument("--read-mode", choices=READ_MODES, default="off")
    parser.add_argument("--read-lr-mult", type=float, default=10.0)
    parser.add_argument(
        "--read-freeze", choices=READ_FREEZE, default="none", help="M13: freeze branch inputs or all of it"
    )
    parser.add_argument("--read-out-std", type=float, default=0.0, help="M13: random normal output start")
    parser.add_argument("--read-ramp", action="store_true", help="M13: scale the change like additive M12 growth")
    parser.add_argument("--scn-lr-mult", type=float, help="Defaults to 10 for continuation or 1 from scratch")
    parser.add_argument("--scratch-2m", action="store_true", help="Start with random weights and a peak LR of 0.001")
    parser.add_argument("--source", type=Path, help=f"Run dir with checkpoint_final.pt and keys (default {SOURCE})")
    parser.add_argument("--store", type=Path, help=f"Episodic store dir (default {STORE})")
    parser.add_argument("--lr", type=float, help="Peak LR (default 6e-5, or 1e-3 from scratch)")
    args = parser.parse_args()
    train(
        args.output,
        steps=args.steps,
        seed=args.seed,
        integrated=not args.control,
        curriculum=args.curriculum,
        wm_rounds=args.wm_rounds,
        wm_exchange=not args.wm_no_exchange,
        scn_percent=args.scn_percent,
        scn_mode=args.scn_mode,
        scn_lr_mult=args.scn_lr_mult,
        scratch_2m=args.scratch_2m,
        read_mode=args.read_mode,
        read_lr_mult=args.read_lr_mult,
        read_freeze=args.read_freeze,
        read_out_std=args.read_out_std,
        read_ramp=args.read_ramp,
        source=args.source,
        store=args.store,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
