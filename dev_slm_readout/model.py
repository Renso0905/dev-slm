"""Independent output projection over the same vocabulary, initialized entirely from seed 1701."""

from dataclasses import asdict, replace

import torch
from torch import nn

from dev_slm.config import RECURSIVE_M3_TIERS, estimate_recursive_params
from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.eval.generalization import _fingerprint
from dev_slm.model.initialize import TIER as BASE
from dev_slm.model.layers import TiedFactorizedEmbedding
from dev_slm.model.recursive import RecursiveSLM
from dev_slm.train.development import Pilot
from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW, WSDSchedule

TIER = BASE + "-READOUT"
CONFIG = replace(RECURSIVE_M3_TIERS[BASE], tier=TIER)


class ReadoutEmbedding(TiedFactorizedEmbedding):
    def __init__(self, base):
        # Retain exactly the random draws of the original backbone. No checkpoint import.
        nn.Module.__init__(self)
        self.vocab_size, self.d_model, self.d_emb = base.vocab_size, base.d_model, base.d_emb
        self.emb, self.p_in, self.emb_norm = base.emb, base.p_in, base.emb_norm
        self.logit_gain = base.logit_gain
        self.p_out = nn.Linear(self.d_model, self.d_emb, bias=False)

    def project_logits(self, hidden, proj_weight=None):
        # Explicit projections are the three independent training-only MTP heads.
        return super().project_logits(hidden, self.p_out.weight if proj_weight is None else proj_weight)


class UnifiedReadout(RecursiveSLM):
    def __init__(self):
        super().__init__(CONFIG)
        self.embedder = ReadoutEmbedding(self.embedder)

    def parameter_groups_for_optim(self):
        muon, decay, no_decay = super().parameter_groups_for_optim()
        return muon, [*decay, self.embedder.p_out.weight], no_decay


def counts():
    result = estimate_recursive_params(CONFIG)
    result["output_projection"] = CONFIG.d_model * CONFIG.d_emb
    for key in ("inference_total", "train_total"):
        result[key] += result["output_projection"]
    return result


def scratch():
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(Pilot().seed)
        model = UnifiedReadout()
    params = counts()
    if not (
        sum(p.numel() for p in model.inference_parameters()) == params["inference_total"] < 2_000_000
        and sum(p.numel() for p in model.parameters()) == params["train_total"]
    ):
        raise ValueError("Wrong readout budget")
    return model.eval()


def initialize(path, tokenizer):
    if sha(tokenizer) != TOKENIZER:
        raise ValueError("Unexpected tokenizer")
    model = scratch()
    summary = dict(
        initialization="random",
        seed=Pilot().seed,
        steps=0,
        total_tokens_seen=0,
        state_sha256=_fingerprint(model),
        tokenizer_sha256=TOKENIZER,
        parameters=counts(),
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as stream:
        torch.save(
            dict(arch="m3", tier=TIER, model_cfg=asdict(CONFIG), summary=summary, model_state_dict=model.state_dict()),
            stream,
        )
    return summary


def load(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    summary = payload["summary"]
    if (payload["arch"], payload["tier"], payload["model_cfg"]) != ("m3", TIER, asdict(CONFIG)):
        raise ValueError("Wrong model revision")
    model = scratch()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if summary["tokenizer_sha256"] != TOKENIZER or _fingerprint(model) != summary["state_sha256"]:
        raise ValueError("Readout checkpoint drift")
    return model.to(device), summary


def setup(path, device="cpu"):
    model, summary = load(path, device)
    plan = Pilot()
    if summary != dict(
        initialization="random",
        seed=plan.seed,
        steps=0,
        total_tokens_seen=0,
        state_sha256=_fingerprint(scratch()),
        tokenizer_sha256=TOKENIZER,
        parameters=counts(),
    ):
        raise ValueError("Expected exact scratch initialization")
    opt = HybridMuonAdamW(model, lr=plan.lr, weight_decay=plan.decay)
    schedule = WSDSchedule(plan.updates, plan.wsd[0], plan.wsd[2], plan.wsd[3])
    ema = CooldownEMA(model, start_step=schedule.decay_start_step, decay=plan.ema)
    return model, opt, ema, schedule
