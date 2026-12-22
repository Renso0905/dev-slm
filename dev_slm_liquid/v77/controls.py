"""Paired interventions. All arms start from the same export and visible windows."""

from dataclasses import replace

from .spec import Options

ARMS = {
    "full": {},
    "no_core": dict(recurrent=False),
    "no_executive": dict(neural_control=False),
    "no_liquid": dict(
        local=False,
        episodic=False,
        persistent=False,
        liquid_write=False,
        liquid_search=False,
        liquid_relation=False,
        habituation=False,
        desensitization=False,
        retention=False,
        prototypes=False,
        soft_context=False,
        surprise=False,
        discovery=False,
        speculation=False,
        restoration=False,
    ),
    "no_symbolic": dict(composition=False, traversal=False, path_copy=False, lexical=False),
    "assisted": dict(program_prior=1.0),
    "symbolic_only_policy": dict(neural_control=False, program_prior=1.0),
    "no_memory": dict(search=False, evidence=False, episodic=False, persistent=False),
    "fixed_query": dict(fixed_query=True),
    "old_loss": dict(premise_credit=False, proposal_credit=False),
    "no_premise_credit": dict(premise_credit=False),
    "no_proposal_credit": dict(proposal_credit=False),
    "no_challenge": dict(challenge=False),
    "no_expansion": dict(expanded_query=False),
    "fixed_plan": dict(neural_plans=False),
    "no_synthesis_attention": dict(generate_conclusions=False),
}


def policy(arm, options=Options()):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    return replace(options, **ARMS[arm])
