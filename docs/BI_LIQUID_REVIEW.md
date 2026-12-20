# Bi-Liquid BACA · Architecture review

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Measured results](../reports/bi_liquid_architecture.json) · [Regression tests](../tests/test_liquid_architecture.py)

**Recommendation** — Keep the default 1,992,584-weight model for the next engineering checks. The controls below isolate several hypotheses. No accuracy, retention or forgetting benefit has been established. Training and benchmark decisions remain separate.

## What changed in version 2

| Finding | Resolution and limit |
| --- | --- |
| Habituation could move the target toward zero | Keep the candidate and raw rate intact. Weight the write by the gains of contributing product channels, using absolute contributions through H. The write retains 50–100% of its original size. A familiar event can still update state. The spectral reconstruction now uses the actual ungained preactivation. |
| The first action on return used the previous context | At visible cue closure, perform a pure read. Only commit counts, traces and routing at observation closure. Cached chunks carry incomplete observations. In four synthetic returns the pre-action state agreed with the corresponding visible-cue lookup in 0/4 v1 and 4/4 v2 cases. This checks internal consistency. It does not measure correct actions. |
| The bank depended on structured fields | The training batch checks declared consequences against rendered token spans. Session.observe_text accepts delimited observations. The instrument grammar recognizes visible fields with binary or declared categorical readings. Missing or unrecognized outcomes supply no success or failure. Ordinary prose can contribute neural features. Arbitrary language extraction, source authentication and automatic event segmentation remain outside the model. |
| Mean pooling could dilute evidence and detached keys could receive no routing gradient | Pool completed observations with a recency bias and similarity to the isolated cue. The key uses the existing P and Prelude. On a decisive match with multiple prototypes, a differentiable mixture reads states within that bank. Hard decisions about writes and investigations remain explicit. No evaluator labels enter the read. |
| Loop exit gates could extrapolate | Clamp each effective channel to [0,1] in every Core pass, including reused slots at loops 9–12. Project the raw parameters back into range after a joint update. |
| Read steering changed query length | Restore each steered memory query to its incoming head norm, with a fallback on cancellation. Local rotary attention is unaffected by this steering. |
| Memory additions could spike | Bound the RMS of each gated Core attention head before the output projection, including local-only calls. The default cap is 1.0. This limits peaks without guaranteeing equal variances across retrieval conditions. |

The exponential recurrence bounds each state coordinate for finite inputs starting in range. It gives no general guarantee of gradient stability. Only O and G start at zero in the BACA cell. The rest of the branch has a nonzero initialization.

## Controls to compare independently

Use `scratch(design=Architecture(...))` or pass the same design to `runtime.initialize`. The manifest includes the full design. Older initial checkpoints retain their original computation. New optimizer snapshots include additional state and require a matching optimizer configuration.

| Control | Question |
| --- | --- |
| `split_carry=0.5` | Does carrying half of the confirmed parent state help after a verified split? The default is zero. The old slot survives unless evicted. Counts, traces, references and prototypes begin empty. The option cannot selectively identify unchanged facts. Never carry across scopes. |
| `condition_anchor=True` | Does adding the same residual to the Prelude contribution of later depth mixtures help? Raw Prelude, episode features, V0 and the event clock remain independent. At 12 loops a synthetic hidden-state difference grew from 0.0282 to 0.0687 with the option. The probe used a deliberately nonzero O and opposite artificial states. This measures sensitivity only. |
| `shared_depth=True` | Compare a single depth distribution across channels with four groups. The [Attention Residuals ablation](https://arxiv.org/pdf/2603.15031#page=12) used 16 heads on Block AttnRes. [Multi-Head Attention Residuals](https://arxiv.org/abs/2607.27230) reports different results for other sizes. Neither establishes the optimum for this 2M recurrent model. |
| `split_lora=True` | Give entry and recurrent adaptation disjoint rank-four factors within the rank-eight budget. Check the loss of rank against any reduction in interference. |
| `sensory_only=True` | Replace the Core's symbolic value head with a second sensory head. The Prelude and Coda already have two sensory heads each. The BACA total becomes 1,999,241. |
| `mix_features=True` | RMS-normalize and mix distant SwiGLU channels with fixed orthogonal transforms before the bounded pairwise products. The original branch multiplies pairs within groups of 2, 4 or 8. Actual saturation needs trained activation measurements. |
| `channel_gate=True` | Add a learned diagonal term to the four head logits for 256 additional weights. This is a constrained channel gate. A full dense 256-output gate would exceed the cap. The [G1 study](https://arxiv.org/abs/2505.06708) measured both granularities on larger models. |
| `soft_read=False` or `cue_pool=False` | Isolate discrete retrieval and ordinary mean pooling. |

The combined capacity controls use 1,999,497 inference parameters. Keep Canon-A/C after normalization. This agrees with the [original Canon specification](https://arxiv.org/html/2512.17351v1). Changing its placement would introduce a separate experiment.

## Continual optimizer

The [MESU implementation](../dev_slm_liquid/mesu.py) keeps FP32 rounding remainders for both means and standard deviations. It saves them with the sampler state and rejects incompatible resumes. A failed draw rolls back the whole sample sequence. The number of independent antithetic pairs is configurable. More pairs cost more forward and backward passes. The default is one pair.

The synthetic check starts each disposable successor from the same random model. With one pair, the norm of the change in means divided by the norm of the branch was about 3.24e-11. Changing to four pairs alone produced a similar magnitude. Raising the RMS floor from 0.01 to 0.05 produced 8.09e-10. Multiplying both likelihood gradients by 1,000 at that floor produced 8.09e-7. The last setting changes the learning rule and is a sensitivity probe only. It leaves the prior terms unchanged. Guarded amplified updates reject relative motion above 1%. Keep the default data weight at one until a matched acquisition and retention experiment justifies a change.

Freezing the backbone preserves its weights. It cannot guarantee preservation of behavior because the liquid residual can change the Core's inputs. Before expanding the protected partition, measure acquisition, ordinary language performance and retention with unambiguous cues and transient state cleared.

## Reproduce the diagnostic

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '3'
& $py -m dev_slm_liquid.diagnostics $tok --device cuda
& $py -m pytest -o addopts="" -q tests/test_liquid.py tests/test_liquid_architecture.py
```

The checks use synthetic examples and discard the successor copies. The historical pilot, fixed benchmarks and existing release gates remain unchanged.
