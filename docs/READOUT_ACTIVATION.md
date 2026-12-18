# Readout pilot deployment proposal

Issue 46. The proposed deployment binds the exact reviewed manifest and six-area review to the existing readout driver. The owner has accepted the schedule and requested updates 1 through 31 on the local RTX 3080. The driver still requires the exact files, a clean integrated revision, the fixed environment, and a separate local grant. Merging does not launch a job.

- The [reviewed model](UNIFIED_READOUT.md), controller, optimizer, evidence, release checks and launcher are unchanged from PR 53. Only the deployment configuration and its checksum change at runtime. The original nine-source and 5U models do not match this release.
- The first 31 updates cover 992 windows and 955,597 next-token targets. Run once, stop at 31, inspect ordinary validation, gradient clipping, router statistics and checkpoint recovery. No automatic retry, paid compute, external benchmark feedback, private evaluation or continuation is approved.
- The original [Phase 5U review](PHASE5U.md) remains a historical hold. To reproduce that report use its original checkout at `833a34b` or the parent 5U commit. The archived policy and activation file are byte-identical to those in PR 53. Hold tests explicitly request those inputs. Separate deployment tests check the current policy, code hashes, manifest, decision, grant rejection and 31-update boundary.
- The deployment test reconstructs the two canonical JSON records to check the committed hashes. The owner's actual records, execution grant, checkpoint and input data stay local. The grant must reference the precise merged revision. Review a new candidate before changing the model, input image or execution path.

No trained result is claimed by this deployment.
