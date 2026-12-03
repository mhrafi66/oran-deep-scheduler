# Phase IV reproducibility repair — 11 November 2026 UTC

## Executive diagnosis

On the frozen merged tree, source fingerprint `fdc18a76a04989e458b734d212a847988ca892d84b56e1c50af3d5084b9f55a3`, the two CHPC cohort-0 runs have equal source, runtime, configuration, seed (20490017), and offered bytes (8704). They differ in assignments before any optimizer update or checkpoint load. The handoff contains aggregate reports and no frozen CHPC checkpoint or per-TTI tensor dump. The table gives continuous / fresh split cohort 0.

| Architecture | Assignments | Timely bytes |
|---|---:|---:|
| R | 691 / 623 | 1,408 / 1,280 |
| T | 625 / 690 | 2,432 / 2,304 |
| W | 654 / 697 | 1,152 / 1,920 |
| X | 757 / 766 | 2,432 / 2,432 |

The archive hash, source fingerprint and cohort-0 tables were recorded before changing the source. An external observer subsequently ran the unmodified archived code in fresh interpreters. R, T, W and X all matched through initialization and their first public input, then diverged at temporal import and on cell 0’s first action. The archived R program reproduces the fault on CPU with PyTorch 2.13.0+cpu and Sionna 2.0.1. Two independent interpreters agreed on actor construction, initialized modules, optimizer state, replay generator and model-ready Torch RNG. The next observation, `temporal-import/torch_cpu`, differed. Topology and first public state matched, then the first native stochastic action differed in cell 0 at TTI 0. The aligned stage report distinguishes this from the extra or missing downstream CIR reads caused by different allocations. On S, two CPU processes reproduced `ValueError: Invalid device: cpu` in Sionna's object constructor, matching the type failure recorded on CUDA.

The numerical dependency explains the observed ordering. In the published 2.0.1 wheel, `sionna/phy/config.py:71` sets `self.seed = None` during singleton construction. The setter calls `_reset_rngs`, which entropy-seeds each explicit generator **and the default CPU/CUDA generators**. The archived trainer imports the temporal collector inside the first collection, after actor/critic initialization. The original temporal action call supplies no generator. Saving only Python/NumPy legacy and default Torch states around channel queries cannot undo the earlier import or track Sionna's explicit generators. This is a reproduced CPU failure mechanism and a version-specific explanation for the CHPC symptoms. The original GPU logs place the divergence inside cohort 0. Use the frozen-tree probe below for the first differing GPU observation.

## Execution map and corrections

| Execution point | Implementation | Invariant |
|---|---|---|
| Fresh training and matched evaluation | `scripts/run_phase4_integrated.py`, `evaluate_phase4_integrated.py`, `utils/physical_rng.py::bootstrap` | Materialize and seed Sionna before the final Python/NumPy/Torch seeds and model initialization. The replay minibatch generator remains independently checkpointed. P calibration and audit use the same initialization. |
| Device at the physical boundary | `rl/portfolio/temporal_collection.py::TemporalWorld`, `simulator/phase4_temporal_radio.py::TemporalRadio` | Convert the actor's Torch device to the explicit supported string before topology, channel, and link adaptation are constructed. Bare CUDA resolves to the active device. Unsupported devices fail. |
| Topology and per-receiver absolute-time channels | `simulator/topology.py`, `channel.py`, `phase4_temporal_radio.py::_cir`, `utils/physical_rng.py` | Reseed global and Sionna streams inside the physical scope. Keep existing Sionna generator objects alive. Snapshot/restore explicit Python, NumPy bit-generator and all visible Torch streams plus process globals, including on exceptions. Apply the native per-device offset to explicit generators. |
| Native temporal actions | `TemporalWorld.policy_step` → `world_policy.act_portfolio_world` | A Torch generator keyed by cohort/scenario seed, architecture, cell, and absolute physical TTI goes through the existing native sampling law. Other cells, channel queries and proposal order cannot advance this stream. The sequence of samples within one decision still follows the native conditionals. |
| Link abstraction and packet outcome | `simulator/phase4_joint_world.py::step`, `phase4_causal_phy.py::finalize_causal_whole_grant_links`, `phase4_packet_world.py` | Freeze all transmitters before actual H. Scope incidental link-abstraction draws per cohort/cell/TTI. Packet success still uses the stable per-event decode draw and the computed TBLER. Packet service is credited only through the original delayed-feedback ledger. |
| P public-history scenario | `rl/portfolio/p_scenario.py::rollout` | A separate continuation seed feeds per-cell decisions. Forced focal/root actions and common scenarios retain their native laws. Observers can hash private fields only after a decision. |
| Cohort boundary and restore | `rl/portfolio/checkpoint_v2.py`, `scripts/branch_phase4_checkpoint.py`, `check_phase4_exact_state.py` | V3 binds source, config, runtime, training device, learner, replay, optimizer, duals and complete RNG. Resume is supported after a closed cohort. Two fresh processes must continue byte-identical copies of the same cohort-1 file to cohort 2. The parent hash is checked again. A separately initialized uninterrupted run is still compared with a split run. |
| Fail-fast diagnostic | `scripts/probe_phase4_cold_start.py`, `utils/repro_trace.py` | Two actual OS processes, identical inputs, fixed process hash seed. Dtype/shape/raw bits, stable keys and ordered event names are hashed. Workers flush each stage. Worker failure, incomplete traces or any mismatch fail the gate. |

The original v2 comparison programs and archived checkpoint inputs remain available for historical replay. V3 uses the original recursive comparison plus an exact typed-byte comparison for otherwise equal trees. Older files do not contain the private RNG positions needed for an exact V3 restart. The raw serialized bytes of the *input parent* must be identical. The output comparison uses exact logical content, including optimizer and RNG bytes, because container serialization metadata is separate from numerical state.

The policy key changes the sampled trajectory for a given historical seed. It preserves the action distribution. Evaluate initial, trained, and reference policies together on the revised, identical scenario inputs. The old and new yields are unsuitable for an improvement claim.

## S replay exposed a second false-positive mechanism

After fixing the device and RNG paths, a real two-cell CPU minibatch selected replay entries 9 and 18 at cohort 2. Both active-cell shortlist dictionaries were present, but every shortlist in them was empty. Every categorical distribution had only STOP available, so its log probability and KL were exactly zero. The original native MPO update still called Adam twice and reported 65 actor tensors changed at both epochs. The warm-start optimizer state contained nonzero first moments. For a zero current gradient Adam still propagates its previous first moment; a changed parameter count alone can therefore misidentify momentum as new learning.

For a one-action categorical distribution, $p(\mathrm{STOP})=1$, $\log p=0$, and $\nabla_\theta\log p=0$. With a nonzero previous first moment, Adam still computes $m_t=\beta_1 m_{t-1}$ when the new gradient is zero and can change the actor. The regression compares the optimizer state as well as actor tensors.

The revised `rl/portfolio/s_training.py::SampledMPOTrainer.update` measures genuine choices on the sampled complete actions. An entirely deterministic batch still trains the twin Q functions, then returns before actor, temperature or KL-price optimization. An exactly zero policy gradient also prevents an actor optimizer step. Mixed minibatches retain their native objective. `acceptance_checks.validate_learning_evidence` requires positive policy gradient, nonzero weighted negative log likelihood, genuine support and a changed actor in addition to the existing twin-Q requirement. Training still samples the original replay indices; the acceptance test does not replace an uninformative minibatch.

The regression preloads real Adam moments and verifies byte-for-byte preservation of the actor and its optimizer on STOP-only replay. A second fixture has genuinely selectable actions and must pass the positive-gradient rule. The separate physical replay control uses the real sampled entries and the TTI-0 state as a prespecified positive control. This diagnostic does not add samples to the native training run.

## Install and validate on Notchpeak

Use the supplied ZIP in a new directory on the login node. The archive represents a source snapshot without a new Git branch. Leave any canonical worktree and historical checkpoint untouched.

```bash
set -euo pipefail
zipfile="$HOME/ORAN_PhaseIV_Repro_Repair_20261111.zip"
sha256sum "$zipfile"
dest="$HOME/oran-phase4-repro-20261111"
test ! -e "$dest"
mkdir "$dest"
unzip -q "$zipfile" -d "$dest"
cd "$dest/ORAN_PhaseIV_Repro_Repair_20261111/oran-phase4-integrated"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export ORAN_WORKTREE="$PWD"
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
python scripts/verify_engineering_tree.py \
  --baseline-zip ../evidence/inputs/integrated-v2.zip \
  --merged-zip ../evidence/inputs/merged-engineering.zip
python scripts/run_phase4_integrated.py --config configs/temporal/T.json --preflight
salloc --account=soc-gpu-np --partition=soc-gpu-np --nodes=1 --gres=gpu:1 --cpus-per-task=4 --mem=128G --time=04:00:00
```

Inside the new allocation, check the active environment and run the cheap GPU diagnostic by itself. Run numbers and timings in this package are local CPU results or historical CHPC evidence.

```bash
set -euo pipefail
cd "$HOME/oran-phase4-repro-20261111/ORAN_PhaseIV_Repro_Repair_20261111/oran-phase4-integrated"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate oran_scheduler
export ORAN_WORKTREE="$PWD"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/tests/portfolio:$PWD/tests/rl:$PWD/tests/simulator"
export ORAN_RUN_ROOT="$HOME/oran-phase4-evidence-$(date -u +%Y%m%dT%H%M%SZ)"
srun -n1 bash scripts/validate_phase4_temporal.sh "$ORAN_RUN_ROOT/cold-only" cold
```

A zero exit requires all six probe pairs to match. Inspect each `cold-*/comparison.json`, `a.binding.json`, `b.binding.json`, and the two JSONL traces. When a worker raises, read its log and its last flushed event. The probe defaults to three real TTIs, includes both first decisions and the first publication/feedback boundary, and performs S's actual demonstration warm start. A P cold pass exercises student collection, not posterior calibration.

For one ordered bounded acceptance run, the next command checks the cold gate itself before starting any learner, so it can also be used directly. It additionally checks the shared suite, the immutable-parent branches, three-cohort continuous versus split training, the existing native learning gates, and matched greedy and sampled evaluation. It stops on failure and preserves the run directory. CUDA runtime, package manifest and GPU information are recorded by the runner. Choose a sufficiently long allocation for P or use its independent template. Do not interpret an interrupted run as a passed gate.

```bash
srun -n1 bash scripts/validate_phase4_temporal.sh "$ORAN_RUN_ROOT/integrated" all
```

For independent bounded jobs, run the shared suite once from the active allocation, then submit the arm templates from the same checkout/environment. Every template requires its own arm cold gate. The six templates use separate outputs and do not require any benchmark win.

```bash
srun -n1 bash scripts/validate_phase4_temporal.sh "$ORAN_RUN_ROOT/shared-only" shared
export ORAN_RUN_ROOT="$ORAN_RUN_ROOT/independent"
for arm in R S W X P T; do sbatch --export=ALL "scripts/slurm/temporal/$arm.slurm"; done
```

To collect the missing historical GPU evidence without running any campaign, first extract the preserved merged bundle and target only its fingerprinted code. Expect exit 2 if the historical failure reproduces. The two fresh traces are kept even when the workers raise.

```bash
historical="$HOME/oran-phase4-untouched-20261110"
test ! -e "$historical"
mkdir "$historical"
unzip -q ../evidence/inputs/merged-engineering.zip -d "$historical"
oldtree="$historical/ORAN_PhaseIV_Engineering_20261110/oran-phase4-integrated"
srun -n1 python scripts/probe_phase4_cold_start.py --arch R --tree "$oldtree" \
  --out "$ORAN_RUN_ROOT/historical-R"
```

## Numerical and scientific limits

- The exact trace includes CPU/CUDA generators on every process-visible device, cached NumPy state, seed metadata and installed Sionna config source hash. Different devices, libraries or deterministic settings constitute different environments. Floating-point reduction order and CUDA kernels still require execution on the target hardware. A single changed bit fails the exact-state comparison.
- Conditional action likelihoods, legal empty actions, service thresholds, MCS 2 for missing reports, shorter final full-band RBG and strict TBLER validation retain their incoming behavior. Source-bound checks prohibit resuming a mismatched configuration. Compact local pilots shorten the world and optimizer budget only in separately saved diagnostic configs.
- The temporal radio evaluates all serving and interfering BS links for each requested receiver. It samples receivers in separate UMa realizations. Distinct receiver-keyed draws omit the joint cross-UE shadow-fading covariance of an all-UE drop. The reverse-order/cache-eviction test qualifies shard replay and distinct draws. It does not measure population covariance. This surrogate supports functional engineering tests; research use requiring spatially correlated shadowing needs a qualified joint or spatially consistent field.
- CIR caching is bounded at 12 receiver/time pairs. Full public trajectory retention, full-pool value frames, S replay and P particle/scenario replay still generate large memory and time costs. Neither a closed 4,624-TTI packet ledger nor a short 21-cell physical case establishes 21 × 40 × 273 × 4,624 full-physics capacity. Temporal memory, physical calibration and throughput remain qualification items.
- The original GPU campaigns did not reach a dual-update boundary. S full replay warm fill/cadence, W legal-empty service, historical X zero completion, P held-out forecast calibration/independent validation/student transfer, and deployment latency remain unresolved. The independent exact-source Astra audit is mandatory. Read the current tracker before considering any scientific or full-scale run.

## Isolate the resume check on CHPC

After the selected cold gate passes, these commands generate exactly one parent and branch from it. Use the source-bound P calibration generated by the integrated runner when testing P. The integrated command above additionally performs the independent continuous/split comparison and matched evaluation.

```bash
arm=R
branchroot="$ORAN_RUN_ROOT/branch-only-$arm"
mkdir "$branchroot"
srun -n1 python scripts/run_phase4_integrated.py --config "configs/temporal/$arm.json" \
  --cohorts 1 --run-dir "$branchroot/parent"
srun -n1 python scripts/branch_phase4_checkpoint.py --config "configs/temporal/$arm.json" \
  --parent "$branchroot/parent/checkpoint.pt" --out "$branchroot/branches"
cat "$branchroot/branches/branch.json" "$branchroot/branches/comparison.json"
```

The source files are named relative to `src/oran_scheduler` or `scripts` in the map. The installed Sionna wheel's SHA-256 is `87b1574de0163531509df636986d7b87c88e922b06232feb205661a354f94a0b`. Its `phy/config.py` bytes match the upstream v2.0.1 tag and the local runtime binding. See `../evidence/repair/local-regressions/dependency-provenance.json` for the tagged URL and exact line numbers. The complete raw local and historical records are under `../evidence/repair`.

When embedding the temporal collector in a separate Python process, call `bootstrap(seed, architecture)` before constructing a model or sampling from PyTorch. Directly importing Sionna 2.0.1 itself still has its upstream singleton initialization semantics. The corrected campaign, evaluator and P entry points impose the required order. Historical static simulators retain their documented process-global seed behavior.
