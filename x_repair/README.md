# Architecture X causal repair — auditor index

| File | Contents |
|---|---|
| `ROOT_CAUSE.md` | Causal verdict: what was measured, what it rules in and out, what remains open |
| `REPORT.md` | Performance and scientific acceptance report (CPU), per-seed tables, thresholds |
| `ACCEPTANCE_CPU.json` | Output of `scripts/scientific_phase4_x.py` on the CPU matched matrix |
| `EXPERIMENTS.json` | Every experiment: question, method, numbers, evidence files |
| `CHANGELOG.md` | Changes from the authoritative source 2a89… |
| `source.diff` | Complete source-relative diff (src, scripts, configs, tests, SOURCE_SHA256) |
| `TRACKER.md` | Chronological work log, including the time the confirmation seeds were declared |
| `CONTINUE_PROMPT.md` | Copy/paste prompt for another session or model |
| `evidence/` | Raw evidence: E0–E3 JSON, training results, evaluation units with grant traces, resume check |
| `../chpc_x/README_CHPC_X.md` | One-GPU CHPC preflight, smoke, factorial, resume, acceptance and collection commands |

Source identities:
- repaired `a5fb4e9c6df3ddcc78c17e6a53702912fd84fe651fdeea6cdea4fa9e8e0b1b86` (`SOURCE_SHA256`);
- authoritative original `2a89c67b7e2631660dbe74f144afe3ed3e7e91c3ddd0d5c285e6a45bee3b3cee` (`../reference/`);
- previous integrated `e4b8a8f5…71af` and original CHPC `38cb7702…31ce` (histories under `evidence/`, read from the
  recovered archive `ORAN_X_CUDA_Repair.zip`, SHA256 f61b29e5…c615b).

All results in this folder were produced on CPU. None is CUDA evidence.
