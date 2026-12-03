# Benchmarks

Latency measurements for the learned schedulers. The target is the per-slot scheduling deadline at 30 kHz SCS,
where one slot is 0.5 ms. We use a budget of 400 µs at the 99th percentile per cell per decision. That budget covers
the full decision path: feature construction, the neural actor and the validity checks.

## `inference/`: one-cell decision latency

Times a single cell's scheduling decision for each trained actor (R, T, W, X-A, X-C). Every optimization here must
leave the decision unchanged, and this is checked bit for bit.

* `pass1_timer.py` replays recorded cell states and times two quantities:
  * the pure actor (A);
  * the full one-cell scheduler (B), which is the actor plus the action bridge and its validity checks.
* `fast_bridge.py` produces the same validated decision as the reference action bridge. It reads the small device
  tensors needed by the validity checks in one batched transfer instead of element by element.
* `test_fast_bridge.py` checks that `fast_bridge` and the reference bridge produce the same result, both on recorded
  slots and on deliberately corrupted actions. "The same result" means the same decision, or the same exception and
  message.
* `parity.py` compares the timing runs slot by slot and writes the summary table.
* `b_attrib.py` breaks the B time down by stage.
* `RESULTS.md` holds the measured numbers.

## `site3/`: deployment-style benchmark

Earlier staged benchmark of a 3-cell site. It covers stage timing, telemetry-driven local training and the one-cell
(C1) report. Reports are in `site3/reports/`; run outputs and checkpoints are not committed.
