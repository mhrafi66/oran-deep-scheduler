# Phase VI Architecture R Slice 1 — CUDA integer reduction hotfix

The initial GPU job 16685997 failed in `_legal` with:
`NotImplementedError: "addmv_impl_cuda" not implemented for 'Long'`.

Two Long-valued matrix-vector multiplications appeared in the actor:
- `RDecoderD64.forward`: used stream count per RBG.
- `RRelationalActor._legal`: used stream count per RBG.

Both are replaced by integer elementwise multiplication plus an integer reduction:
`(used.to(obs.ranks.dtype) * obs.ranks.unsqueeze(0)).sum(dim=-1)`.
This preserves exact rank totals (0..16) without unsupported CUDA Long matvec kernels.

A new parameterized regression test runs on CPU and on CUDA when available. It exercises
both code paths, a complete sampled/greedy forward path, replay, and autograd.

No learned objective, action law, simulator code, or Slurm script is changed.
The original actor-only Slurm job can be resubmitted after this hotfix.

Locally verified with PyTorch 2.10.0+cpu: 26 actor tests passed, 1 CUDA skip;
selected actor and simulator regression tests: 93 passed, 2 GPU skips.
The GPU result remains to be validated on CHPC.
