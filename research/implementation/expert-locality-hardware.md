# Saved-activation hardware recovery

2026-11-29 | T0047 / issue #157 | Hardware-only; no model forwards

`tools/expert_locality_hardware.py` is the T0047 hardware-only entrypoint. It
loads the exact T0043 `P-seed42` checkpoint, its derived T0045 packed artifact
and the saved T0045 activation sample. It never constructs or calls the model and
performs **zero** diagnostic forwards.

The fixed 12 canonical physical experts (`0/0`..`1/3`) each have at most 16
saved activation rows. For each expert the tool measures, for a warmup plus five
repetitions:

1. pageable host-to-device FP32 master weights + FP32 GEMM;
2. strict CPU-decoded packed weights -> pageable FP32 transfer + GEMM;
3. exact packed code/scale host-to-device -> independent tensor decode on CUDA
   + FP32 GEMM.

Device decode is checked against the strict CPU decoder at `<=1e-6` before any
measured repetition. Outputs are checked elementwise against their own reference
with `abs(error) <= 1e-5 + 1e-5*abs(reference)`. Master-vs-dequant weight and
output approximations are reported separately. CUDA events are synchronized
before `elapsed_time`; host preparation, CPU decode, transfer, GPU decode,
compute and total wall are reported separately. Extra GPU staging is capped at
2 GiB; source tensors are pageable and pinned transfer is explicitly not
measured. There is no native INT4, offload, SSD or throughput extrapolation.

The activation sample, checkpoint and packed artifact are private; only
aggregate measurements, hashes and byte counts are published.
