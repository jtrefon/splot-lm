# Benchmarks

[Measured reference experiments](../experiments/results/INDEX.md) include native FP8 GEMMs, synthetic training and precision/optimizer comparisons, contiguous contexts and recurrent weight reuse. These are feasibility measurements on a single RTX 4090, not production benchmarks.

T0018 exact D0/D1/D2 trace qualification completed; trained-checkpoint comparisons remain unexecuted. T0027/T0035 matched real-data descriptive pilots completed; no quality-cost frontier win. Next: trained-checkpoint inference and credible matched comparisons; profile recurrence/attention, cache and routing, then matched model/compute/data controls with repeated runs. No generalization, language, reasoning or production throughput claims yet. Register protocols and retain evidence before drawing conclusions.

[History: GDN and matched learning](../research/history/topics/gdn-learning.md) · [Inference/locality](../research/history/topics/inference.md).
