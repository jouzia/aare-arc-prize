# Synthetic Benchmark Harness

Run deterministic, explicitly supplied fixed-hypothesis examples through AARE's
sequence engine and aggregate exact-match and cell accuracy at case and overall
levels.

```python
from src.synthetic_benchmark import run_synthetic_benchmark
report = run_synthetic_benchmark(cases)
```

This benchmark validates measurement and reporting plumbing only. It does not
evaluate discovery, cover the ARC task distribution, or establish competitive
performance. Cases and hypotheses are provided externally.
