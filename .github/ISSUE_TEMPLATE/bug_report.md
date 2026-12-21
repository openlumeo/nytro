---
name: Bug Report
about: Report a verification soundness bug, compiler crash, or runtime issue
title: "[bug] "
labels: ["bug"]
---

### Environment (`pyrattle doctor --json`)
Paste the output of `pyrattle doctor --json` below:
```json

```

### Minimal Reproducer
```python
from pyrattle import verified, requires, Slice, f64

@verified
def repro(x: Slice[f64]) -> f64:
    requires(len(x) >= 1)
    return x[0]
```

### Expected Behavior
What should happen (verification pass/reject, runtime output, or performance)?

### Actual Behavior
Paste exact error message / traceback / `.pyrcert` output.
