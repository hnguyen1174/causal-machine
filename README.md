# causal-machine

A Python library for running causal inference methods.

## Overview

`causal-machine` provides clean, modular implementations of common causal inference techniques, making it easy to estimate causal effects from observational and experimental data.

## Methods

| Module | Method | Status |
|--------|--------|--------|
| `did` | Difference-in-Differences (DiD) | Available |

## Installation

```bash
pip install -e .
```

## Quick Start

```python
import pandas as pd
from causal_machine.did import DifferenceInDifferences

# Load your panel data
df = pd.read_csv("panel_data.csv")

# Fit a DiD model
model = DifferenceInDifferences(
    outcome="outcome",
    treatment="treated",
    time="post",
    unit="unit_id",
)
result = model.fit(df)
print(result.summary())
```

## Requirements

- Python >= 3.9
- pandas
- numpy
- statsmodels
