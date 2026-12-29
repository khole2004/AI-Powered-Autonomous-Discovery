# Module 5: Synthesis, Dashboard and Evaluation

## Overview

Module 5 integrates research synthesis, Module 3 execution results,
Module 4 statistical critic reports, and an interactive Streamlit dashboard.

## Main Components

### 1. Research Synthesis
File: `synthesis.py`

- Reads and validates the Module 5 v1 handoff.
- Preserves research content when available.
- Preserves Module 3 execution details and resource usage.
- Preserves experiment run records and metric summaries.
- Preserves the original Module 4 critic verdict.

Output: `synthesis_output.json`

### 2. Statistical Evaluation
File: `evaluation.py`

- Reads synthesis output.
- Preserves the original Module 4 verdict.
- Displays critic explanation, summary and entries.
- Identifies unavailable statistical fields without inventing values.

Output: `evaluation_output.json`

### 3. Streamlit Dashboard
File: `dashboard.py`

- Displays execution status and job information.
- Displays duration, attempts and resource usage.
- Presents experiment metrics and run records.
- Displays critic findings and evaluation verdict.
- Provides synthesis and evaluation report downloads.

## Installation

From the repository root:

```bash
python -m pip install -r "module 5/requirements.txt"
```

## Generate Reports

From the repository root:

```bash
python "module 5/synthesis.py"
python "module 5/evaluation.py"
```

## Run Dashboard

```bash
python -m streamlit run "module 5/dashboard.py"
```

## Integration Validation

The integration uses actual j-005 execution data.

The Module 4 verdict remains `inconclusive`.
Unavailable statistical values remain unavailable when the input does not support them.

Research content is marked unavailable when no PDF or extracted content is supplied.

Run integration tests:

```bash
python -m pytest "module 5/test_module5_integration.py" -v
```
