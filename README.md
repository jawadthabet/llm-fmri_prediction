# Context-Dependent LLM Alignment with Human Narrative Brain Activity

This repository investigates whether modern, frozen Large Language Models (LLMs), conditioned solely via in-context text prompts, capture context-dependent neural responses in human listeners during narrative comprehension.

Using functional fMRI data from 38 participants listening to an ambiguous story under two framing perspectives (*secret affair* vs. *paranoid delusion*), we evaluate whether prompt-conditioned LLM activations align with human brain activity in social cognition regions (Temporoparietal Junction / Default Mode Network).

## Pipeline Overview

1. **Feature Extraction (`src/extract_states.py`):** Extract Layer 18 hidden states from `Qwen/Qwen2.5-1.5B-Instruct` under both context priors (*affair* vs. *paranoia*).
2. **TR Alignment & HRF Lag (`src/align_trs.py`):** Aggregate word-level activations into 1.5-second fMRI TR scan windows (475 TRs) and apply a +4.5s (3-TR) hemodynamic delay shift.
3. **Linear Encoding Benchmark (`src/fit_encoding_model.py`):** Train $L_2$-regularized Ridge regression models comparing matched vs. swapped prompt priors ($\Delta r = r_{\text{matched}} - r_{\text{swapped}}$).

## Setup & Dependencies

```bash
pip install -r requirements.txt
```

## Dataset Reference

**Source Paper:** Chen et al. (2026), *Context modulates brain state dynamics and behavioral responses during narrative comprehension*, Imaging Neuroscience.
**fMRI Dataset:** Publicly available on OSF ([osf.io/7aqth](https://www.google.com/url?sa=E&amp;q=https%3A%2F%2Fosf.io%2F7aqth%2F)).
