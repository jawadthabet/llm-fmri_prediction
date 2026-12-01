## Project Description & Objectives

This project investigates whether a modern, frozen Large Language Model (LLM), conditioned solely via text prompts, can mirror how human perspective shifts modulate brain activity. Using a public fMRI dataset of 38 participants listening to an ambiguous story under two interpretive frames (secret affair vs. paranoid delusion), I evaluate whether prompt-conditioned LLM internal representations align with human brain activity in social cognition regions, specifically the Temporoparietal Junction (TPJ).
The primary objective is to test if an LLM with a matching prompt prior predicts held-out brain activity significantly better than a swapped counterfactual prior using a linear encoding model. Applied outcomes include benchmarking LLM alignment with human context-dependent comprehension without costly model fine-tuning.

## Technologies & Tools

The project utilizes an open-source Python scientific stack hosted inside a WSL2 (Ubuntu Linux) environment managed via Conda:
- Language & Environment: Python 3.10+, WSL2/Ubuntu Linux, Git, Conda
- Deep Learning & NLP: PyTorch and Hugging Face transformers to load and extract layer-wise internal activations from open modern LLMs (such as Qwen2.5-1.5B-Instruct)
- NumPy and Pandas for processing time-series data and stimulus alignment. Scikit-learn for running Ridge regression encoding models, standardization, and cross-validation. SciPy for statistical testing.


