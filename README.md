# Vision-Language Models (VLM) using QLoRA Fine-Tuning for Document-to-Markdown Generation

This project fine-tunes a vision-language model to convert document images into structured Markdown. The main workflow is implemented in [A5GenAI.ipynb](A5GenAI.ipynb).

## What it does

- Loads paired document images and `.mmd` ground-truth Markdown files.
- Filters corrupted images and builds a train/validation split.
- Uses Qwen2-VL in 4-bit mode with QLoRA adapters.
- Trains the model to preserve document structure such as headings, lists, tables, and equations.
- Evaluates outputs with ROUGE scores and saves visual comparisons.
- Exports fine-tuned weights and result JSON files.

## Notebook pipeline

1. Install dependencies and import libraries.
2. Explore and visualize the dataset.
3. Format samples in ChatML style.
4. Load Qwen2-VL with 4-bit quantization and apply LoRA.
5. Train with `Trainer` and a custom collate function.
6. Generate Markdown predictions and compute validation metrics.
7. Compare zero-shot and fine-tuned outputs.
8. Save model weights and evaluation artifacts.

## Requirements

The notebook is written for a GPU environment and expects access to:

- `transformers`
- `peft`
- `accelerate`
- `datasets`
- `trl`
- `qwen-vl-utils`
- `rouge-score`
- `bitsandbytes`

The current notebook uses Kaggle-style paths for both the dataset and the base model. If you run it locally, update the following variables to match your environment:

- `DATASET_BASE`
- `MODEL_ID`
- `OUTPUT_DIR`

## Expected inputs

The dataset should contain matching pairs of:

- document images, usually `.png`
- Markdown targets, usually `.mmd`

## Outputs

The notebook saves several artifacts during training and evaluation, including:

- `qwen2-vl-nougat-lora/`
- `loss_curves.png`
- `sample_pairs_visualization.png`
- `validation_results.json`
- `test_results.json`
- `qwen2_vl_qlora_finetuned.pth`

## Notes

- The notebook currently targets Kaggle paths such as `/kaggle/input/...` and `/kaggle/working/...`.
- Some cells assume the kernel is restarted after installing packages.
- The training setup uses QLoRA to keep memory usage manageable on limited GPU hardware.

## License

Add a license here if you plan to distribute the project publicly.