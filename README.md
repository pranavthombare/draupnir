# Draupnir

A Python package to create synthetic datasets from existing datasets using LLMs.

## Setup

To install the package, run the following command:

```bash
pip install draupnir
```

OR

```bash
git clone https://github.com/pranavthombare/draupnir.git
cd draupnir
pip install -e .  # to install in editable format
```

## Usage

### Environment Variables

```bash
export OPENAI_API_KEY=<your_openai_api_key>
export HF_TOKEN=<your_huggingface_token>  # optional, for pushing to Hugging Face
```

### Unsupervised Mode (Generate prompts/questions)

```bash
draupnir --dataset <path_to_dataset> \
  --input_columns prompt \
  --sample_size 100 \
  --multiplier 2 \
  --model gpt-4o \
  --output synthetic_data.jsonl
```

### Supervised Mode (Generate question-answer pairs)

```bash
draupnir --dataset <path_to_dataset> \
  --supervised \
  --input_columns question \
  --output_columns answer \
  --sample_size 100 \
  --multiplier 2 \
  --model gpt-4o \
  --output synthetic_qa.jsonl
```

### Push to Hugging Face Hub

```bash
draupnir --dataset <path_to_dataset> \
  --input_columns prompt \
  --sample_size 50 \
  --output synthetic_data.jsonl \
  --push_to_hf \
  --hf_repo username/my-synthetic-dataset \
  --hf_private
```

## Options

| Option | Short | Description |
|--------|-------|-------------|
| `--dataset` | `-d` | Path to the dataset file (supports: jsonl, csv, parquet) |
| `--input_columns` | `-i` | Input column name in the dataset |
| `--output_columns` | `-c` | Output column name (required for supervised mode) |
| `--sample_size` | `-n` | Number of samples to process from the dataset |
| `--multiplier` | `-m` | Number of synthetic entries to generate per input (default: 2) |
| `--output` | `-o` | Output file name (default: synthetic_data.jsonl) |
| `--model` | | LLM model to use (default: gpt-4o) |
| `--base_url` | | Base URL for OpenAI-compatible API (e.g., local LLM server) |
| `--header_id` | | Custom header ID for API authentication |
| `--supervised` | `-s` | Enable supervised mode (question-answer pair generation) |
| `--validate` | | Validate generated responses before saving |
| `--push_to_hf` | `-p` | Push generated dataset to Hugging Face Hub |
| `--hf_repo` | | Hugging Face repository name (format: username/repo-name) |
| `--hf_private` | | Make the Hugging Face repository private |
| `--version` | `-v` | Print Draupnir version |

## Supported File Formats

- CSV (`.csv`)
- JSON Lines (`.json`, `.jsonl`)
- Parquet (`.parquet`, `.pq`)

## Features

- **Unsupervised Mode**: Generate similar prompts/questions based on existing ones
- **Supervised Mode**: Generate question-answer pairs from existing Q&A data
- **Custom LLM Support**: Use any OpenAI-compatible API via `--base_url`
- **Automatic Retry**: Built-in retry logic for API rate limits and transient failures
- **Validation**: Optional response validation to filter out low-quality generations
- **Hugging Face Integration**: Direct upload to Hugging Face Hub
- **Multiple Formats**: Support for CSV, JSONL, and Parquet datasets

## Running Tests

```bash
python -m pytest tests/
```

## ToDo

- [ ] Add support for batch processing large datasets
- [ ] Implement async API calls for better throughput
