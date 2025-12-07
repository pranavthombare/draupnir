import argparse
import logging
import os

from huggingface_hub import HfApi
import numpy as np
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from tqdm import tqdm

from openai import APIError, RateLimitError, APIConnectionError

logger = logging.getLogger(__name__)

MAX_RETRIES = 5
MIN_WAIT_SECONDS = 2
MAX_WAIT_SECONDS = 60


def load_dataset(file_path):
    if file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    elif file_path.endswith(".json") or file_path.endswith(".jsonl"):
        df = pd.read_json(file_path, lines=True)
    elif file_path.endswith(".parquet") or file_path.endswith(".pq"):
        df = pd.read_parquet(file_path)
    else:
        raise AssertionError(
            "Unsupported file format. Supported formats are: json, jsonl, csv, parquet, pq"
        )
    return df


def save_dataset(dataset, output_file):
    if not os.path.exists("output"):
        os.makedirs("output")

    output_file = "output/" + output_file
    if output_file.endswith(".csv"):
        dataset.to_csv(output_file, index=False)
    elif output_file.endswith(".json") or output_file.endswith(".jsonl"):
        dataset.to_json(output_file, orient="records", lines=True)
    elif output_file.endswith(".parquet") or output_file.endswith(".pq"):
        dataset.to_parquet(output_file, index=False)
    else:
        raise AssertionError(
            "Unsupported file format. Supported formats are: json, jsonl, csv, parquet, pq"
        )


def prepare_dataset_unsupervised(dataset, input_column):
    training_data = []
    prompt_template = """generate 1 example question that is follows the format to the prompt below. Do not answer the question.

{instruction}

{prompt}

The response must follow this format:

question: {instruction} <generated question>
"""
    for _, row in dataset.iterrows():
        patterns = [
            "form Answer: $ANSWER (without quotes)\n",
            "Think step by step before answering.\n",
            "where $ANSWER is the answer to the problem.\n",
        ]

        text = row[input_column]
        instruction = ""
        prompt = text

        for pattern in patterns:
            if pattern in text:
                parts = text.split(pattern)
                instruction = parts[0]
                prompt = parts[1] if len(parts) > 1 else ""
                break

        instruction = instruction.strip()
        prompt = prompt.strip()
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant.",
            },
            {
                "role": "user",
                "content": prompt_template.format(
                    prompt=prompt, instruction=instruction
                ),
            },
        ]
        training_data.append({"prompt": messages})
    training_df = pd.DataFrame(training_data)
    training_df["synthetic"] = False
    training_df.to_json("output/training_data.json", orient="records", lines=True)
    return training_df


def prepare_dataset_supervised(dataset, input_column, output_column):
    """Prepare dataset for supervised synthetic data generation.
    
    Creates prompt-response pairs from the input and output columns.
    """
    training_data = []
    prompt_template = """Generate a similar question-answer pair based on the example below.

Example Question:
{question}

Example Answer:
{answer}

Generate a new question that tests similar concepts and provide its answer.
The response must follow this format:

Question: <generated question>
Answer: <generated answer>
"""
    for _, row in dataset.iterrows():
        question = row[input_column]
        answer = row[output_column]
        
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that generates educational question-answer pairs.",
            },
            {
                "role": "user",
                "content": prompt_template.format(question=question, answer=answer),
            },
        ]
        training_data.append({"prompt": messages, "original_question": question, "original_answer": answer})
    
    training_df = pd.DataFrame(training_data)
    training_df["synthetic"] = False
    return training_df


@retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=MIN_WAIT_SECONDS, max=MAX_WAIT_SECONDS),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APIError)),
    before_sleep=lambda retry_state: logger.warning(
        f"API call failed, retrying in {retry_state.next_action.sleep} seconds... "
        f"(attempt {retry_state.attempt_number}/{MAX_RETRIES})"
    ),
)
def call_llm_with_retry(client, model, messages, temperature=1.35, max_tokens=1024, top_p=0.7):
    """Make an LLM API call with automatic retry on transient failures."""
    return client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        n=1,
        stream=False,
        top_p=top_p,
        seed=np.random.randint(0, 2**32 - 1),
    )


def generate_synthetic_dataset(
    original_dataset, dataset, client, multiplier, model, sample_size
):
    assert sample_size <= len(
        dataset
    ), f"Sample size {sample_size} cannot be greater than dataset size {len(dataset)}"

    np.random.seed(None)
    sampled_dataset = dataset.sample(n=sample_size, random_state=np.random.randint(0, 2**32 - 1)).copy()

    responses = []
    total_iterations = sample_size * multiplier
    failed_count = 0
    
    with tqdm(total=total_iterations, desc="Generating synthetic data") as pbar:
        for idx, row in sampled_dataset.iterrows():
            original_prompt = original_dataset.loc[idx]["prompt"]
            responses.append({"prompt": original_prompt, "synthetic": False})
            
            for _ in range(multiplier):
                try:
                    response = call_llm_with_retry(
                        client=client,
                        model=model,
                        messages=row["prompt"],
                    )
                    generated_prompt = response.choices[0].message.content
                    responses.append({"prompt": generated_prompt, "synthetic": True})
                except Exception as e:
                    logger.error(f"Failed to generate synthetic data after {MAX_RETRIES} retries: {e}")
                    failed_count += 1
                finally:
                    pbar.update(1)
    
    if failed_count > 0:
        logger.warning(f"Failed to generate {failed_count} out of {total_iterations} synthetic entries")
    
    synthetic_df = pd.DataFrame(responses)
    return synthetic_df


def generate_synthetic_dataset_supervised(
    original_dataset, dataset, client, multiplier, model, sample_size
):
    """Generate synthetic data for supervised learning (question-answer pairs)."""
    assert sample_size <= len(
        dataset
    ), f"Sample size {sample_size} cannot be greater than dataset size {len(dataset)}"

    np.random.seed(None)
    sampled_dataset = dataset.sample(n=sample_size, random_state=np.random.randint(0, 2**32 - 1)).copy()

    responses = []
    total_iterations = sample_size * multiplier
    failed_count = 0
    
    with tqdm(total=total_iterations, desc="Generating supervised synthetic data") as pbar:
        for idx, row in sampled_dataset.iterrows():
            # Add original question-answer pair
            responses.append({
                "question": row["original_question"],
                "answer": row["original_answer"],
                "synthetic": False
            })
            
            for _ in range(multiplier):
                try:
                    response = call_llm_with_retry(
                        client=client,
                        model=model,
                        messages=row["prompt"],
                    )
                    generated_content = response.choices[0].message.content
                    question, answer = parse_supervised_response(generated_content)
                    
                    if question and answer:
                        responses.append({
                            "question": question,
                            "answer": answer,
                            "synthetic": True
                        })
                except Exception as e:
                    logger.error(f"Failed to generate synthetic data after {MAX_RETRIES} retries: {e}")
                    failed_count += 1
                finally:
                    pbar.update(1)
    
    if failed_count > 0:
        logger.warning(f"Failed to generate {failed_count} out of {total_iterations} synthetic entries")
    
    synthetic_df = pd.DataFrame(responses)
    return synthetic_df


def parse_supervised_response(content):
    """Parse the LLM response to extract question and answer."""
    question = ""
    answer = ""
    
    if "Question:" in content and "Answer:" in content:
        parts = content.split("Answer:")
        question_part = parts[0]
        answer = parts[1].strip() if len(parts) > 1 else ""
        
        if "Question:" in question_part:
            question = question_part.split("Question:")[1].strip()
    
    return question, answer


def post_process_synthetic_dataset(dataset):
    """Post-process synthetic dataset by cleaning and deduplicating entries."""
    processed_rows = []
    
    for idx, row in dataset.iterrows():
        prompt = row["prompt"]
        
        # Clean up generated question prefix if present
        if isinstance(prompt, str) and "Generated question:" in prompt:
            prompt = prompt.split("Generated question:")[1].strip()
            
            # Keep entries with reasonable length (more than 100 words)
            if len(prompt.split()) >= 100:
                processed_rows.append({"prompt": prompt, "synthetic": row["synthetic"]})
        else:
            processed_rows.append({"prompt": prompt, "synthetic": row["synthetic"]})
    
    processed_df = pd.DataFrame(processed_rows)
    
    # Remove duplicate prompts
    processed_df = processed_df.drop_duplicates(subset=["prompt"])
    
    return processed_df


def post_process_supervised_dataset(dataset):
    """Post-process supervised synthetic dataset."""
    processed_rows = []
    
    for _, row in dataset.iterrows():
        question = row.get("question", "")
        answer = row.get("answer", "")
        
        # Skip empty entries
        if not question or not answer:
            continue
            
        # Skip very short entries
        if len(question.split()) < 5 or len(answer.split()) < 2:
            continue
            
        processed_rows.append({
            "question": question.strip(),
            "answer": answer.strip(),
            "synthetic": row["synthetic"]
        })
    
    processed_df = pd.DataFrame(processed_rows)
    
    # Remove duplicates based on question
    processed_df = processed_df.drop_duplicates(subset=["question"])
    
    return processed_df


def merge_datasets(dataset, synthetic_dataset):
    return pd.concat([dataset, synthetic_dataset], ignore_index=True)


def validate_responses(dataset, min_length=10, max_length=10000):
    """Validate synthetic responses for quality.
    
    Args:
        dataset: DataFrame containing the synthetic data
        min_length: Minimum character length for valid entries
        max_length: Maximum character length for valid entries
    
    Returns:
        DataFrame with validation results and filtered valid entries
    """
    validation_results = []
    
    # Determine the text column based on dataset structure
    text_column = "prompt" if "prompt" in dataset.columns else "question"
    
    for idx, row in dataset.iterrows():
        text = row[text_column]
        is_valid = True
        issues = []
        
        # Check if text is a string
        if not isinstance(text, str):
            is_valid = False
            issues.append("not_string")
        else:
            # Check length constraints
            if len(text) < min_length:
                is_valid = False
                issues.append("too_short")
            elif len(text) > max_length:
                is_valid = False
                issues.append("too_long")
            
            # Check for empty or whitespace-only content
            if not text.strip():
                is_valid = False
                issues.append("empty")
            
            # Check for repetitive content (same word repeated many times)
            words = text.split()
            if len(words) > 5:
                unique_ratio = len(set(words)) / len(words)
                if unique_ratio < 0.2:
                    is_valid = False
                    issues.append("repetitive")
        
        validation_results.append({
            "index": idx,
            "is_valid": is_valid,
            "issues": ",".join(issues) if issues else None
        })
    
    validation_df = pd.DataFrame(validation_results)
    
    # Log validation summary
    valid_count = validation_df["is_valid"].sum()
    total_count = len(validation_df)
    logger.info(f"Validation complete: {valid_count}/{total_count} entries are valid")
    
    if not validation_df["is_valid"].all():
        invalid_reasons = validation_df[~validation_df["is_valid"]]["issues"].value_counts()
        logger.info(f"Invalid entry reasons: {invalid_reasons.to_dict()}")
    
    # Return only valid entries
    valid_indices = validation_df[validation_df["is_valid"]]["index"].tolist()
    return dataset.loc[valid_indices].reset_index(drop=True)


def push_to_huggingface(dataset_path, repo_name, token=None, private=False):
    """Push dataset to Hugging Face Hub.
    
    Args:
        dataset_path: Path to the dataset file to upload
        repo_name: Name of the repository on Hugging Face (format: username/repo-name)
        token: Hugging Face API token (defaults to HF_TOKEN env variable)
        private: Whether the repository should be private
    """
    token = token or os.environ.get("HF_TOKEN")
    
    if not token:
        raise ValueError(
            "Hugging Face token not provided. Set HF_TOKEN environment variable "
            "or pass token parameter."
        )
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    
    api = HfApi(token=token)
    
    # Create the repository if it doesn't exist
    try:
        api.create_repo(repo_id=repo_name, repo_type="dataset", private=private, exist_ok=True)
        logger.info(f"Repository '{repo_name}' is ready")
    except Exception as e:
        logger.error(f"Failed to create repository: {e}")
        raise
    
    # Upload the file
    try:
        filename = os.path.basename(dataset_path)
        api.upload_file(
            path_or_fileobj=dataset_path,
            path_in_repo=filename,
            repo_id=repo_name,
            repo_type="dataset",
        )
        logger.info(f"Successfully uploaded '{filename}' to '{repo_name}'")
    except Exception as e:
        logger.error(f"Failed to upload file: {e}")
        raise


def get_parser():
    parser = argparse.ArgumentParser(description="Draupnir CLI - Synthetic Dataset Generator")
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        help="Path to the dataset file. Supported formats: jsonl, csv, parquet",
    )
    parser.add_argument(
        "--multiplier", "-m", type=int, default=2, help="Multiplier for synthetic data generation"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="synthetic_data.jsonl", help="Output file name"
    )

    parser.add_argument(
        "--model",
        type=str,
        help="The model to use for generating synthetic data",
        default="gpt-4o",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        help="Base URL for OpenAI-compatible API (default: OpenAI API)",
    )
    parser.add_argument(
        "--header_id",
        type=str,
        help="Custom header ID for API authentication",
    )
    parser.add_argument(
        "--supervised", "-s", action="store_true", help="Generate supervised data (question-answer pairs)"
    )

    parser.add_argument(
        "--input_columns", "-i", type=str, help="Input column name in the dataset"
    )
    parser.add_argument(
        "--output_columns", "-c", type=str, help="Output column name for supervised mode"
    )
    parser.add_argument(
        "--sample_size",
        "-n",
        type=int,
        help="Number of samples to consider from dataset",
    )

    parser.add_argument(
        "--push_to_hf",
        "-p",
        action="store_true",
        help="Push the generated dataset to Hugging Face Hub",
    )
    parser.add_argument(
        "--hf_repo",
        type=str,
        help="Hugging Face repository name (format: username/repo-name)",
    )
    parser.add_argument(
        "--hf_private",
        action="store_true",
        help="Make the Hugging Face repository private",
    )
    parser.add_argument(
        "--version", "-v", action="store_true", help="Print Draupnir version"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate generated responses before saving",
    )
    return parser
