# draupnir/main.py

import logging
import os

from openai import OpenAI

from draupnir.utils import (
    generate_synthetic_dataset,
    generate_synthetic_dataset_supervised,
    get_parser,
    load_dataset,
    post_process_supervised_dataset,
    post_process_synthetic_dataset,
    prepare_dataset_supervised,
    prepare_dataset_unsupervised,
    push_to_huggingface,
    save_dataset,
    validate_responses,
)

API_TOKEN = os.environ.get("OPENAI_API_KEY")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger().setLevel(logging.INFO)
logger = logging.getLogger(__name__)

VERSION = "0.1.1"


def main():
    parser = get_parser()
    args = parser.parse_args()

    if args.version:
        logger.info(f"Draupnir v{VERSION}")
        return

    # Validate required arguments
    if not args.dataset:
        logger.error("Dataset path is required. Use --dataset or -d to specify.")
        return

    if not args.input_columns:
        logger.error("Input column is required. Use --input_columns or -i to specify.")
        return

    dataset = load_dataset(args.dataset)
    sample_size = args.sample_size or len(dataset)

    client = OpenAI(
        api_key=API_TOKEN,
        base_url=args.base_url if args.base_url else None,
        default_headers={"id": args.header_id} if args.header_id else {},
    )

    if args.supervised:
        logger.info("Generating supervised synthetic data")
        
        if not args.output_columns:
            logger.error("Output column is required for supervised mode. Use --output_columns or -c to specify.")
            return

        # 1. Prepare the dataset for supervised synthetic data generation
        training_dataset = prepare_dataset_supervised(dataset, args.input_columns, args.output_columns)

        # 2. Generate synthetic data
        logger.info("Generating synthetic question-answer pairs")
        synthetic_dataset = generate_synthetic_dataset_supervised(
            dataset,
            training_dataset,
            client,
            args.multiplier,
            args.model,
            sample_size,
        )
        logger.info("Generated synthetic data")

        # 3. Post-process the synthetic dataset
        logger.info("Post processing synthetic data")
        synthetic_dataset = post_process_supervised_dataset(synthetic_dataset)
        logger.info("Post processed synthetic data")

    else:
        logger.info("Generating unsupervised synthetic data")

        # 1. Prepare the dataset for synthetic data generation
        training_dataset = prepare_dataset_unsupervised(dataset, args.input_columns)

        # 2. Generate synthetic data with responses from LLM
        logger.info("Generating synthetic prompts")
        synthetic_dataset = generate_synthetic_dataset(
            dataset,
            training_dataset,
            client,
            args.multiplier,
            args.model,
            sample_size,
        )
        logger.info("Generated synthetic data")

        # 3. Post-process the synthetic dataset
        logger.info("Post processing synthetic data")
        synthetic_dataset = post_process_synthetic_dataset(synthetic_dataset)
        logger.info("Post processed synthetic data")

    # 4. Validate responses if requested
    if args.validate:
        logger.info("Validating synthetic data")
        synthetic_dataset = validate_responses(synthetic_dataset)
        logger.info("Validation complete")

    # 5. Save the generated data to a file
    save_dataset(synthetic_dataset, args.output)
    output_path = f"output/{args.output}"
    logger.info(f"Saved synthetic data to {output_path}")

    # 6. Push the generated data to Hugging Face Hub (optional)
    if args.push_to_hf:
        if not args.hf_repo:
            logger.error("Hugging Face repository name is required. Use --hf_repo to specify.")
            return
        
        logger.info(f"Pushing dataset to Hugging Face Hub: {args.hf_repo}")
        push_to_huggingface(
            dataset_path=output_path,
            repo_name=args.hf_repo,
            private=args.hf_private,
        )
        logger.info("Successfully pushed to Hugging Face Hub")


if __name__ == "__main__":
    main()
