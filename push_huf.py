import argparse

from huggingface_hub import HfApi, create_repo
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Upload model to Hugging Face Hub")
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help='Hugging Face repository ID (e.g., "username/model-name")',
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Local path to the model directory",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make repository private (default: False)",
    )
    args = parser.parse_args()

    REPO_ID = args.repo_id
    MODEL_PATH = args.model_path
    PRIVATE = args.private

    try:
        create_repo(repo_id=REPO_ID, repo_type="model", private=PRIVATE, exist_ok=True)
    except Exception as e:
        print(f"Error creating repository: {e}")
        exit(1)

    api = HfApi()

    try:
        api.upload_folder(
            folder_path=MODEL_PATH,
            repo_id=REPO_ID,
            commit_message="push_first_commit",
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.py", "*.bin"],
            ignore_patterns=["global_step*", "rng_state*", "optimizer.pt"],
        )
        print("Upload successful!")
        print(f"Model available at: https://huggingface.co/{REPO_ID}")
    except Exception as e:
        print(f"Upload failed: {e}")
        exit(1)

    try:
        AutoModel.from_pretrained(REPO_ID)
        AutoTokenizer.from_pretrained(REPO_ID)
        print("Model and tokenizer loaded successfully!")
    except Exception as e:
        print(f"Verification failed: {e}")


if __name__ == "__main__":
    main()
