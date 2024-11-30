import bitsandbytes as bnb
from datasets import DatasetDict, concatenate_datasets, load_dataset


def find_all_linear_names(model):
    cls = bnb.nn.Linear4bit
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split(".")
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    return list(lora_module_names)


def print_trainable_parameters(model):
    """Prints the number of trainable parameters in the model."""
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"""trainable params: {trainable_params} ||
        all params: {all_param} ||
        trainables%: {100 * trainable_params / all_param}"""
    )


def print_size_splits(final_splits):
    """Prints size of dataset splits."""
    print(f"Train size: {len(final_splits['train'])}")
    print(f"Validation size: {len(final_splits['validation'])}")
    print(f"Test size: {len(final_splits['test'])}")
    return final_splits


def dataset_division(dataset_name):
    """
    Downloading the dataset from huggingface.

    Dividing it into training, validation and test samples.
    """
    # Load datasets
    train_dataset = load_dataset(dataset_name, split="train")
    test_dataset = load_dataset(dataset_name, split="test")
    dataset = concatenate_datasets([train_dataset, test_dataset])

    # Split dataset into train, validation, and test
    train_val_test = dataset.train_test_split(test_size=0.2, seed=42)
    val_test_split = train_val_test["test"].train_test_split(test_size=0.59, seed=42)

    final_splits = DatasetDict(
        {
            "train": train_val_test["train"],
            "validation": val_test_split["train"],
            "test": val_test_split["test"],
        }
    )

    return final_splits


def return_prompt_and_responses(samples):
    return {
        "chosen": samples["chosen"],
        "rejected": samples["rejected"],
    }
