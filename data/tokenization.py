
from itertools import chain

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

from data.data_pipeline import load_config, load_raw_dataset


def get_tokenizer(config=None):
    """Load the shared tokenizer."""
    if config is None:
        config = load_config()

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"],
        revision=config.get("model_revision")
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def tokenize_dataset(dataset, tokenizer, config=None):
    """Tokenize each split and create fixed-length sequences."""
    if config is None:
        config = load_config()

    block_size = config["max_seq_length"]
    processed = {}

    def tokenize_batch(examples):
        return tokenizer(
            examples["text"],
            add_special_tokens=False,
            return_attention_mask=False,
            verbose=False
        )

    for split, split_dataset in dataset.items():

        tokenized = split_dataset.map(
            tokenize_batch,
            batched=True,
            remove_columns=split_dataset.column_names,
            desc=f"Tokenizing {split}"
        )

        all_tokens = list(
            chain.from_iterable(tokenized["input_ids"])
        )

        usable_length = (
            len(all_tokens) // block_size
        ) * block_size

        blocks = [
            all_tokens[i:i + block_size]
            for i in range(0, usable_length, block_size)
        ]

        processed[split] = Dataset.from_dict({
            "input_ids": blocks,
            "attention_mask": [
                [1] * block_size for _ in blocks
            ],
            "labels": [block.copy() for block in blocks]
        })

    return DatasetDict(processed)


def prepare_dataset(config=None):
    """Prepare the shared dataset for NTP and MTP."""
    if config is None:
        config = load_config()

    dataset = load_raw_dataset(config)
    tokenizer = get_tokenizer(config)

    processed = tokenize_dataset(
        dataset,
        tokenizer,
        config
    )

    return processed, tokenizer


if __name__ == "__main__":
    dataset, tokenizer = prepare_dataset()

    print("\nProcessed Dataset:")

    for split in ["train", "validation", "test"]:
        print(f"{split}: {len(dataset[split]):,} sequences")

    print("\nVocabulary size:", len(tokenizer))
    print("Sequence length:", len(dataset["train"][0]["input_ids"]))
