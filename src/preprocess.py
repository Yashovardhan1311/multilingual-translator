from datasets import load_dataset

def load_translation_dataset():
    dataset = load_dataset("opus_books", "en-fr")
    return dataset


if __name__ == "__main__":
    data = load_translation_dataset()
    sample = data["train"][0]
    print(sample)

    data.save_to_disk("data/translation_data")