import os
from datasets import load_dataset
from transformers import (
    MarianTokenizer,
    MarianMTModel,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments
)

# Configuration
MODEL_NAME = "Helsinki-NLP/opus-mt-en-fr"

def load_data():
    """Loads and shuffles a small subset of the dataset."""
    dataset = load_dataset("opus_books", "en-fr")
    # Using 2000 samples for faster training on Mac
    return dataset["train"].shuffle(seed=42).select(range(2000))

def load_model_and_tokenizer():
    """Initializes the tokenizer and model."""
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME)
    return tokenizer, model

def tokenize_data(dataset, tokenizer):
    """Processes the dataset into the format the model expects."""
    def tokenize_function(examples):
        # Extract the English and French strings from the batch
        inputs = [ex["en"] for ex in examples["translation"]]
        targets = [ex["fr"] for ex in examples["translation"]]
        
        return tokenizer(
            inputs, 
            text_target=targets, 
            truncation=True, 
            padding="max_length", 
            max_length=128
        )

    return dataset.map(tokenize_function, batched=True)

def train_model():
    # 1. Setup
    print("--- Loading Data ---")
    dataset = load_data()
    
    print("--- Loading Model & Tokenizer ---")
    tokenizer, model = load_model_and_tokenizer()
    
    print("--- Tokenizing Dataset ---")
    tokenized_dataset = tokenize_data(dataset, tokenizer)

    # 2. Data Collator (handles dynamic padding)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model
    )

    # 3. Training Arguments (Updated for 2025 library versions)
    training_args = TrainingArguments(
        output_dir="./models",
        eval_strategy="no",        # FIXED: Changed from evaluation_strategy
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        num_train_epochs=1,
        weight_decay=0.01,
        save_total_limit=1,
        logging_steps=50,
        save_strategy="epoch",
        report_to="none",
        use_mps_device=True      # Recommended: Uncomment if you have an M1/M2/M3 Mac
    )

    # 4. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    # 5. Execute Training
    print("--- Starting Training ---")
    trainer.train()
    
    # 6. Save final model
    print("--- Saving Model ---")
    save_path = "models/translation-model"
    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"Done! Model and tokenizer saved in {save_path}")

if __name__ == "__main__":
    train_model()