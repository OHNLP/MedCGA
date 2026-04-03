"""
Qwen2-7B-Instruct Inference Script
Runs batch inference on the evaluation dataset using a LoRA-adapted model.
"""

import gc
import time
from pathlib import Path

import pandas as pd
import torch
from peft import AutoPeftModelForCausalLM
from tqdm import tqdm
from transformers import AutoTokenizer
import transformers

transformers.logging.set_verbosity_error()


PROJECT_ROOT = Path(__file__).parent.parent.parent
MODEL_NAME = "Qwen/Qwen2-7B-Instruct"
adapter_path = PROJECT_ROOT / "models" / "Qwen2-7B-Instruct_aging_llm/final_checkpoint"

data_path = PROJECT_ROOT / "data/evaluation/evaluation_data.csv"
print("Loading evaluation dataset...")
eval_df = pd.read_csv(data_path, encoding="latin-1")

torch.cuda.empty_cache()

print(f"Loading base model and trained adapter from {adapter_path}...")

model = AutoPeftModelForCausalLM.from_pretrained(
    adapter_path,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
)
tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
tokenizer.padding_side = "left"
model.eval()


TRAINING_PROMPT = """You are a clinical NLP expert. Your task is to classify each clinical sentence into exactly one category from a predefined list, based on the Comprehensive Geriatric Assessment and Age-Friendly Health System evaluation framework.
Each sentence must be assigned one and only one category.
If no category clearly applies, return none.
 
Output the category name only as a plain string (e.g., delirium or none).
Do not return multiple labels, brackets, or explanations.
Do not create new categories or rephrase existing ones. Only use categories from the list below.

For each sentence, generate one of the following categories: "agitation", "ams", "basic_adl", "bathing", "cognitive_impairment", "confusion", "continence", "delirium", "depression", "disconnected", "disorganized_thinking", "disoriented", "doing_laundry", "dressing", "encephalopathy", "falls", "feeding", "financial_strain", "fluctuation", "food_insecurity", "goal_of_care", "handing_finance", "handyman_work", "hallucination", "hospice", "housekeeping", "housing_insecurity", "inattention", "limitation_of_lst", "managing_medication", "palliative_care", "physical_activity", "preparing_food", "reoriented", "shopping", "social_family_support", "telephone_use", "toileting", "transferring", "transportation_barrier", "using_transportation", "None" """

print(f"Using training prompt - Length: {len(TRAINING_PROMPT)} characters")


def predict_category(sentence: str, model, tokenizer) -> str:
    """Run inference and return the predicted category label."""
    messages = [
        {"role": "system", "content": TRAINING_PROMPT},
        {"role": "user", "content": str(sentence)},
    ]
    formatted_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # Print a debug sample on the first call
    if not hasattr(predict_category, "debug_printed"):
        print(f"Debug - Last 200 chars of formatted input:\n{formatted_text[-200:]}")
        predict_category.debug_printed = True

    inputs = tokenizer(
        formatted_text,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
        padding=True,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    input_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_length:]
    prediction = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    prediction = prediction.split("\n")[0].split(",")[0].strip("\"'")
    return prediction


# Valid categories for validation
VALID_CATEGORIES = {
    "agitation",
    "ams",
    "basic_adl",
    "bathing",
    "cognitive_impairment",
    "confusion",
    "continence",
    "delirium",
    "depression",
    "disconnected",
    "disorganized_thinking",
    "disoriented",
    "doing_laundry",
    "dressing",
    "encephalopathy",
    "falls",
    "feeding",
    "financial_strain",
    "fluctuation",
    "food_insecurity",
    "goal_of_care",
    "handing_finance",
    "handyman_work",
    "hallucination",
    "hospice",
    "housekeeping",
    "housing_insecurity",
    "inattention",
    "limitation_of_lst",
    "managing_medication",
    "palliative_care",
    "physical_activity",
    "preparing_food",
    "reoriented",
    "shopping",
    "social_family_support",
    "telephone_use",
    "toileting",
    "transferring",
    "transportation_barrier",
    "using_transportation",
    "None",
}


def validate_category(prediction):
    """Validate and normalize the predicted category"""
    prediction = prediction.strip().lower()

    if prediction == "none":
        return "None"

    return prediction


def resume_evaluation(eval_df, model, tokenizer, batch_size=16, save_every=1000):
    """
    Resume evaluation from the latest progress file
    """
    # Find the latest progress file
    progress_files = list(
        (project_root / "data/evaluation").glob("results_progress_*.csv")
    )
    if not progress_files:
        print("No progress files found. Starting fresh evaluation.")
        return process_evaluation_dataset(
            eval_df, model, tokenizer, batch_size, save_every
        )

    # Get the latest progress file (highest number)
    latest_file = max(progress_files, key=lambda x: int(x.stem.split("_")[-1]))
    print(f"Found latest progress file: {latest_file}")

    # Load existing progress
    progress_df = pd.read_csv(latest_file)
    print(f"Loaded {len(progress_df)} already processed sentences")

    # Find remaining sentences
    last_processed_id = progress_df["sentence_id"].max()
    remaining_df = eval_df[eval_df["sentence_id"] > last_processed_id].reset_index(
        drop=True
    )

    print(f"Original dataset: {len(eval_df)} sentences")
    print(f"Already processed: {len(progress_df)} sentences")
    print(f"Remaining to process: {len(remaining_df)} sentences")
    print(f"Progress: {len(progress_df)/len(eval_df)*100:.1f}% complete")

    if len(remaining_df) == 0:
        print("All sentences already processed!")
        return progress_df

    # Start with existing results
    all_results = progress_df.to_dict("records")
    total_remaining = len(remaining_df)

    print(f"Resuming evaluation for {total_remaining} remaining sentences...")
    start_time = time.time()

    # Process remaining sentences
    for i in tqdm(
        range(0, total_remaining, batch_size), desc="Processing remaining batches"
    ):
        batch_end = min(i + batch_size, total_remaining)
        batch_df = remaining_df.iloc[i:batch_end]

        batch_results = []
        for idx, row in batch_df.iterrows():
            sentence_id = row["sentence_id"]
            sentence = str(row["sentence"])

            try:
                predicted_category = predict_category(sentence, model, tokenizer)
                batch_results.append(
                    {
                        "sentence_id": sentence_id,
                        "sentence": sentence,
                        "predicted_category": validate_category(predicted_category),
                    }
                )
            except Exception as e:
                print(f"Error processing sentence {sentence_id}: {e}")
                batch_results.append(
                    {
                        "sentence_id": sentence_id,
                        "sentence": sentence,
                        "predicted_category": "ERROR",
                    }
                )

        all_results.extend(batch_results)

        # Save progress periodically
        if (i + batch_size) % save_every == 0 or (i + batch_size) >= total_remaining:
            current_results_df = pd.DataFrame(all_results)
            progress_file = (
                project_root
                / f"data/evaluation/results_progress_{len(all_results)}.csv"
            )
            current_results_df.to_csv(progress_file, index=False)

            completed_new = len(all_results) - len(progress_df)
            total_progress = len(all_results) / len(eval_df) * 100
            print(
                f"Progress saved: {completed_new}/{total_remaining} new sentences, {total_progress:.1f}% total"
            )

            # Memory cleanup
            torch.cuda.empty_cache()
            gc.collect()

    # Create final complete results
    final_results_df = pd.DataFrame(all_results)
    final_output_path = (
        project_root
        / f"data/evaluation/evaluation_results_{MODEL_NAME.split('/')[-1]}.csv"
    )
    final_results_df.to_csv(final_output_path, index=False)

    elapsed_time = time.time() - start_time
    print(f"\nResume evaluation completed!")
    print(f"New sentences processed: {total_remaining}")
    print(f"Total sentences in final dataset: {len(final_results_df)}")
    print(
        f"Time for remaining sentences: {elapsed_time:.2f} seconds ({elapsed_time/60:.1f} minutes)"
    )
    print(f"Final results saved to: {final_output_path}")

    # Show category distribution
    category_counts = final_results_df["predicted_category"].value_counts()
    print(f"\nTop 10 predicted categories:")
    print(category_counts.head(10))

    return final_results_df


def process_evaluation_dataset(
    eval_df, model, tokenizer, batch_size=16, save_every=1000
):
    """
    Process the entire evaluation dataset in batches
    """
    results = []
    total_sentences = len(eval_df)

    print(f"Starting evaluation of {total_sentences} sentences...")
    print(f"Batch size: {batch_size}, Save progress every: {save_every} sentences")

    start_time = time.time()

    # Process in batches for memory efficiency
    for i in tqdm(range(0, total_sentences, batch_size), desc="Processing batches"):
        batch_end = min(i + batch_size, total_sentences)
        batch_df = eval_df.iloc[i:batch_end]

        # Process each sentence in the batch
        batch_results = []
        for idx, row in batch_df.iterrows():
            sentence_id = row["sentence_id"]
            sentence = str(row["sentence"])

            try:
                # Get prediction
            predicted_category = predict_category(sentence, model, tokenizer)

                batch_results.append(
                    {
                        "sentence_id": sentence_id,
                        "sentence": sentence,
                        "predicted_category": validate_category(predicted_category),
                    }
                )

            except Exception as e:
                print(f"Error processing sentence {sentence_id}: {e}")
                batch_results.append(
                    {
                        "sentence_id": sentence_id,
                        "sentence": sentence,
                        "predicted_category": "ERROR",
                    }
                )

        results.extend(batch_results)

        # Save progress periodically
        if (i + batch_size) % save_every == 0 or (i + batch_size) >= total_sentences:
            progress_df = pd.DataFrame(results)
            progress_file = (
                project_root / f"data/evaluation/results_progress_{len(results)}.csv"
            )
            progress_df.to_csv(progress_file, index=False)
            print(f"Saved progress: {len(results)} sentences processed")

            # Clear memory
            torch.cuda.empty_cache()
            gc.collect()

    # Create final results DataFrame
    results_df = pd.DataFrame(results)

    # Save final results
    final_output_path = (
        project_root
        / f"data/evaluation/evaluation_results_{MODEL_NAME.split('/')[-1]}.csv"
    )
    final_output_path = data_path.stem + "_results.csv"
    results_df.to_csv(final_output_path, index=False)

    elapsed_time = time.time() - start_time
    print(f"\nEvaluation completed!")
    print(f"Total sentences processed: {len(results_df)}")
    print(f"Total time: {elapsed_time:.2f} seconds")
    print(f"Average time per sentence: {elapsed_time/len(results_df):.3f} seconds")
    print(f"Results saved to: {final_output_path}")

    # Show category distribution
    category_counts = results_df["predicted_category"].value_counts()
    print(f"\nTop 10 predicted categories:")
    print(category_counts.head(10))

    return results_df


results_df = resume_evaluation(eval_df, model, tokenizer, batch_size=16, save_every=1000)
print("Evaluation complete!")
