"""
XML Annotation Preprocessing Script
Converts annotated EHR XML files into a training-ready DataFrame.
Positive examples come from human annotations; negative examples are sampled
from unannotated sentences at a fixed ratio.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42
NEGATIVE_SAMPLE_RATIO = 3  # unannotated sentences sampled per annotated sentence

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def process_annotations(corpus):
    annotation_rows = []
    sentence_rows = []

    # Collect all annotations and sentences
    for file in corpus.files:
        text = extract_text_from_xml(file)

        annotations = corpus.data[file.name]
        for concept, items in annotations.items():
            for item in items:
                if "sentence" in item:
                    annotation_rows.append(
                        {
                            "sentence": item["sentence"],
                            "concept": concept,
                            "certainty": item.get("certainty", ""),
                            "status": item.get("status", ""),
                            "experiencer": item.get("experiencer", ""),
                            "exclusion": item.get("exclusion", ""),
                        }
                    )

        # Get all sentences for potential negative examples
        sentences = get_sentences_from_text(text)
        for sentence in sentences:
            sentence_rows.append({"sentence": sentence})

    # Create DataFrames and remove duplicates
    annotation_df = pd.DataFrame(annotation_rows).drop_duplicates(
        subset=["sentence", "concept"]
    )
    sentence_df = pd.DataFrame(sentence_rows).drop_duplicates(subset=["sentence"])

    # Mark examples that meet criteria - but keep all annotated examples
    criteria_mask = (
        (annotation_df["exclusion"] != "yes")
        & (annotation_df["certainty"] == "confirmed")
        & (annotation_df["status"].isin(["present", "history"]))
        & (annotation_df["experiencer"] == "patient")
    )

    # Keep all annotated examples, just mark usable based on criteria
    annotated_examples = annotation_df.copy()
    annotated_examples["usable"] = criteria_mask

    # Get unannotated sentences
    annotated_sentences = set(annotation_df["sentence"])
    unannotated_sentences = list(set(sentence_df["sentence"]) - annotated_sentences)

    n_annotated = len(annotation_df)
    n_additional_needed = n_annotated * NEGATIVE_SAMPLE_RATIO

    if n_additional_needed > 0 and unannotated_sentences:
        random.seed(RANDOM_SEED)
        sampled_sentences = random.sample(
            unannotated_sentences, min(n_additional_needed, len(unannotated_sentences))
        )

        additional_examples = pd.DataFrame(
            {
                "sentence": sampled_sentences,
                "concept": "None",
                "certainty": "",
                "status": "",
                "experiencer": "",
                "exclusion": "",
                "usable": False,
            }
        )
    else:
        additional_examples = pd.DataFrame()

    # Combine all examples
    final_df = pd.concat(
        [annotated_examples, additional_examples], ignore_index=True
    ).reset_index(drop=True)

    return final_df


if __name__ == "__main__":
    corpus = Corpus(data_dir)
    df = process_annotations(corpus)
    print("Total annotated examples:", len(df[df["concept"] != "None"]))
    print("Examples meeting criteria (usable):", len(df[df["usable"]]))
    print("Additional examples (concept=None):", len(df[df["concept"] == "None"]))
