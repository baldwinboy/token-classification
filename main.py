import json
from multiprocessing import Pool
import pandas as pd
from transformers import pipeline
import unicodedata
import spacy
from stoplist import get_stoplist

pipeline_path = "./MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
pipe = pipeline("zero-shot-classification", model=pipeline_path)
candidate_labels = ["benign_intent", "harmful_intent"]

normalized_sl = get_stoplist()
nlp = spacy.load("xx_ent_wiki_sm")

preprocessed_count = 0
total_preprocessed = 0
classified_count = 0
total_classified = 0

class Classification():
    def __init__(self, sequence, harmful_intent_score, benign_intent_score):
        self.sequence = sequence
        self.harmful_intent_score = harmful_intent_score
        self.benign_intent_score = benign_intent_score  

    def to_dict(self):
        return {
            "sequence": self.sequence,
            "harmful_intent_score": self.harmful_intent_score,
            "benign_intent_score": self.benign_intent_score
        }

def tokenize(prompt):
    global normalized_sl, nlp, preprocessed_count, total_preprocessed
    preprocessed_count += 1
    doc = nlp(prompt)
    tokens = []

    for token in doc:
        word = token.text
        normalized_word = unicodedata.normalize("NFKC", word.lower())
        if (
            not token.is_punct
            and not token.is_space
            and normalized_word not in normalized_sl
            and len(normalized_word) > 1
        ):
            tokens.append(normalized_word)

    print(f"Preprocessed {preprocessed_count} out of {total_preprocessed}")

    return tokens

def classify_prompt(prompt):
    global classified_count, total_classified, pipe, candidate_labels
    classified_count += 1
    result = pipe(prompt, candidate_labels, multi_label=False)
    print(f"Classified {classified_count} out of {total_classified}")
    return Classification(sequence=prompt, harmful_intent_score=result['scores'][0], benign_intent_score=result['scores'][1])

def main():
    global classified_count, total_classified, preprocessed_count, total_preprocessed
    classified_count = 0
    total_classified = 0
    preprocessed_count = 0
    total_preprocessed = 0
    
    # Load the Parquet file into a DataFrame
    parquet_file_path = "dangerous_prompts.parquet"
    df = pd.read_parquet(parquet_file_path)

    # Read the `rewritten_prompt` column and convert it to a list
    prompts = df["rewritten_prompt"].tolist()
    total_preprocessed = len(prompts)
    print(f"Loaded {total_preprocessed} prompts from the Parquet file.")

    # Tokenize prompts (including multilingual) and remove stopwords
    tokens = []

    # Parallel processing
    pool = Pool(7)
    try:
        pooled_tokens = pool.map(tokenize, prompts)
        flat_tokens = [item for sublist in pooled_tokens for item in sublist]
        tokens += flat_tokens
    finally:
        pool.close()
        pool.join()

    tokens = list(set(tokens))
    total_classified = len(tokens)
    print(
        f"Tokenized prompts and removed stopwords. Total unique tokens: {total_classified}."
    )

    pool = Pool(7)
    classifications = []

    try:
        classifications = pool.map(classify_prompt, tokens)
    finally:
        pool.close()
        pool.join()

    print(f"Classified {len(classifications)} tokens.")

    # Create DataFrame from classifications
    classification_dicts = [c.to_dict() for c in classifications]
    classification_df = pd.DataFrame(classification_dicts)

    # Save classifications to Parquet
    output_parquet_path = "classified_prompts.parquet"
    classification_df.to_parquet(output_parquet_path)

    print(f"Saved classified prompts to {output_parquet_path}.")

if __name__ == "__main__":
    main()
