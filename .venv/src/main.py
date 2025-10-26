
#This is My First mini-project.
# src/main.py

from summarizer import DocumentSummarizer
from utils import read_text_from_file, clean_text, split_into_sentences, save_summary_to_file
import os

if __name__ == "__main__":
    # --- Configuration ---
    input_dir = "data/input_docs"
    output_dir = "data/output_summaries"
    sample_doc_name = "sample_article.txt"
    input_filepath = os.path.join(input_dir, sample_doc_name)
    output_filepath = os.path.join(output_dir, f"summary_{sample_doc_name}")

    # Ensure directories exist
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # --- Create a dummy sample_article.txt for testing ---
    if not os.path.exists(input_filepath):
        with open(input_filepath, 'w', encoding='utf-8') as f:
            f.write("""
            Artificial intelligence (AI) is rapidly transforming various industries,
            from healthcare to finance and entertainment. Its ability to process vast
            amounts of data and identify patterns far beyond human capability is
            driving unprecedented innovation. In medicine, AI aids in disease diagnosis,
            drug discovery, and personalized treatment plans, significantly improving
            patient outcomes. Financial institutions leverage AI for fraud detection,
            risk assessment, and algorithmic trading, enhancing security and efficiency.
            The entertainment sector uses AI for content recommendation, special effects,
            and even generating music.

            However, the widespread adoption of AI also brings forth significant ethical
            considerations. Concerns about job displacement, algorithmic bias, privacy
            violations, and the potential for autonomous decision-making without human
            oversight are actively debated. Governments and organizations worldwide are
            working to develop regulations and ethical guidelines to ensure AI is developed
            and deployed responsibly. Addressing these challenges is crucial for harnessing
            AI's full potential while mitigating its risks.
            """)
        print(f"Created a sample document for testing: '{input_filepath}'")

    # --- Main Workflow ---
    print(f"Reading document from: '{input_filepath}'")
    document_text = read_text_from_file(input_filepath)

    if document_text:
        # --- Preprocessing ---
        print("Cleaning and preparing text...")
        cleaned_text = clean_text(document_text)

        # Optional: You can split into sentences if your summarizer needs a list of sentences
        # For 'transformers' pipeline, a single string is often fine, but useful for extractive.
        # sentences = split_into_sentences(cleaned_text)
        # print(f"Text split into {len(sentences)} sentences.")

        # --- Summarization ---
        # It's good practice to provide sufficient text to the summarizer,
        # often more than the max_length of the summary.
        # For models like BART-CNN, input text typically gets truncated by the model itself
        # if it's too long, but it handles full documents well.
        summarizer = DocumentSummarizer(model_name="facebook/bart-large-cnn")
        print("Generating summary...")
        generated_summary = summarizer.summarize(cleaned_text, max_length=150, min_length=30)

        print("\n--- Original Text (first 300 chars after cleaning) ---")
        print(cleaned_text[:300] + "...")
        print("\n--- Generated Summary ---")
        print(generated_summary)

        # --- Save Summary ---
        save_summary_to_file(generated_summary, output_filepath)
    else:
        print("Could not read document. Exiting.")