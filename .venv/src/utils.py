# src/utils.py

import re
import os
import nltk
from nltk.tokenize import sent_tokenize # Specifically import sent_tokenize

# Ensure NLTK 'punkt' is downloaded. This will only run if not already present.
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    print("Downloading NLTK 'punkt' tokenizer data...")
    nltk.download('punkt')
    print("NLTK 'punkt' download complete.")


def read_text_from_file(filepath):
    """
    Reads text content from a specified file.

    Args:
        filepath (str): The full path to the text file.

    Returns:
        str or None: The content of the file as a string, or None if an error occurs.
    """
    if not os.path.exists(filepath):
        print(f"Error: File not found at '{filepath}'. Please check the path.")
        return None
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        return content
    except UnicodeDecodeError:
        print(f"Error: Could not decode '{filepath}' with UTF-8. Trying 'latin-1'.")
        try:
            with open(filepath, 'r', encoding='latin-1') as f:
                content = f.read()
            return content
        except Exception as e:
            print(f"Error reading file '{filepath}' even with 'latin-1' encoding: {e}")
            return None
    except Exception as e:
        print(f"An unexpected error occurred while reading file '{filepath}': {e}")
        return None


def clean_text(text):
    """
    Performs basic text cleaning: removes extra whitespace,
    removes non-alphanumeric characters (keeping spaces and basic punctuation),
    and converts to lowercase.

    Args:
        text (str): The input text string.

    Returns:
        str: The cleaned text.
    """
    if not isinstance(text, str):
        print(f"Warning: Expected string for cleaning, got {type(text)}. Returning empty string.")
        return ""

    # Remove extra whitespaces (tabs, multiple spaces, newlines)
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove characters that are not letters, numbers, basic punctuation, or spaces
    # Keeps periods, commas, question marks, exclamation marks, hyphens, parentheses, quotes
    text = re.sub(r'[^a-zA-Z0-9.,?!-()\s\'"]', '', text)

    # Convert to lowercase
    text = text.lower()

    return text


def split_into_sentences(text):
    """
    Splits text into a list of sentences using NLTK's Punkt tokenizer.

    Args:
        text (str): The input text string.

    Returns:
        list: A list of sentences. Returns an empty list if input is not a string.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        sentences = sent_tokenize(text)
        return sentences
    except Exception as e:
        print(f"Error during sentence tokenization: {e}")
        return []


def save_summary_to_file(summary_text, output_filepath):
    """
    Saves the generated summary text to a specified file.

    Args:
        summary_text (str): The summary content to save.
        output_filepath (str): The full path where the summary should be saved.
    """
    if not isinstance(summary_text, str):
        print(f"Warning: Expected string for summary, got {type(summary_text)}. Not saving.")
        return

    try:
        # Ensure the output directory exists
        output_dir = os.path.dirname(output_filepath)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        with open(output_filepath, 'w', encoding='utf-8') as f:
            f.write(summary_text)
        print(f"Summary successfully saved to '{output_filepath}'")
    except Exception as e:
        print(f"Error saving summary to '{output_filepath}': {e}")