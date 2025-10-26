# src/summarizer.py

# Make sure you have 'transformers' installed: pip install transformers
from transformers import pipeline

class DocumentSummarizer:
    """
    A class to handle document summarization using pre-trained Hugging Face models.
    """
    def __init__(self, model_name="sshleifer/distilbart-cnn-6-6"):
        """
        Initializes the summarizer with a specified pre-trained model.

        Args:
            model_name (str): The name of the pre-trained summarization model
                              (e.g., "facebook/bart-large-cnn", "sshleifer/distilbart-cnn-12-6").
        """
        try:
            # Load a pre-trained summarization pipeline
            self.summarizer_pipeline = pipeline("summarization", model=model_name)
            print(f"Summarizer initialized with model: {model_name}")
        except Exception as e:
            print(f"Error initializing summarizer with model '{model_name}': {e}")
            self.summarizer_pipeline = None # Set to None to indicate failure

    def summarize(self, text, max_length=150, min_length=30):
        """
        Generates an abstractive summary of the given text using the initialized model.

        Args:
            text (str): The input text string to be summarized.
            max_length (int): The maximum length of the generated summary.
            min_length (int): The minimum length of the generated summary.

        Returns:
            str: The generated summary text, or an error message if summarization fails.
        """
        if self.summarizer_pipeline is None:
            return "Summarizer not initialized due to previous error."
        if not isinstance(text, str) or not text.strip():
            return "Input text is empty or invalid for summarization."

        try:
            # Models like BART-CNN can handle very long inputs and internally truncate them.
            # However, extremely long texts might still exceed model's maximum context.
            summary_result = self.summarizer_pipeline(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False  # Set to True for more varied/creative summaries
            )
            # The pipeline returns a list of dictionaries, we need the 'summary_text' from the first element
            summary = summary_result[0]['summary_text']
            return summary
        except Exception as e:
            print(f"Error during summarization: {e}")
            # Provide a fallback or more informative error summary
            return f"Failed to generate summary: {e}"