# IMDb Sentiment Analysis using Fine-Tuned DistilBERT

This project fine-tunes a pre-trained `distilbert-base-uncased` model on the IMDb movie review dataset to classify reviews as either positive or negative.

## Project Workflow
1. **Data Preparation:** Loaded the `stanfordnlp/imdb` dataset via Hugging Face `datasets` and tokenized the text with a maximum sequence length of 256 tokens.
2. **Model Setup:** Initialized `AutoModelForSequenceClassification` with 2 output labels (`0` for Negative, `1` for Positive).
3. **Training:** Fine-tuned the model for 2 epochs using the Hugging Face `Trainer` API with a learning rate of `2e-5` and batch size of 16.
4. **Evaluation & Inference:** Evaluated performance on the test set using Accuracy and F1-Score, and implemented a prediction function to classify unseen review sentences.

## Results
* **Test Accuracy:** ~89%
* **Test F1-Score:** ~0.89

## Summary: Transfer Learning, Power & Limitations

### How Transfer Learning is Applied
Instead of training a neural network from scratch on movie reviews, this project uses transfer learning by starting with DistilBERT—a transformer model already pre-trained on Wikipedia and BookCorpus. Because its lower layers already understand English grammar, sentence structure, and context, we only needed to attach a binary classification head on top and update the weights slightly over 2 epochs to adapt it to sentiment analysis.

### Strengths of Using a Pre-Trained LLM
* **Data & Time Efficiency:** Achieves strong accuracy using a few thousand labeled examples and 2 training epochs, whereas training from scratch would require massive datasets and significantly more compute time.
* **Context Awareness:** Unlike traditional bag-of-words or TF-IDF approaches, self-attention allows DistilBERT to capture negation (such as *"not bad at all"*) and word order.

### Limitations
* **Context Length Cap:** DistilBERT has a hard limit of 512 tokens (truncated to 256 here for faster training), meaning crucial sentiment near the end of long reviews can get cut off.
* **Compute & Latency:** Even a distilled transformer is noticeably slower at inference and uses more memory than lightweight models like Logistic Regression or Naive Bayes.
* **Sarcasm & Domain Shift:** The model can still misclassify heavy sarcasm or domain-specific slang that rarely appeared in its pre-training text.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt