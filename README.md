
# AI-Powered Movie Review Sentiment Analysis

## Project Overview
This project uses a fine-tuned DistilBERT Transformer model to classify movie reviews as Positive or Negative.

The application allows users to enter multiple movie reviews and analyze their sentiment with confidence scores.

## Live Demo

Try the deployed application here:

https://ai-movie-review-sentiment-analysis-nhvcmqd9b6nqhddgkhc3ph.streamlit.app/

## Trained Model

The fine-tuned DistilBERT model is hosted on Hugging Face.

[View Trained Model on Hugging Face](https://huggingface.co/anvitha-shetty/movie-review-distilbert-sentiment)

## Technologies Used
- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Pandas
- Streamlit
- Google Colab

## Dataset
- Dataset: Rotten Tomatoes
- Training samples: 2,000 (selected subset)
- Validation samples: 1,066
- Test samples: 1,066
- Classes: Positive and Negative

## Model Training
- Pretrained model: DistilBERT
- Fine-tuning epochs: 2
- Batch size: 16
- Maximum token length: 128
- Loss function: Cross Entropy Loss

## Model Evaluation

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 82.83% | 81.43% |
| Macro Precision | 0.83 | 0.82 |
| Macro Recall | 0.83 | 0.81 |
| Macro F1-score | 0.83 | 0.81 |

The model was evaluated on separate validation and test datasets.

## Application Features
- Multiple review analysis
- Positive and Negative sentiment prediction
- Confidence score for each prediction
- Results displayed in a table

## Project Structure

```text
AI-Movie-Review-Sentiment-Analysis/
├── app.py
├── requirements.txt
└── README.md

```
