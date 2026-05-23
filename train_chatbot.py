#!/usr/bin/env python3
"""
Chatbot Training Script for Student Path Finder
Uses TF-IDF + Cosine Similarity for intent classification
"""

import json
import pickle
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# File paths
DATA_FILE = 'chatbot_data.json'
MODEL_FILE = 'chatbot_model.pkl'
RESPONSES_FILE = 'chatbot_responses.pkl'

def load_data():
    """Load chatbot intents from JSON file"""
    with open(DATA_FILE, 'r') as f:
        data = json.load(f)
    return data['intents']

def prepare_training_data(intents):
    """Prepare questions and responses for training"""
    questions = []
    responses = []
    tags = []

    for intent in intents:
        for pattern in intent['patterns']:
            questions.append(pattern.lower())
            responses.append(intent['responses'])
            tags.append(intent['tag'])

    return questions, responses, tags

def train_model():
    """Train the TF-IDF model"""
    print("Loading chatbot data...")
    intents = load_data()

    print("Preparing training data...")
    questions, responses, tags = prepare_training_data(intents)

    print(f"Training on {len(questions)} sample questions...")

    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),  # Unigrams and bigrams
        stop_words='english',
        min_df=1,
        max_df=0.95
    )

    # Fit and transform questions
    tfidf_matrix = vectorizer.fit_transform(questions)

    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

    # Save the model
    model_data = {
        'vectorizer': vectorizer,
        'tfidf_matrix': tfidf_matrix,
        'responses': responses,
        'tags': tags,
        'questions': questions
    }

    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model_data, f)

    print(f"Model saved to {MODEL_FILE}")

    # Save summary
    summary = {
        'total_questions': len(questions),
        'total_intents': len(intents),
        'tags': list(set(tags))
    }

    with open('chatbot_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n=== Training Complete ===")
    print(f"Total questions: {len(questions)}")
    print(f"Total intents: {len(intents)}")
    print(f"Tags: {', '.join(set(tags))}")
    print(f"\nModel saved to: {MODEL_FILE}")

    return model_data

def test_model(model_data, test_queries):
    """Test the trained model with sample queries"""
    vectorizer = model_data['vectorizer']
    tfidf_matrix = model_data['tfidf_matrix']
    responses = model_data['responses']
    tags = model_data['tags']
    questions = model_data['questions']

    print("\n=== Testing Model ===")
    for query in test_queries:
        query_vec = vectorizer.transform([query.lower()])
        similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

        max_idx = np.argmax(similarities)
        max_score = similarities[max_idx]

        threshold = 0.3

        if max_score < threshold:
            response = "I'm sorry, but that doesn't seem to be related to student career guidance. Please ask questions about career paths, entrance exams, colleges, scholarships, or education options."
        else:
            response = np.random.choice(responses[max_idx])

        print(f"\nQuery: {query}")
        print(f"Best match: {questions[max_idx]} (score: {max_score:.3f})")
        print(f"Response: {response[:100]}...")

if __name__ == '__main__':
    # Train the model
    model_data = train_model()

    # Test with sample queries
    test_queries = [
        "what can I do after 10th",
        "how to prepare for JEE",
        "best medical colleges",
        "scholarships for poor students",
        "what is the weather today"  # Should trigger out-of-scope
    ]

    test_model(model_data, test_queries)

    print("\n=== To use in Flask app ===")
    print("1. Run: python train_chatbot.py")
    print("2. The model will be saved to chatbot_model.pkl")
    print("3. Restart the Flask app to use the trained model")