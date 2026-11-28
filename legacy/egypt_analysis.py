#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Full Example Script for Bilingual (English & Egyptian Arabic) Data Analysis
-------------------------------------------------------------------------
Covers:
  1) Topic Modeling
  2) Sentiment Analysis
  3) Discourse Around Key Events
  4) Network Analysis
  5) Code-Switching Analysis

Requirements:
  pip install zstandard nltk scikit-learn gensim transformers torch networkx python-louvain langdetect

Optional/Recommended:
  pip install camel-tools (for advanced Arabic morphological analysis)
"""

import zstandard as zstd
import io
import json
import os
import re
from datetime import datetime
from collections import defaultdict, Counter

# NLP & ML Libraries
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 42  # for reproducibility

import networkx as nx
import community  # python-louvain for community detection

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# If using Transformers-based models
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -------------------------------------------------------------------------
# 0. READING AND CLEANING THE DATA
# -------------------------------------------------------------------------

# Make sure to download NLTK data (stopwords, VADER lexicon, etc.) once:
# nltk.download('stopwords')
# nltk.download('vader_lexicon')

def read_zst_file(file_path):
    """
    Reads a ZST file containing Reddit submissions data (each line is a JSON).
    Returns a list of dictionaries.
    """
    data = []
    try:
        with open(file_path, 'rb') as f:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(f) as reader:
                text_stream = io.TextIOWrapper(reader, encoding='utf-8')
                for idx, line in enumerate(text_stream):
                    try:
                        submission = json.loads(line)
                        data.append({
                            "id": submission.get("id"),
                            "title": submission.get("title"),
                            "selftext": submission.get("selftext"),
                            "score": submission.get("score"),
                            "num_comments": submission.get("num_comments"),
                            "created_utc": submission.get("created_utc"),
                            "subreddit": submission.get("subreddit"),
                            "author": submission.get("author", None),
                            # Add more fields if needed
                        })
                        if idx % 10000 == 0:
                            print(f"Processed {idx} submissions...")
                    except json.JSONDecodeError:
                        continue
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
    return data

def basic_clean_text(text):
    """
    Basic cleaning for bilingual text:
      - Remove URLs
      - Remove unwanted symbols
      - Lowercase (for English), but be careful with Arabic
      - (Optional) remove diacritics for Arabic if needed
    """
    if not text:
        return ""
    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    # Remove punctuation/special characters except Arabic letters, English letters, digits
    # This is a naive approach—feel free to refine.
    text = re.sub(r"[^a-zA-Z0-9\u0621-\uFEFF\s]", '', text)
    return text.strip()

def combine_title_selftext(submission):
    """
    Combine title and selftext into a single text string for easier processing.
    """
    title = submission.get("title", "") or ""
    selftext = submission.get("selftext", "") or ""
    return title + " " + selftext

def parse_date(created_utc):
    """
    Convert 'created_utc' (epoch time) to a datetime object.
    """
    if not created_utc:
        return None
    return datetime.utcfromtimestamp(created_utc)

def load_data(file_path):
    """
    Full pipeline to:
      1) read the data
      2) basic cleaning
      3) store cleaned text + datetime
    """
    submissions_raw = read_zst_file(file_path)
    cleaned_data = []
    
    for sub in submissions_raw:
        combined = combine_title_selftext(sub)
        cleaned = basic_clean_text(combined)
        sub_date = parse_date(sub["created_utc"])
        cleaned_data.append({
            "id": sub["id"],
            "author": sub["author"],
            "text": cleaned,
            "score": sub["score"],
            "num_comments": sub["num_comments"],
            "created_dt": sub_date,
            "subreddit": sub["subreddit"]
        })
    
    # Filter out empty texts
    cleaned_data = [x for x in cleaned_data if x["text"]]
    return cleaned_data


# Example usage:
if __name__ == "__main__":
    file_path = "reddit_data/Egypt_submissions.zst"
    if not os.path.exists(file_path):
        print("Please provide a valid file path.")
    else:
        submissions_data = load_data(file_path)
        print(f"Loaded and cleaned {len(submissions_data)} submissions.")

    # -------------------------------------------------------------------------
    # 1. TOPIC MODELING
    # -------------------------------------------------------------------------
    # We'll demonstrate a simple LDA approach using TF-IDF as input.

    # Extract texts
    texts = [sub["text"] for sub in submissions_data]

    # Initialize a TF-IDF Vectorizer
    # For a large bilingual corpus, consider a higher max_features (e.g., 20k, 50k)
    tfidf_vectorizer = TfidfVectorizer(max_features=5000, 
                                       ngram_range=(1, 2), 
                                       stop_words='english') 
    # NOTE: For Arabic stopwords, you might build a custom list or use Camel Tools.
    
    tfidf_matrix = tfidf_vectorizer.fit_transform(texts)

    # LDA
    n_topics = 5  # choose an appropriate number
    lda_model = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda_model.fit(tfidf_matrix)

    feature_names = tfidf_vectorizer.get_feature_names_out()
    for idx, topic_dist in enumerate(lda_model.components_):
        print(f"Topic #{idx}:")
        top_features = topic_dist.argsort()[:-11:-1]  # top 10
        print(" ".join([feature_names[i] for i in top_features]))
        print()

    # (Optional) Time-series analysis of topic prevalence
    # E.g., group by year, transform each text, and average the topic distribution.

    # -------------------------------------------------------------------------
    # 2. SENTIMENT ANALYSIS
    # -------------------------------------------------------------------------
    # We'll do a quick demonstration with NLTK's VADER (English-specific).
    # For Arabic, you'd need an Arabic model or a custom approach.

    nltk.download('vader_lexicon', quiet=True)  # ensure downloaded
    sia = SentimentIntensityAnalyzer()

    # We will store sentiment (compound) in our data
    for sub in submissions_data:
        score_dict = sia.polarity_scores(sub["text"])
        sub["sentiment_vader"] = score_dict["compound"]

    # Example: average sentiment by year
    sentiment_by_year = defaultdict(list)
    for sub in submissions_data:
        dt = sub["created_dt"]
        if dt:
            year = dt.year
            sentiment_by_year[year].append(sub["sentiment_vader"])

    for yr in sorted(sentiment_by_year.keys()):
        avg_sentiment = sum(sentiment_by_year[yr]) / len(sentiment_by_year[yr])
        print(f"Year: {yr}, Average VADER sentiment: {avg_sentiment:.3f}")

    # (Optional) For Arabic sentiment, consider something like "aubmindlab/bert-base-arabert" from Hugging Face:
    """
    model_name = "aubmindlab/bert-base-arabert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    def get_arabic_sentiment(text):
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]
        # e.g., interpret index 0 as negative, index 1 as positive
        # This is just an illustration; you need a real fine-tuned sentiment model
        return float(probs[1]) - float(probs[0])  # simplistic measure
    """

    # -------------------------------------------------------------------------
    # 3. DISCOURSE AROUND KEY HISTORICAL EVENTS
    # -------------------------------------------------------------------------
    # We'll do a simple keyword-based search for example "revolution", "Tahrir", etc.

    event_keywords = {
        '2011_revolution': ['tahrir', 'mubarak', 'revolution', '25january'],
        'economic_crisis': ['subsidies', 'imf', 'inflation', 'pound', 'currency']
        # Add more as needed
    }

    # Gather texts that match each set of keywords
    event_texts = {k: [] for k in event_keywords}

    for sub in submissions_data:
        text_lower = sub["text"].lower()
        for event, keywords in event_keywords.items():
            if any(kw in text_lower for kw in keywords):
                event_texts[event].append(sub["text"])

    # Now you can do deeper analysis (topic, sentiment) for each event bucket:
    for event, texts_list in event_texts.items():
        print(f"\n--- Event: {event} ---")
        print(f"Number of matching submissions: {len(texts_list)}")
        # Possibly run topic modeling or sentiment analysis on these texts_list only.
        # Or do a time-range analysis around 2011 for "2011_revolution", etc.

    # -------------------------------------------------------------------------
    # 4. NETWORK ANALYSIS
    # -------------------------------------------------------------------------
    # For a proper user-to-user reply network, you need **comments** with parent_id 
    # references. If you only have submissions, we can demonstrate a simpler 
    # "submission-level" or "author-to-topic" network.

    # Example: We'll create a simple bipartite graph of user <-> topic clusters 
    # from the LDA. This is just a demonstration.

    # 1) Get dominant topic for each submission
    def get_dominant_topic(lda_model, tfidf_vector, index):
        # returns the index of the highest-probability topic
        topic_probs = lda_model.transform(tfidf_vector[index])
        return topic_probs.argmax()

    G = nx.Graph()
    # We'll treat "user:username" as one node type, and "topic:i" as another.

    # A dictionary to map submission index -> dominant topic
    submission_topic_map = {}
    for i, sub in enumerate(submissions_data):
        # transform the i-th doc into the LDA topic distribution
        dom_topic = get_dominant_topic(lda_model, tfidf_matrix, i)
        submission_topic_map[i] = dom_topic

    # Build edges
    for i, sub in enumerate(submissions_data):
        author = sub["author"]
        if author and author != "[deleted]" and author != "None":
            topic_node = f"topic:{submission_topic_map[i]}"
            author_node = f"user:{author}"
            G.add_node(author_node, type='user')
            G.add_node(topic_node, type='topic')
            G.add_edge(author_node, topic_node)

    print(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

    # Community detection (only makes sense if we treat it as an undirected projection)
    # We can do a user-projection or a topic-projection. Here, we do user-projection:
    # NOTE: This can be large if there are many users.

    users = [n for n, d in G.nodes(data=True) if d['type'] == 'user']
    # project to user-user network based on shared topics
    # a naive approach is to iterate over topics and connect all authors who share them
    # (But for large data, consider more efficient solutions or skip projection.)

    # For demonstration, let's do a quick partition on the bipartite graph ignoring node types:
    partition = community.best_partition(G)
    # This gives us a dictionary node->community_id
    print("Community Detection (Louvain) complete. Sample output:")
    sample_nodes = list(partition.items())[:10]
    print(sample_nodes)

    # -------------------------------------------------------------------------
    # 5. CODE-SWITCHING AND DIALECT USE
    # -------------------------------------------------------------------------
    # We'll do a naive approach with langdetect for each sentence or chunk.
    # This is quite simplistic and might not accurately handle short tokens or 
    # transliterated Arabic ("7aga", "3eish", etc.).

    # Example function to detect language of a chunk.
    # We must catch exceptions because langdetect can fail on short texts.
    def detect_language(chunk):
        try:
            return detect(chunk)
        except:
            return "unknown"

    # We'll define code-switching as encountering multiple languages in a single text.
    code_switch_counts = []
    for sub in submissions_data:
        text = sub["text"]
        # Split into sentences (naive)
        sentences = nltk.sent_tokenize(text)
        languages = set()
        for sent in sentences:
            lang = detect_language(sent)
            languages.add(lang)
        # If more than 1 language is detected, we consider it code-switching
        if len(languages) > 1:
            code_switch_counts.append(1)
        else:
            code_switch_counts.append(0)

    total_posts = len(submissions_data)
    code_switch_ratio = sum(code_switch_counts) / total_posts
    print(f"\nCode-switching ratio (naive approach): {code_switch_ratio*100:.2f}%")

    # Suggestion for improvement:
    # 1) Use token-level detection.
    # 2) Use a more specialized Arabic-dialect detection library or a custom model.
    # 3) Handle transliterated Arabic carefully.

    print("\nAll analyses complete!")
