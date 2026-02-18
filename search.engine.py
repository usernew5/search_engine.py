#-------------------------------------------------------------
# AUTHOR: Parth Gajjar
# FILENAME: search_engine.py
# SPECIFICATION: build binary unigram+bigram vectors and score docs
# FOR: CS 5180- Assignment #1
# TIME SPENT: 1d
#-----------------------------------------------------------*/
# ---------------------------------------------------------
# Importing some Python libraries
# ---------------------------------------------------------
import csv
import re
from sklearn.feature_extraction.text import CountVectorizer
from nltk.stem import PorterStemmer

documents = []

# ---------------------------------------------------------
# Reading the data in a csv file
# ---------------------------------------------------------
with open('collection.csv', 'r', newline='', encoding='utf-8') as csvfile:
    reader = csv.reader(csvfile)
    for i, row in enumerate(reader):
        if i > 0:  # skipping the header
            documents.append(row[0])

# ---------------------------------------------------------
# Print original documents
# ---------------------------------------------------------
print("Original documents:")
for i, d in enumerate(documents, start=1):
    print(f"Doc{i}: {d}")
print()

# ---------------------------------------------------------
# Instantiate CountVectorizer informing 'word' as the analyzer, Porter stemmer as
# the tokenizer, stop_words as the identified stop words,
# unigrams and bigrams as the ngram_range, and binary representation as the
# weighting scheme
# ---------------------------------------------------------
stemmer = PorterStemmer()
# Define stop words: common pronouns, conjunctions, and articles
stop_words = {
    'i', 'me', 'my', 'mine', 'you', 'your', 'yours', 'he', 'him', 'his',
    'she', 'her', 'hers', 'we', 'us', 'our', 'they', 'them', 'their',
    'theirs', 'a', 'an', 'the', 'and', 'or', 'but', 'if', 'while', 'for',
    'in', 'on', 'at', 'by', 'with', 'to', 'of'
}
def stem_tokenizer(text):
    # lowercase and extract word tokens
    tokens = re.findall(r"\b\w+\b", text.lower())
    # remove stop words and stem
    return [stemmer.stem(t) for t in tokens if t not in stop_words]

vectorizer = CountVectorizer(analyzer='word',
                             tokenizer=stem_tokenizer,
                             ngram_range=(1, 2),
                             binary=True)

# ---------------------------------------------------------
# Fit the vectorizer to the documents and encode them
# ---------------------------------------------------------
vectorizer.fit(documents)
document_matrix = vectorizer.transform(documents)

# ---------------------------------------------------------
# Inspect vocabulary
# ---------------------------------------------------------
print("Vocabulary:", vectorizer.get_feature_names_out().tolist())
print()

# ---------------------------------------------------------
# Fit the vectorizer to the query and encode it
# ---------------------------------------------------------
query = "i love dogs"
query_vector = vectorizer.transform([query])

# ---------------------------------------------------------
# Convert matrices to plain Python lists
# ---------------------------------------------------------
doc_vectors = document_matrix.toarray().tolist()
query_vector = query_vector.toarray().tolist()[0]

# ---------------------------------------------------------
# Compute dot product
# ---------------------------------------------------------
scores = []
for idx, dv in enumerate(doc_vectors, start=1):
    # dot product between binary vectors
    score = sum(q * d for q, d in zip(query_vector, dv))
    scores.append((f"Doc{idx}", score))
# Print scores
print("Scores:")
for doc, sc in scores:
    print(f"{doc}: {sc}")
print()

# ---------------------------------------------------------
# Sort documents by score (descending)
# ---------------------------------------------------------
ranking = sorted(scores, key=lambda x: x[1], reverse=True)
print("Ranking (highest to lowest):")
for rank, (doc, sc) in enumerate(ranking, start=1):
    print(f"{rank}. {doc} (score={sc})")