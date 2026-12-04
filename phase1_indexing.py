
import os
import re
import json
import fitz
import nltk
import chromadb
import numpy as np
import pandas as pd
import joblib

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz


# =====================================================
# 1. CONFIGURATION
# =====================================================

PDF_PATH = PDF_PATH = "C:/Users/darsh/OneDrive/Desktop/indian constitution 2026/indian_constitution_rag/indian_constitution.pdf"
OUTPUT_DIR = "output"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# 2. DOWNLOAD NLTK RESOURCES
# =====================================================

nltk_resources = [
    "punkt_tab",
    "stopwords",
    "wordnet",
    "omw-1.4",
    "averaged_perceptron_tagger_eng"
]

for resource in nltk_resources:
    nltk.download(resource, quiet=True)


# =====================================================
# 3. INITIALIZE NLP TOOLS
# =====================================================

stop_words = set(stopwords.words("english"))

# Preserve legally meaningful words and phrases.
protected_words = {
    "not", "no", "nor", "unless", "without",
    "except", "only", "subject", "provided",
    "notwithstanding", "shall", "may", "must"
}

stop_words = stop_words - protected_words

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


# Convert POS tags into WordNet POS tags
def get_wordnet_pos(tag):

    if tag.startswith("J"):
        return "a"

    elif tag.startswith("V"):
        return "v"

    elif tag.startswith("N"):
        return "n"

    elif tag.startswith("R"):
        return "r"

    return "n"


# =====================================================
# 4. PDF TEXT EXTRACTION
# =====================================================

print("\nSTEP 1: Extracting PDF text...")

if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(
        f"PDF not found: {PDF_PATH}"
    )

pdf = fitz.open(PDF_PATH)

all_pages = []
page_statistics = []

for page_number, page in enumerate(pdf, start=1):

    text = page.get_text("text")

    # Fix words split across lines by hyphenation
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    # Remove unwanted control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    word_count = len(
        re.findall(r"\b[\w'-]+\b", text)
    )

    all_pages.append({
        "page": page_number,
        "text": text
    })

    page_statistics.append({
        "page": page_number,
        "word_count": word_count,
        "character_count": len(text)
    })

    print(
        f"Extracted page {page_number}/{len(pdf)}"
    )


# Save extracted text
with open(
    os.path.join(OUTPUT_DIR, "extracted_text.txt"),
    "w",
    encoding="utf-8"
) as file:

    for page in all_pages:
        file.write(
            f"\n\n--- PAGE {page['page']} ---\n\n"
        )
        file.write(page["text"])


# Save page statistics
stats_df = pd.DataFrame(page_statistics)

stats_df.to_csv(
    os.path.join(OUTPUT_DIR, "page_statistics.csv"),
    index=False
)

total_words = stats_df["word_count"].sum()

print("\nPDF EXTRACTION COMPLETED")
print("Total pages:", len(pdf))
print("Total words:", total_words)


# =====================================================
# 5. TEXT TOKENIZATION
# =====================================================

print("\nSTEP 2: Tokenization...")

def tokenize_text(text):

    tokens = word_tokenize(text.lower())

    # Keep alphabetic words
    tokens = [
        token for token in tokens
        if re.search(r"[a-z]", token)
    ]

    return tokens


# =====================================================
# 6. STOP WORD REMOVAL
# =====================================================

print("\nSTEP 3: Stop-word removal...")

def remove_stopwords(tokens):

    return [
        token for token in tokens
        if token not in stop_words
    ]


# =====================================================
# 7. STEMMING
# =====================================================

print("\nSTEP 4: Stemming...")

def perform_stemming(tokens):

    return [
        stemmer.stem(token)
        for token in tokens
    ]


# =====================================================
# 8. LEMMATIZATION
# =====================================================

print("\nSTEP 5: Lemmatization...")

def perform_lemmatization(tokens):

    tagged_words = pos_tag(tokens)

    lemmas = []

    for word, tag in tagged_words:

        wordnet_pos = get_wordnet_pos(tag)

        lemma = lemmatizer.lemmatize(
            word,
            wordnet_pos
        )

        lemmas.append(lemma)

    return lemmas


# =====================================================
# 9. CHUNKING
# =====================================================

print("\nSTEP 6: Creating text chunks...")

from langchain_core.documents import Document

documents = []

for page in all_pages:

    if not page["text"]:
        continue

    documents.append(
        Document(
            page_content=page["text"],
            metadata={
                "page": page["page"],
                "source": os.path.basename(PDF_PATH)
            }
        )
    )


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    add_start_index=True
)

chunks = text_splitter.split_documents(documents)

print("Total chunks generated:", len(chunks))


# =====================================================
# 10. PREPROCESS EACH CHUNK
# =====================================================

print("\nSTEP 7: Applying NLP preprocessing...")

processed_chunks = []

for index, chunk in enumerate(chunks):

    original_text = chunk.page_content

    # Tokenization
    tokens = tokenize_text(original_text)

    # Stop-word removal
    filtered_tokens = remove_stopwords(tokens)

    # Stemming
    stemmed_tokens = perform_stemming(
        filtered_tokens
    )

    # Lemmatization
    lemmatized_tokens = perform_lemmatization(
        filtered_tokens
    )

    processed_chunks.append({

        "chunk_id": index,

        # Preserve original text for RAG
        "original_text": original_text,

        # Different NLP representations
        "tokens": tokens,

        "filtered_tokens": filtered_tokens,

        "stemmed_tokens": stemmed_tokens,

        "lemmatized_tokens": lemmatized_tokens,

        "processed_text": " ".join(
            lemmatized_tokens
        ),

        "stemmed_text": " ".join(
            stemmed_tokens
        ),

        "page": chunk.metadata["page"],

        "start_index": chunk.metadata.get(
            "start_index", 0
        ),

        "source": chunk.metadata["source"]

    })


# =====================================================
# 11. KEYWORD EXTRACTION USING TF-IDF
# =====================================================

print("\nSTEP 8: Extracting keywords using TF-IDF...")

processed_documents = [
    item["processed_text"]
    for item in processed_chunks
]

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=50000,
    min_df=1,
    sublinear_tf=True,
    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z'-]+\b"
)

tfidf_matrix = vectorizer.fit_transform(
    processed_documents
)

feature_names = vectorizer.get_feature_names_out()


# Extract top keywords for each chunk
def extract_keywords(row, top_n=12):

    scores = row.toarray().flatten()

    top_indices = scores.argsort()[-top_n:][::-1]

    keywords = []

    for idx in top_indices:

        if scores[idx] > 0:

            keywords.append({
                "keyword": feature_names[idx],
                "score": round(
                    float(scores[idx]), 4
                )
            })

    return keywords


for index, item in enumerate(processed_chunks):

    item["keywords"] = extract_keywords(
        tfidf_matrix[index]
    )


# Save TF-IDF representation
save_npz(
    os.path.join(OUTPUT_DIR, "tfidf_matrix.npz"),
    tfidf_matrix
)

joblib.dump(
    vectorizer,
    os.path.join(OUTPUT_DIR, "tfidf_vectorizer.pkl")
)


# =====================================================
# 12. SAVE CHUNK INFORMATION
# =====================================================

print("\nSTEP 9: Saving processed chunks...")

chunks_path = os.path.join(
    OUTPUT_DIR,
    "chunks.jsonl"
)

with open(
    chunks_path,
    "w",
    encoding="utf-8"
) as file:

    for item in processed_chunks:

        file.write(
            json.dumps(item, ensure_ascii=False)
            + "\n"
        )


# =====================================================
# 13. GENERATE SEMANTIC EMBEDDINGS
# =====================================================

print("\nSTEP 10: Generating embeddings...")

embedding_model = DefaultEmbeddingFunction()

original_chunks = [
    item["original_text"]
    for item in processed_chunks
]

embed_batches = []
for start in range(0, len(original_chunks), 32):
    batch_texts = original_chunks[start:start + 32]
    embed_batches.append(np.array(embedding_model(batch_texts)))

embeddings = np.vstack(embed_batches)

print("Embedding shape:", embeddings.shape)


# =====================================================
# 14. CREATE CHROMADB VECTOR INDEX
# =====================================================

print("\nSTEP 11: Creating ChromaDB index...")

chroma_client = chromadb.PersistentClient(
    path=os.path.join(OUTPUT_DIR, "chroma_db")
)

collection_name = "indian_constitution"

# Rebuild collection when rerunning this pipeline
try:
    chroma_client.delete_collection(
        collection_name
    )
except Exception:
    pass

collection = chroma_client.create_collection(
    name=collection_name,
    metadata={
        "description": "Indian Constitution PDF index",
        "embedding_model": EMBEDDING_MODEL
    }
)


# Store data in batches
batch_size = 128

for start in range(
    0, len(processed_chunks), batch_size
):

    end = min(
        start + batch_size,
        len(processed_chunks)
    )

    batch = processed_chunks[start:end]

    batch_embeddings = embeddings[start:end]

    collection.add(

        ids=[
            str(item["chunk_id"])
            for item in batch
        ],

        documents=[
            item["original_text"]
            for item in batch
        ],

        embeddings=batch_embeddings.tolist(),

        metadatas=[

            {
                "page": int(item["page"]),

                "start_index": int(
                    item["start_index"]
                ),

                "source": item["source"],

                "keywords": ", ".join([
                    keyword["keyword"]
                    for keyword in item["keywords"]
                ]),

                "processed_text": item["processed_text"]

            }

            for item in batch
        ]
    )

    print(
        f"Indexed chunks: {end}/{len(processed_chunks)}"
    )


# =====================================================
# 15. SAVE INDEXING SUMMARY
# =====================================================

summary = {

    "document": PDF_PATH,

    "total_pages": len(pdf),

    "total_words": int(total_words),

    "total_chunks": len(processed_chunks),

    "chunk_size": CHUNK_SIZE,

    "chunk_overlap": CHUNK_OVERLAP,

    "embedding_model": EMBEDDING_MODEL,

    "embedding_dimensions": int(
        embeddings.shape[1]
    ),

    "total_vocabulary_terms": len(feature_names),

    "vector_database": "ChromaDB",

    "collection_name": collection_name

}

with open(
    os.path.join(OUTPUT_DIR, "manifest.json"),
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# =====================================================
# 16. FINAL REPORT
# =====================================================

print("\n" + "=" * 50)
print("PHASE 1 COMPLETED SUCCESSFULLY")
print("=" * 50)

print("PDF pages:", len(pdf))
print("Total words:", total_words)
print("Total chunks:", len(processed_chunks))
print("TF-IDF vocabulary:", len(feature_names))
print("Embedding dimensions:", embeddings.shape[1])
print("ChromaDB records:", collection.count())

print("\nOutput folder:", OUTPUT_DIR)

print("\nGenerated files:")

for filename in os.listdir(OUTPUT_DIR):

    print("-", filename)

print("\nPDF DATA PREPARATION AND INDEXING COMPLETED!")
