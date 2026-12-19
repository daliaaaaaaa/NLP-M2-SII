import pandas as pd
import numpy as np

# Load the word similarity matrix
print("Loading word similarity matrix...")
similarity_matrix = pd.read_csv(r"d:\NLP\TestFinal\AllinOne\word_similarities_matrix.csv", index_col=0)
print(f"Matrix loaded: {similarity_matrix.shape[0]} words")

# Get list of all words (vocabulary)
vocab = similarity_matrix.index.tolist()

def best_similar_words(word, top_n=10):
    """
    Display the top N most similar words to the given word.
    Similarity is calculated using dot product (already computed in the matrix).
    
    Parameters:
    - word: The target word
    - top_n: Number of most similar words to return (default: 10)
    """
    if word not in vocab:
        print(f"Word '{word}' not found in vocabulary")
        return None
    
    # Get similarity scores for the word
    similarities = similarity_matrix.loc[word]
    
    # Sort by similarity (descending) and get top N+1 (excluding the word itself)
    top_similar = similarities.sort_values(ascending=False)[1:top_n+1]
    
    print(f"\nTop {top_n} most similar words to '{word}':")
    print("-" * 50)
    for i, (similar_word, score) in enumerate(top_similar.items(), 1):
        print(f"{i:2d}. {similar_word:20s} - Similarity: {score:.4f}")
    
    return top_similar


def similarity(word1, word2):
    """
    Calculate similarity between two words using dot product.
    
    Parameters:
    - word1: First word
    - word2: Second word
    
    Returns:
    - Similarity score (float)
    """
    if word1 not in vocab:
        print(f"Word '{word1}' not found in vocabulary")
        return None
    
    if word2 not in vocab:
        print(f"Word '{word2}' not found in vocabulary")
        return None
    
    # Get similarity from the precomputed matrix
    sim_score = similarity_matrix.loc[word1, word2]
    
    print(f"\nSimilarity between '{word1}' and '{word2}': {sim_score:.4f}")
    
    return sim_score


# Main execution
if __name__ == "__main__":
    # Test words
    word1 = "tests"
    word2 = "swarm"
    
    print("\n" + "="*60)
    print(f"WORD SIMILARITY ANALYSIS")
    print("="*60)
    
    # Check if words exist in vocabulary
    print(f"\nChecking vocabulary...")
    if word1 in vocab:
        print(f"✓ '{word1}' found in vocabulary")
    else:
        print(f"✗ '{word1}' NOT found in vocabulary")
        # Try to find similar words
        similar = [w for w in vocab if word1.lower() in w.lower()][:5]
        if similar:
            print(f"  Similar words found: {similar}")
    
    if word2 in vocab:
        print(f"✓ '{word2}' found in vocabulary")
    else:
        print(f"✗ '{word2}' NOT found in vocabulary")
        # Try to find similar words
        similar = [w for w in vocab if word2.lower() in w.lower()][:5]
        if similar:
            print(f"  Similar words found: {similar}")
    
    # Execute similarity analysis
    print("\n" + "="*60)
    
    # 1. Best similar words for word1
    if word1 in vocab:
        best_similar_words(word1, top_n=10)
    
    # 2. Best similar words for word2
    if word2 in vocab:
        print("\n")
        best_similar_words(word2, top_n=10)
    
    # 3. Similarity between word1 and word2
    print("\n" + "="*60)
    if word1 in vocab and word2 in vocab:
        similarity(word1, word2)
    
    print("\n" + "="*60)
