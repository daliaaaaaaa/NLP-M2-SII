import pandas as pd

# Read the CSV file
csv_file = r"D:\NLP\TP2\Vol16\merged_trigrams.csv"
df = pd.read_csv(csv_file)

# Sort by Probability in descending order and get top 5
top_5 = df.nlargest(5, 'Frequency')[['Trigram', 'Frequency']]
# Display results
print("\n" + "="*60)
print("TOP 5 HIGHEST PROBABILITY TRIGRAMS")
print("="*60)
for idx, (i, row) in enumerate(top_5.iterrows(), 1):
    print(f"{idx}. '{row['Trigram']}' - Frequency: {row['Frequency']}")
print("="*60 + "\n")
