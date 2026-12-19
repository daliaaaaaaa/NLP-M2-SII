import pandas as pd

# Read the CSV file
csv_file = r"D:\NLP\TP2\Vol16\merged_trigrams.csv"
df = pd.read_csv(csv_file)

# Sort by Probability in descending order and get top 5
top_5 = df.nlargest(5, 'Frequency')[['Trigram', 'Frequency']]
# Display results
print("\n" + "="*60)