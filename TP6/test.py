import csv
import os
from typing import Dict, List, Tuple


def load_weights_matrix(path: str) -> Tuple[List[int], Dict[str, Dict[int, float]]]:
	"""Load weights matrix CSV.

	Returns a tuple of (attribute_ids, class_weights) where:
	- attribute_ids: list of attribute indices from the first column
	- class_weights: mapping of class name -> {attribute_id: weight}
	"""
	class_weights: Dict[str, Dict[int, float]] = {}
	attribute_ids: List[int] = []

	with open(path, newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		# DictReader will include the first column under key '' (empty) or None depending on CSV
		# Inspect fieldnames to find the attribute column
		fieldnames = reader.fieldnames or []
		# The first fieldname should correspond to the attribute index column
		attr_field = fieldnames[0]

		# Initialize per-class dicts
		class_names = [fn for fn in fieldnames[1:]]
		for cls in class_names:
			class_weights[cls] = {}

		for row in reader:
			# Attribute ID may be empty string key depending on header; handle robustly
			raw_attr = row.get(attr_field)
			if raw_attr is None or raw_attr == "":
				continue
			attr_id = int(raw_attr)
			attribute_ids.append(attr_id)

			for cls in class_names:
				val_str = row.get(cls)
				if val_str is None or val_str == "":
					continue
				class_weights[cls][attr_id] = float(val_str)

	return attribute_ids, class_weights


def load_biases(path: str) -> Dict[str, float]:
	"""Load biases CSV mapping class -> bias value."""
	biases: Dict[str, float] = {}
	with open(path, newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		# Expect columns: '' (index/header row), 'Bias'
		# Row keys will be class names under the first column
		# We'll detect the first column name dynamically
		fieldnames = reader.fieldnames or []
		idx_field = fieldnames[0]
		bias_field = "Bias"

		for row in reader:
			cls = row.get(idx_field)
			val = row.get(bias_field)
			if cls is None or val is None or val == '':
				continue
			biases[cls] = float(val)
	return biases


def sort_items_desc(items: Dict[int, float]) -> List[Tuple[int, float]]:
	return sorted(items.items(), key=lambda x: x[1], reverse=True)


def main():
	base_dir = os.path.dirname(os.path.abspath(__file__))
	weights_path = os.path.join(base_dir, r"D:\NLP\TP6\logreg_weights_matrix.csv")
	bias_path = os.path.join(base_dir, r"D:\NLP\TP6\logreg_bias.csv")

	# Load data
	_, class_weights = load_weights_matrix(weights_path)
	biases = load_biases(bias_path)

	# Print sorted attributes for each class
	for cls in sorted(class_weights.keys()):
		sorted_attrs = sort_items_desc(class_weights[cls])
		parts = [f"{attr}:{val:.6f}" for attr, val in sorted_attrs]
		print(f"{cls} : " + ", ".join(parts)+"\n")

	# Print sorted biases (descending)
	sorted_biases = sorted(biases.items(), key=lambda x: x[1], reverse=True)
	bias_parts = [f"\n{cls}:{val:.6f}" for cls, val in sorted_biases]
	print("Bias (desc) : " + ", ".join(bias_parts))


if __name__ == "__main__":
	main()

