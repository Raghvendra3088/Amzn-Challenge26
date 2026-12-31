import pandas as pd
import os

base_dir = "amazon_ml_challenge"
out_dir = os.path.join(base_dir, "output")
data_dir = os.path.join(base_dir, "dataset", "train")

cand_path = os.path.join(out_dir, "candidate_pairs.tsv")
cands = pd.read_csv(cand_path, sep='\t')
print("--- First 5 rows of candidate_pairs.tsv ---")
print(cands.head(5))

gt_path = os.path.join(data_dir, "train_ground_truth.tsv")
gt = pd.read_csv(gt_path, sep='\t')
gt = gt.dropna(subset=['matched_entity_ids'])

# Get GT pairs only for the S1 ids that are in the sample (to be fair to the sample)
sample_s1_ids = set(cands['source1_entity_id'].unique())
gt_pairs = set()
for _, row in gt.iterrows():
    s1 = row['source1_entity_id']
    if s1 in sample_s1_ids:
        matches = str(row['matched_entity_ids']).split(',')
        for m in matches:
            gt_pairs.add((s1, m.strip()))

cand_pairs = set(zip(cands['source1_entity_id'], cands['candidate_entity_id']))

if len(gt_pairs) > 0:
    intersection = gt_pairs.intersection(cand_pairs)
    recall = len(intersection) / len(gt_pairs)
    print(f"\n--- Recall Metrics ---")
    print(f"Total GT Pairs (for sampled S1s): {len(gt_pairs)}")
    print(f"Matched Pairs: {len(intersection)}")
    print(f"Recall: {recall:.4f} ({recall*100:.2f}%)")
else:
    print("No ground truth pairs found for these sampled S1s.")

