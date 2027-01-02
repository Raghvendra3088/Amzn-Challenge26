import pandas as pd
import numpy as np
import os
import pickle
from rapidfuzz import fuzz
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import fbeta_score
from tqdm import tqdm

def compute_features(s1_data, cand_data):
    name1, name2 = str(s1_data['name']), str(cand_data['name'])
    addr1, addr2 = str(s1_data['addr']), str(cand_data['addr'])
    country1, country2 = str(s1_data.get('country', '')), str(cand_data.get('country', ''))
    
    country_match = 1 if country1 == country2 and country1 != '' else 0
    
    return [
        fuzz.token_sort_ratio(name1, name2),
        fuzz.token_set_ratio(name1, name2),
        fuzz.partial_ratio(name1, name2),
        fuzz.ratio(name1, name2), # name_levenshtein
        fuzz.token_sort_ratio(addr1, addr2),
        fuzz.partial_ratio(addr1, addr2),
        fuzz.ratio(addr1, addr2), # addr_levenshtein
        country_match
    ]

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    data_dir = os.path.join(base_dir, 'dataset', 'train')
    out_dir = os.path.join(base_dir, 'output')
    model_dir = os.path.join(base_dir, 'models')
    os.makedirs(model_dir, exist_ok=True)
    
    print("Loading datasets...")
    df_s1 = pd.read_csv(os.path.join(data_dir, 'cleaned_train_source1.tsv'), sep='\t', low_memory=False)
    df_s2 = pd.read_csv(os.path.join(data_dir, 'cleaned_train_source2.tsv'), sep='\t', low_memory=False)
    df_s3 = pd.read_csv(os.path.join(data_dir, 'cleaned_train_source3.tsv'), sep='\t', low_memory=False)
    gt = pd.read_csv(os.path.join(data_dir, 'train_ground_truth.tsv'), sep='\t')
    candidates = pd.read_csv(os.path.join(out_dir, 'candidate_pairs.tsv'), sep='\t')
    
    df_target = pd.concat([df_s2, df_s3], ignore_index=True)
    
    print("Building dictionaries for fast lookup...")
    s1_dict = df_s1.set_index('entity_id')[['business_name', 'business_address', 'country']].rename(
        columns={'business_name': 'name', 'business_address': 'addr'}
    ).to_dict('index')
    
    target_dict = df_target.set_index('entity_id')[['business_name', 'business_address', 'country']].rename(
        columns={'business_name': 'name', 'business_address': 'addr'}
    ).to_dict('index')
    
    # Create ground truth pairs
    gt = gt.dropna(subset=['matched_entity_ids'])
    gt_pairs = set()
    for _, row in gt.iterrows():
        s1 = row['source1_entity_id']
        matches = str(row['matched_entity_ids']).split(',')
        for m in matches:
            gt_pairs.add((s1, m.strip()))
            
    print("Labeling candidates and computing features...")
    labels = []
    features = []
    
    # Process sequentially with tqdm
    for _, row in tqdm(candidates.iterrows(), total=len(candidates)):
        s1_id = row['source1_entity_id']
        cand_id = row['candidate_entity_id']
        
        is_match = 1 if (s1_id, cand_id) in gt_pairs else 0
        labels.append(is_match)
        
        s1_data = s1_dict.get(s1_id, {'name': '', 'addr': '', 'country': ''})
        cand_data = target_dict.get(cand_id, {'name': '', 'addr': '', 'country': ''})
        
        features.append(compute_features(s1_data, cand_data))
        
    X = np.array(features)
    y = np.array(labels)
    
    pos_count = np.sum(y)
    neg_count = len(y) - pos_count
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
    print(f"Class distribution - Positives: {pos_count}, Negatives: {neg_count}")
    print(f"Positive vs Negative ratio: 1 : {scale_pos_weight:.2f}")
    
    # Train test split (20% validation)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training XGBoost Classifier on GPU...")
    model = XGBClassifier(
        n_estimators=500, 
        max_depth=6, 
        learning_rate=0.05, 
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        tree_method='hist',
        device='cuda',
        eval_metric='logloss',
        early_stopping_rounds=20
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=True)
    
    print("Finding optimal threshold for F0.5 score...")
    y_probs = model.predict_proba(X_val)[:, 1]
    best_thresh = 0.5
    best_f05 = 0
    
    for thresh in np.arange(0.3, 0.85, 0.05):
        y_pred = (y_probs >= thresh).astype(int)
        score = fbeta_score(y_val, y_pred, beta=0.5, zero_division=0)
        print(f"Threshold {thresh:.2f}: F0.5 = {score:.4f}")
        if score > best_f05:
            best_f05 = score
            best_thresh = thresh
            
    print(f"\nBest Threshold: {best_thresh:.2f}")
    print(f"Best Validation F0.5 Score: {best_f05:.4f}")
    
    # Save the model
    model_path = os.path.join(model_dir, 'xgb_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({'model': model, 'threshold': best_thresh}, f)
    print(f"Model saved successfully to {model_path}")
    
    with open(os.path.join(model_dir, 'best_threshold.txt'), 'w') as f:
        f.write(str(best_thresh))
    print("Best threshold saved.")

if __name__ == "__main__":
    main()
