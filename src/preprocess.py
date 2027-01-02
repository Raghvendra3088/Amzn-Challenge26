import pandas as pd
import re
import os

def clean_name(text):
    if pd.isna(text): return ""
    text = str(text).lower()
    # Remove punctuation
    text = re.sub(r'[^\w\s]', ' ', text)
    # Normalize suffixes
    text = re.sub(r'\b(corporation)\b', 'corp', text)
    text = re.sub(r'\b(limited)\b', 'ltd', text)
    text = re.sub(r'\b(private)\b', 'pvt', text)
    text = re.sub(r'\b(company)\b', 'co', text)
    text = re.sub(r'\b(incorporated)\b', 'inc', text)
    # Extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def clean_address(text):
    if pd.isna(text): return ""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    # Normalize address abbreviations
    text = re.sub(r'\b(road)\b', 'rd', text)
    text = re.sub(r'\b(street)\b', 'st', text)
    text = re.sub(r'\b(avenue)\b', 'ave', text)
    text = re.sub(r'\b(boulevard)\b', 'blvd', text)
    text = re.sub(r'\b(drive)\b', 'dr', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='Process test data')
    args = parser.parse_args()
    
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    mode = 'test' if args.test else 'train'
    data_dir = os.path.join(base_dir, 'dataset', mode)
    
    files_to_process = [f'{mode}_source1.tsv', f'{mode}_source2.tsv', f'{mode}_source3.tsv']
    
    for filename in files_to_process:
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"File not found: {filepath}")
            continue
            
        print(f"Processing {filename}...")
        df = pd.read_csv(filepath, sep='\t', low_memory=False)
        
        # Apply cleaning
        df['business_name'] = df['business_name'].apply(clean_name)
        df['business_address'] = df['business_address'].apply(clean_address)
        
        # Save cleaned version
        out_filepath = os.path.join(data_dir, f"cleaned_{filename}")
        df.to_csv(out_filepath, sep='\t', index=False)
        print(f"Saved to {out_filepath}")

if __name__ == "__main__":
    main()
