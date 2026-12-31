#!/bin/bash
cd ~/amazon_ml_challenge
source venv/bin/activate
export CUDA_VISIBLE_DEVICES=1

echo "1. Running GPU Predictions..."
python3 code/business_entity_resolution/src/predict.py

echo "2. Validating Output..."
python3 utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test

echo "3. Creating Submission Zip..."
zip -r raghvendra_submission.zip output/matching_results.tsv output/candidate_pairs.tsv code/business_entity_resolution/src README.md requirements.txt Documentation_template.md
echo "Zip package created successfully! You can download raghvendra_submission.zip"
