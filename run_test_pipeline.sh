#!/bin/bash
set -e

cd ~/amazon_ml_challenge
source venv/bin/activate

echo '[1/4] Running Preprocess on Test Data...'
python3 code/business_entity_resolution/src/preprocess.py --test

echo '[2/4] Running GPU Blocking on Test Data...'
CUDA_VISIBLE_DEVICES=1 python3 code/business_entity_resolution/src/blocking.py --test

echo '[3/4] Running GPU Predictions...'
python3 code/business_entity_resolution/src/predict.py

echo '[4/4] Validating Submission...'
python3 utils/validate_submission.py --matching output/matching_results.tsv --candidate output/test_candidate_pairs.tsv --test-dir dataset/test

echo 'Creating Submission Archive...'
cd output && zip -r submission.zip matching_results.tsv test_candidate_pairs.tsv
echo 'Done! Your submission is ready in output/submission.zip'
