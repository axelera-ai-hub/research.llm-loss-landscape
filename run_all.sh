#!/bin/bash

model_names=(
    "google/gemma-3-270m"
    "google/gemma-3-270m-it"
    "google/gemma-3-1b-pt"
    "google/gemma-3-1b-it"
    "google/gemma-3-4b-pt"
    "google/gemma-3-4b-it"
    "google/gemma-3-12b-pt"
    "google/gemma-3-12b-it"
    "google/gemma-3-27b-pt"
    "google/gemma-3-27b-it"

    "google/gemma-4-E2B"
    "google/gemma-4-E2B-it"
    "google/gemma-4-E4B"
    "google/gemma-4-E4B-it"
    
    "meta-llama/Llama-3.2-1B"
    "meta-llama/Llama-3.2-1B-Instruct"
    "meta-llama/Llama-3.2-3B"
    "meta-llama/Llama-3.2-3B-Instruct"
)

for _n in ${model_names[@]}
do
    python experiment.py --model_name=$_n --workers_per_gpu=4
done
