#!/bin/bash
set -e

METHODS="frozen small_reft full_ft reft l0_reft"
PARETO_LAMBDAS="0.1 0.2 0.5 1.0"

echo "=== Phase 1: Seed 11711, all methods ==="
for method in $METHODS; do
    echo "--- Paraphrase: $method (seed 11711) ---"
    python paraphrase_detection.py --use_gpu --seed 11711 --method $method
done

echo "=== Phase 2: Pareto sweep ==="
for lam in $PARETO_LAMBDAS; do
    echo "--- Paraphrase Pareto: lambda=$lam ---"
    python paraphrase_detection.py --use_gpu --seed 11711 --method l0_reft --l0_lambda $lam
done

echo "=== Phase 3: Seeds 11712, 11713 ==="
for seed in 11712 11713; do
    for method in $METHODS; do
        echo "--- Paraphrase: $method (seed $seed) ---"
        python paraphrase_detection.py --use_gpu --seed $seed --method $method
    done
done

echo "=== Paraphrase experiments complete ==="
