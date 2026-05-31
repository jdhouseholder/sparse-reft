#!/bin/bash
set -e

METHODS="frozen small_reft full_ft reft l0_reft"
PARETO_LAMBDAS="1.0 1.5 2.0 3.0 3.5"

echo "=== Phase 1: Seed 11711, all methods ==="
for method in $METHODS; do
    echo "--- Sonnet: $method (seed 11711) ---"
    python sonnet_generation.py --use_gpu --seed 11711 --method $method
done

echo "=== Phase 2: Pareto sweep ==="
for lam in $PARETO_LAMBDAS; do
    echo "--- Sonnet Pareto: lambda=$lam ---"
    python sonnet_generation.py --use_gpu --seed 11711 --method l0_reft --l0_lambda $lam
done

echo "=== Phase 3: Seeds 11712, 11713 ==="
for seed in 11712 11713; do
    for method in $METHODS; do
        echo "--- Sonnet: $method (seed $seed) ---"
        python sonnet_generation.py --use_gpu --seed $seed --method $method
    done
done

echo "=== Sonnet experiments complete ==="
