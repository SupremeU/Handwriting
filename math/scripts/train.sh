#!/bin/bash

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}

NPROC_PER_NODE=${NPROC_PER_NODE:-3}
MASTER_PORT=${MASTER_PORT:-29399}

cd "$(dirname "$0")/.."

exec torchrun \
    --nproc_per_node="$NPROC_PER_NODE" \
    --master_port="$MASTER_PORT" \
    train.py "$@"
