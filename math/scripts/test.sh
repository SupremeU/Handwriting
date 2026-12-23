#!/bin/bash

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

NPROC_PER_NODE=${NPROC_PER_NODE:-2}

torchrun \
    --nproc_per_node=$NPROC_PER_NODE \
    --master_port=29598 \
    test.py "$@" 2>&1

