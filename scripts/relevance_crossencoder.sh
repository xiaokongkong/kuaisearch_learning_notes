#!/bin/bash
export PYTHONPATH=.:$PYTHONPATH

python relevance/crossencoder/train.py relevance/crossencoder/config.json
