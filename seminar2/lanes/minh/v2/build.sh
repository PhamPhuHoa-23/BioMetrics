#!/bin/zsh
# usage: zsh build.sh OUTDIR OWNER   (OUTDIR outside the repo)
set -e
here=${0:a:h}; demo=$here/../../../demo; mkdir -p $1
a=$(base64 < $demo/infer.py | tr -d '\n'); b=$(base64 < $demo/verify.py | tr -d '\n'); c=$(base64 < $here/../../../patches/apply_compat.py | tr -d "\n")
A=$a B=$b C=$c perl -pe 's/"\@\@FILES\@\@"/{"infer.py": "$ENV{A}", "verify.py": "$ENV{B}", "apply_compat.py": "$ENV{C}"}/' $here/kernel_main.py > $1/kernel.py
print -r -- "{\"id\":\"$2/bm-v2-chain\",\"title\":\"bm-v2-chain\",\"code_file\":\"kernel.py\",\"language\":\"python\",\"kernel_type\":\"script\",\"is_private\":true,\"enable_gpu\":false,\"enable_internet\":true,\"dataset_sources\":[\"$2/bm-demo-ckpt\"],\"competition_sources\":[],\"kernel_sources\":[]}" > $1/kernel-metadata.json
