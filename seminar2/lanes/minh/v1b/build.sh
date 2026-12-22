#!/bin/zsh
# usage: zsh build.sh OUTDIR OWNER   (OUTDIR outside the repo)
set -e
here=${0:a:h}; demo=$here/../../../demo; mkdir -p $1
a=$(base64 < $demo/infer.py | tr -d '\n'); b=$(base64 < $demo/verify.py | tr -d '\n')
A=$a B=$b perl -pe 's/"\@\@FILES\@\@"/{"infer.py": "$ENV{A}", "verify.py": "$ENV{B}"}/' $here/kernel_main.py > $1/kernel.py
print -r -- "{\"id\":\"$2/bm-v1b-central\",\"title\":\"bm-v1b-central\",\"code_file\":\"kernel.py\",\"language\":\"python\",\"kernel_type\":\"script\",\"is_private\":true,\"enable_gpu\":false,\"enable_internet\":true,\"dataset_sources\":[],\"competition_sources\":[],\"kernel_sources\":[]}" > $1/kernel-metadata.json
