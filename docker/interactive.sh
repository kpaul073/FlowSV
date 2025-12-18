#!/bin/bash
docker run --runtime=nvidia --gpus all --shm-size=1g --ulimit memlock=-1 --ulimit stack=67108864 -it --rm --ipc=host -v $PWD:/workspace/Diff-SV/ -v /home/kkh/Diff-SV/results:/results -v /data1/KKH:/data diff_sv
