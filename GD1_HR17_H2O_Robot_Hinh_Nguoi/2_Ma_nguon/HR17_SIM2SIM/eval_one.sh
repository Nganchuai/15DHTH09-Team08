#!/bin/bash
# Dung: bash HR17_SIM2SIM/eval_one.sh <motion_pkl> <checkpoint> <tag> [cac override +hr17.* khac]
source ~/miniconda3/etc/profile.d/conda.sh; conda activate omnih2o
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
cd "$(dirname "$0")/.."
MOTION=$1; CK=$2; TAG=$3; shift 3
mkdir -p HR17_SIM2SIM/logs
python legged_gym/legged_gym/scripts/evaluate_hr17_full.py \
    motion.motion_file=$PWD/$MOTION load_run=26_11_16_17-27-39_ checkpoint=$CK \
    +hr17.tag=$TAG "$@" > HR17_SIM2SIM/logs/$TAG.log 2>&1
grep "\[HR17\]" HR17_SIM2SIM/logs/$TAG.log || tail -30 HR17_SIM2SIM/logs/$TAG.log
