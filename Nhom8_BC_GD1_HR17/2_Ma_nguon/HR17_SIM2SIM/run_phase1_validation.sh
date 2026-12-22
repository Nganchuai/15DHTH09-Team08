#!/bin/bash
# Pha 1: danh gia DAY DU 4 motion Validation cho moi checkpoint (khong ngau nhien hoa).
cd "$(dirname "$0")/.."
for CK in 100 200 300 400 500 600 700 800 900 1000; do
  bash HR17_SIM2SIM/eval_one.sh HR17_DATA_SPLIT/validation.pkl $CK val_ck$CK
done
