#!/bin/bash
# Pha 2 (sau khi chon checkpoint bang Validation o pha 1):
#   (a) Test 1 lan; (b) quet tham so vat ly tren 9 motion held-out (Validation+Test);
#   (c) chuyen dong OOD.  Dung: bash HR17_SIM2SIM/run_phase2_sweep_ood.sh <checkpoint>
cd "$(dirname "$0")/.."
CK=${1:?checkpoint}
E="bash HR17_SIM2SIM/eval_one.sh"
H=HR17_SIM2SIM/heldout.pkl

$E HR17_DATA_SPLIT/test.pkl $CK test_ck$CK
$E $H $CK sweep_baseline
for v in 0.25 0.5 0.75 1.5 2.0; do $E $H $CK sweep_friction_$v +hr17.friction=$v; done
for v in 0.8 0.9 1.1 1.2;        do $E $H $CK sweep_mass_$v     +hr17.mass_scale=$v; done
for v in 0.7 0.85 1.15 1.3;      do $E $H $CK sweep_pd_$v       +hr17.pd_scale=$v; done
for v in 1 2 3;                  do $E $H $CK sweep_delay_$v    +hr17.delay=$v; done
$E $H $CK sweep_rfi_on +hr17.keep_rfi=true
$E HR17_SIM2SIM/ood.pkl $CK ood_ck$CK
