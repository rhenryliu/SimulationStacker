#! /bin/bash -l

# Interactive-QOS runner for the mass-weighted galaxy samples
# (make_ck_spectra.py with round3a.weightings; predictions in
# docs/cross_corr/predictions/2026-11-21_mstar_weighted.md). TNG300-1 at
# z ~ 0.5 runs first as the smoke test; the FLAMINGO runs and z ~ 0.26/0.30
# follow only if it succeeds. Writes data/cross_corr_C/mstar_weighted/.
# Launched from the scripts/ directory via:
#   salloc -q interactive -C cpu -N 1 -t 1:45:00 -A desi bash cross_corr/runINT_mstar_weighted.sh
# Do NOT wrap this in an outer srun: the runner creates its own job steps.

cd /global/u2/r/rhliu/projects/SimulationStacker/scripts || exit 1

source /global/common/software/desi/users/adematti/cosmodesi_environment.sh dr1
source ~/myenvs/cosmodesi_dr1/bin/activate
which python

export OMP_NUM_THREADS=128
export NUMBA_NUM_THREADS=128
export NUMEXPR_MAX_THREADS=128

run() {
  echo "########## make_ck_spectra.py $* ##########"
  srun -n 1 -c 256 --cpu-bind=cores python -u cross_corr/make_ck_spectra.py "$@"
}

run -p configs/cross_corr/mstar_weighted_z05.yaml --sim TNG300-1 \
  || { echo "smoke test (TNG300-1, z ~ 0.5) failed"; exit 1; }
run -p configs/cross_corr/mstar_weighted_z05.yaml --sim L1_m9 || exit 1
run -p configs/cross_corr/mstar_weighted_z026.yaml
rc=$?
echo "########## EXIT CODE: $rc ##########"
exit $rc
