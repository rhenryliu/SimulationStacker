#! /bin/bash -l
# Interactive-QOS runner for the v2 filter (DSigma_lensing) products of the
# cross-correlation programme: the calibration factor C with jackknife errors
# at the four redshift slices (make_calibration_factor.py), and the spectra,
# the exact window/mediation split and the weighted samples at z ~ 0.5 and
# z ~ 0.26/0.30 (make_ck_spectra.py).  Configs: configs/cross_corr/dsigma_lensing/.
#
# All projected fields are cached, so this is FFT work only.  The v1 runs it
# mirrors took about 30 minutes (runINT_calibration.sh, two slices) and 36
# minutes (runINT_mstar_weighted.sh, job 61760874, 124 GB peak).
#
# Stages: 'smoke' runs both scripts on TNG300-1 at z ~ 0.5 only; 'rest' runs
# everything else; no argument runs both in that order.
#
# Launched from the scripts/ directory via:
#   salloc -q interactive -C cpu -N 1 -t 2:00:00 -A desi bash cross_corr/runINT_dsigma_lensing.sh
cd /global/u2/r/rhliu/projects/SimulationStacker/scripts || exit 1
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh dr1
source ~/myenvs/cosmodesi_dr1/bin/activate
which python

export OMP_NUM_THREADS=128
export NUMBA_NUM_THREADS=128
export NUMEXPR_MAX_THREADS=128

stage=${1:-all}
cfg=configs/cross_corr/dsigma_lensing
status=0

run() {
  echo "########## $* ##########"
  srun -n 1 -c 256 --cpu-bind=cores python -u "$@"
}

if [ "$stage" = smoke ] || [ "$stage" = all ]; then
  run cross_corr/make_calibration_factor.py -p $cfg/z05.yaml --sim TNG300-1 \
    || { echo "smoke test (calibration, TNG300-1, z ~ 0.5) failed"; exit 1; }
  run cross_corr/make_ck_spectra.py -p $cfg/z05.yaml --sim TNG300-1 \
    || { echo "smoke test (spectra, TNG300-1, z ~ 0.5) failed"; exit 1; }
fi

if [ "$stage" = rest ] || [ "$stage" = all ]; then
  run cross_corr/make_calibration_factor.py -p $cfg/z05.yaml --sim L1_m9 || status=1
  run cross_corr/make_calibration_factor.py -p $cfg/z026.yaml || status=1
  run cross_corr/make_calibration_factor.py -p $cfg/z075.yaml || status=1
  run cross_corr/make_calibration_factor.py -p $cfg/z10.yaml || status=1
  run cross_corr/make_ck_spectra.py -p $cfg/z05.yaml --sim L1_m9 || status=1
  run cross_corr/make_ck_spectra.py -p $cfg/z026.yaml || status=1
fi

echo "########## EXIT CODE: $status ##########"
exit $status
