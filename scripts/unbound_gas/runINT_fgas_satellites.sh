#! /bin/bash -l
# Unbound gas paper (2026-12-01): Fig. 7 (z = 0.5) and its Appendix A version (z ~ 0.26),
# f_gas of the SHAM samples, centrals only and the whole sample (make_fgas_satellites.py).
# 8 simulations x 2 maps per redshift, stacked galaxy by galaxy and cached under
# /pscratch/sd/r/rhliu/projects/unbound_satellites/stacks_v2/. The talk version of 2026-11-11
# (six simulations, both maps) took 2 min on one node with 18 processes (job 61152435).
# Launched from the scripts/ directory via:
#   setsid nohup salloc -q interactive -C cpu -N 1 -t 01:00:00 -A desi -J fgas_sat bash unbound_gas/runINT_fgas_satellites.sh > <log> 2>&1 &
cd /global/u2/r/rhliu/projects/SimulationStacker/scripts || exit 1
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh dr1
source ~/myenvs/cosmodesi_dr1/bin/activate
which python
export OMP_NUM_THREADS=16 NUMBA_NUM_THREADS=16 NUMEXPR_MAX_THREADS=16
CFG=configs/unbound_gas/dsigma_lensing
srun --nodes=1 --ntasks=1 -c 256 --cpu-bind=cores python -u unbound_gas/make_fgas_satellites.py -p $CFG/fgas_satellites_z05.yaml --workers 16 &&
  srun --nodes=1 --ntasks=1 -c 256 --cpu-bind=cores python -u unbound_gas/make_fgas_satellites.py -p $CFG/fgas_satellites_z026.yaml --workers 16
