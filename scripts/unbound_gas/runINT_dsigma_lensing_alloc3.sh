#! /bin/bash -l
# Unbound gas paper (2026-11-29), third allocation: the masked tSZ maps (xz,
# 0.5' pixels, 1.6' beam; 1, 2, 3 x R200m) around the host haloes of the SHAM
# galaxies fitted with the v2 filter (`DSigma_lensing`) to the current lensing
# v2.1 (runINT_dsigma_lensing_alloc2.sh), for Fig. 10. SIMBA-100 with its
# electron abundances corrected ('_eacorr' cube and maps, the cube built first).
# The maps around the earlier (lensing v1) fits were moved to
# products/2D/masked/lensfit_v1_sham_hosts/ (MANIFEST.txt there) before this run.
# Each FLAMINGO variant needs a whole node (a 3548^3 float32 cube is 179 GB plus
# a 45 GB mask); the earlier tau + tSZ build took 41 min for three variants on
# three nodes (job 59070382). The small boxes, SIMBA-100 and FLAMINGO L1_m9 and
# fgas-8sigma were built in an idle node of the second allocation (job 62284038,
# /pscratch/sd/r/rhliu/claude_jobs/unbound_v2filter/extra_tsz_alloc2.sh); this one
# builds the other three FLAMINGO variants, one per node. Fig. 10 itself is a
# separate one-node allocation (runINT_dsigma_lensing_fig10.sh).
# One log per step: ../Outputs_Perlmutter/unbound_v2f-<job>_<step>.log.
# Launched from the scripts/ directory via:
#   setsid nohup salloc -q interactive -C cpu -N 3 -t 01:00:00 -A desi -J unbound_v2f3 bash unbound_gas/runINT_dsigma_lensing_alloc3.sh > <log> 2>&1 &
cd /global/u2/r/rhliu/projects/SimulationStacker/scripts || exit 1
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh dr1
source ~/myenvs/cosmodesi_dr1/bin/activate
which python
export LOG=../Outputs_Perlmutter/unbound_v2f-${SLURM_JOB_ID}
export P=unbound_gas/precompute_masked_sham_hosts.py
export FITS="../data/fit_dsigma_ksz/fit_dsigma_ksz_z05_dsigma_lensing_v2.1.npz ../data/fit_dsigma_ksz/fit_dsigma_ksz_z05_mstar_dsigma_lensing_v2.1.npz"

step() {  # name, threads, command...: one log per step, exit status reported
  local name=$1 nt=$2 s
  shift 2
  echo "[$(date +%T)] start $name"
  OMP_NUM_THREADS=$nt NUMBA_NUM_THREADS=$nt NUMEXPR_MAX_THREADS=$nt "$@" > "${LOG}_${name}.log" 2>&1
  s=$?
  echo "[$(date +%T)] $name: exit $s"
  return $s
}
flamingo() {  # FLAMINGO variants one after the other on one node
  local rc=0 fb
  for fb in "$@"; do
    step "tsz_$fb" 128 python -u $P --ptype tSZ --fit $FITS --sim-type FLAMINGO --name L1_m9 --snapshot 67 --feedback "$fb" || rc=1
  done
  return $rc
}
export -f step flamingo

# L1_m9 and fgas-8sigma again after the others, in case the extra step of the second
# allocation did not finish them: existing maps are skipped (precompute_masked_sham_hosts.py).
srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c 'flamingo Jet_fgas-4sigma L1_m9' &
srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c 'flamingo Mstar-1sigma fgas-8sigma' &
srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c 'flamingo Mstar-1sigma_fgas-4sigma' &
rc=0
for j in $(jobs -p); do wait "$j" || rc=1; done
echo "all nodes done, exit $rc"
exit $rc
