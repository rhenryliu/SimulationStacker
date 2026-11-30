#! /bin/bash -l
# Unbound gas paper, v2 filter (`DSigma_lensing`) with the SIMBA electron
# abundances corrected (2026-11-29), second of three allocations. Four nodes
# side by side:
#   node 1: Appendix B lensing fit at z = 0.5, the v2 filter on the current
#           lensing v2.1 (configs/lensing/fit_dsigma_ksz_z05_dsigma_lensing_v2.1.yaml);
#   node 2: the same for the FLAMINGO M*-sigma runs (..._z05_mstar_dsigma_lensing_v2.1.yaml;
#           the v1-kernel sweep of these two took 1 h 03 min, job 59117692), then
#           Fig. 4 (a), make_baryonFraction.py on .../dsigma_lensing/baryonFraction_z05.yaml;
#   node 3: Fig. 8 again (killed with the first allocation, job 62278313, during its
#           last simulation after 2 h; 2 h 31 min in job 59117701);
#   node 4: Fig. 4 (b, c), make_stackArea.py on .../dsigma_lensing/stackArea_dsigma_z05.yaml
#           (with make_baryonFraction.py side by side on one node: 2 h 24 min, job 59079190).
# Needs the corrected SIMBA-100 3D ionized-gas field that Fig. 1 built in
# runINT_dsigma_lensing_alloc1.sh. The masked tSZ maps around the new fits and
# Fig. 10 come next. Run detached from the calling shell (setsid nohup), so the
# allocation does not end with it.
# One log per step: ../Outputs_Perlmutter/unbound_v2f-<job>_<step>.log.
# Launched from the scripts/ directory via:
#   setsid nohup salloc -q interactive -C cpu -N 4 -t 03:30:00 -A desi -J unbound_v2f2 bash unbound_gas/runINT_dsigma_lensing_alloc2.sh > <log> 2>&1 &
cd /global/u2/r/rhliu/projects/SimulationStacker/scripts || exit 1
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh dr1
source ~/myenvs/cosmodesi_dr1/bin/activate
which python
export LOG=../Outputs_Perlmutter/unbound_v2f-${SLURM_JOB_ID}
export CFG=configs/unbound_gas/dsigma_lensing

step() {  # name, command...: one log per step, exit status reported
  local name=$1 s
  shift
  echo "[$(date +%T)] start $name"
  OMP_NUM_THREADS=128 NUMBA_NUM_THREADS=128 NUMEXPR_MAX_THREADS=128 "$@" > "${LOG}_${name}.log" 2>&1
  s=$?
  echo "[$(date +%T)] $name: exit $s"
  return $s
}
export -f step

srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c \
  'step fit_z05_v2 python -u lensing/fit_dsigma_ksz.py -p configs/lensing/fit_dsigma_ksz_z05_dsigma_lensing_v2.1.yaml' &
srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c \
  'step fit_z05_mstar_v2 python -u lensing/fit_dsigma_ksz.py -p configs/lensing/fit_dsigma_ksz_z05_mstar_dsigma_lensing_v2.1.yaml; a=$?;
   step fig4_shells python -u unbound_gas/make_baryonFraction.py -p $CFG/baryonFraction_z05.yaml || exit 1; exit $a' &
srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c \
  'step fig8 python -u unbound_gas/make_ratios3x2.py -p $CFG/ratios_z026_bgs.yaml --ptype ionized_gas' &
srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c \
  'step fig4_stackarea python -u unbound_gas/make_stackArea.py -p $CFG/stackArea_dsigma_z05.yaml' &
rc=0
for j in $(jobs -p); do wait "$j" || rc=1; done
echo "all nodes done, exit $rc"
exit $rc
