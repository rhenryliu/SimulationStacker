#! /bin/bash -l
# Unbound gas paper, v2 filter (`DSigma_lensing`) with the SIMBA electron
# abundances corrected (2026-11-29), first of two allocations; configs in
# configs/unbound_gas/dsigma_lensing/. Four nodes side by side:
#   node 1: (i) the 0.2' corrected ionized-gas fields of the three SIMBA-50 runs
#           (z = 0.5), which Figs. 1 and 6 read; (ii) the masked corrected fields
#           of the four SIMBA runs at z = 0.5 (n = 5e-4) and of SIMBA-100 at
#           z ~ 0.26 (n = 1e-3), each with its keep-all check; (iii) Fig. 6 and
#           Fig. 9; (iv) the Appendix B lensing fits on the current lensing v2.1
#           (configs/lensing/fit_dsigma_ksz_z05{,_mstar}_v2.1_stackedset.yaml);
#   node 2: Fig. 2 (baryon) at once, Fig. 1 (ionized gas) after node 1's step (i);
#   node 3: Fig. 8;  node 4: Fig. 7.
# Fig. 4 (stacked areas and 3D shells) is the second allocation
# (runINT_dsigma_lensing_alloc2.sh). Past times: Figs. 1 and 2 side by side
# 1 h 25 min (job 59070119), Fig. 8 2 h 31 min (59117701), Fig. 7 2 h 12 min
# (59140079), Figs. 6 and 9 about 30 min each (59703215, 59718065).
# One log per step: ../Outputs_Perlmutter/unbound_v2f-<job>_<step>.log.
# Launched from the scripts/ directory via:
#   salloc -q interactive -C cpu -N 4 -t 04:00:00 -A desi -J unbound_v2f bash unbound_gas/runINT_dsigma_lensing_alloc1.sh
cd /global/u2/r/rhliu/projects/SimulationStacker/scripts || exit 1
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh dr1
source ~/myenvs/cosmodesi_dr1/bin/activate
which python
export LOG=../Outputs_Perlmutter/unbound_v2f-${SLURM_JOB_ID}
export CFG=configs/unbound_gas/dsigma_lensing
export FLAG=/pscratch/sd/r/rhliu/claude_jobs/unbound_v2filter/prep_done_${SLURM_JOB_ID}
mkdir -p "$(dirname "$FLAG")"
# The M*-sigma fit's density sweep is reused from the config as it stood when its
# cache was written (see the header of fit_dsigma_ksz_z05_mstar_v2.1_stackedset.yaml).
export MSTAR_SRC=/pscratch/sd/r/rhliu/claude_jobs/unbound_v2filter/fit_dsigma_ksz_z05_mstar_971bacd.yaml
git show 971bacd:scripts/configs/lensing/fit_dsigma_ksz_z05_mstar.yaml > "$MSTAR_SRC" || exit 1

threads() { export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1 NUMEXPR_MAX_THREADS=$1; }
step() {  # name, command...: one log per step, exit status reported
  local name=$1 s
  shift
  echo "[$(date +%T)] start $name"
  "$@" > "${LOG}_${name}.log" 2>&1
  s=$?
  echo "[$(date +%T)] $name: exit $s"
  return $s
}
masks() {  # masked corrected fields, side by side; each checks its keep-all map
  local rc=0 P=unbound_gas/precompute_masked_particles.py
  step mask_s100 python -u $P --ea-correction --keep-all --density 5e-4 --sim-type SIMBA --name m100n1024 --snapshot 125 --feedback s50 &
  step mask_s100_z026 python -u $P --ea-correction --keep-all --density 1e-3 --z 0.26 --sim-type SIMBA --name m100n1024 --snapshot 136 --feedback s50 &
  for fb in s50noagn s50nox s50nofb; do
    step mask_$fb python -u $P --ea-correction --keep-all --density 5e-4 --sim-type SIMBA --name m50n512 --snapshot 125 --feedback $fb &
  done
  for j in $(jobs -p); do wait "$j" || rc=1; done
  return $rc
}
prep() {  # 0.2' corrected ionized-gas fields of the SIMBA-50 runs at z = 0.5
  python -u - <<'EOF'
import sys
sys.path.append('../src/'); sys.path.append('unbound_gas')
from stacker import SimulationStacker
from halo_stats import map_geometry
for fb in ('s50noagn', 's50nox', 's50nofb'):
    st = SimulationStacker('m50n512', 125, z=0.5, simType='SIMBA', feedback=fb, ea_correction=True)
    n, _ = map_geometry(st, 0.5, 0.2)
    st.makeField('ionized_gas', nPixels=n, projection='yz', save=True, load=True)
    print(f'{fb}: {n}^2 field ready', flush=True)
EOF
}
node1() {
  threads 16
  step prep prep || return 1
  touch "$FLAG"
  masks || return 1
  threads 8
  step fig6 python -u unbound_gas/simulated_dsigma_ratio_masked.py -p $CFG/dsigma_ratio_z05_masked_nobeam_n5e-4.yaml --workers 12 || return 1
  step fig9 python -u unbound_gas/simulated_dsigma_ratio_masked.py -p $CFG/dsigma_ratio_z026_masked_nobeam_n1e-3.yaml --workers 8 || return 1
  threads 128
  step fit_z05 python -u lensing/fit_dsigma_ksz.py -p configs/lensing/fit_dsigma_ksz_z05_v2.1_stackedset.yaml \
    --sweep-from configs/lensing/fit_dsigma_ksz_z05_v2.1.yaml || return 1
  step fit_z05_mstar python -u lensing/fit_dsigma_ksz.py -p configs/lensing/fit_dsigma_ksz_z05_mstar_v2.1_stackedset.yaml \
    --sweep-from "$MSTAR_SRC"
}
node2() {
  local rc=0 waited=0
  threads 64
  step fig2_baryon python -u unbound_gas/make_ratios3x2.py -p $CFG/ratios_3x2_z05.yaml --ptype baryon &
  local pid_fig2=$!
  # Fig. 1 reads the SIMBA-50 fields that node 1 builds first.
  while [ ! -e "$FLAG" ] && [ $waited -lt 2400 ]; do sleep 30; waited=$((waited + 30)); done
  if [ -e "$FLAG" ]; then
    step fig1_ionized python -u unbound_gas/make_ratios3x2.py -p $CFG/ratios_3x2_z05.yaml --ptype ionized_gas || rc=1
  else
    echo "node 1's prep did not finish within 40 min; Fig. 1 not run"; rc=1
  fi
  wait "$pid_fig2" || rc=1
  return $rc
}
node3() { threads 128; step fig8 python -u unbound_gas/make_ratios3x2.py -p $CFG/ratios_z026_bgs.yaml --ptype ionized_gas; }
node4() { threads 128; step fig7 python -u unbound_gas/make_fgas_profiles.py -p $CFG/fgas_profiles_z05_n5e-4.yaml; }
export -f threads step masks prep node1 node2 node3 node4

srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c node1 &
srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c node2 &
srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c node3 &
srun --nodes=1 --ntasks=1 --exclusive -c 256 --cpu-bind=cores bash -c node4 &
rc=0
for j in $(jobs -p); do wait "$j" || rc=1; done
echo "all nodes done, exit $rc"
exit $rc
