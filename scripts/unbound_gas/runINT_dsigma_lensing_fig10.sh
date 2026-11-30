#! /bin/bash -l
# Unbound gas paper (2026-11-30), Fig. 10: the masked tSZ profiles on the SHAM
# samples fitted with the v2 filter (`DSigma_lensing`) to the current lensing v2.1,
# SIMBA-100 with its electron abundances corrected
# (configs/unbound_gas/dsigma_lensing/tSZ_z05_CAP_masked.yaml). Needs the masked
# maps of runINT_dsigma_lensing_alloc3.sh and of the extra step of the second
# allocation; check_masked_maps.py stops the run if one is missing or was built
# around another sample. The lensing-fit run took 1 h 05 min (job 59033210).
# Launched from the scripts/ directory via:
#   setsid nohup salloc -q interactive -C cpu -N 1 -t 02:00:00 -A desi -J unbound_v2f_fig10 bash unbound_gas/runINT_dsigma_lensing_fig10.sh > <log> 2>&1 &
cd /global/u2/r/rhliu/projects/SimulationStacker/scripts || exit 1
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh dr1
source ~/myenvs/cosmodesi_dr1/bin/activate
which python
export OMP_NUM_THREADS=128 NUMBA_NUM_THREADS=128 NUMEXPR_MAX_THREADS=128
CFG=configs/unbound_gas/dsigma_lensing/tSZ_z05_CAP_masked.yaml
# The unmasked corrected SIMBA-100 tSZ map (xz, 0.5' pixels, 1.6' beam, as the config) is not
# cached yet, and check_masked_maps.py requires it: build it first.
srun --nodes=1 --ntasks=1 -c 256 --cpu-bind=cores python -u - <<'PYEOF' &&
import sys
sys.path.append('../src/')
from stacker import SimulationStacker
st = SimulationStacker('m100n1024', 125, z=0.5, simType='SIMBA', feedback='s50', ea_correction=True)
st.makeMap('tSZ', z=0.5, projection='xz', pixelSize=0.5, beamSize=1.6, save=True, load=True)
print('SIMBA-100 corrected unmasked tSZ map ready', flush=True)
PYEOF
srun --nodes=1 --ntasks=1 -c 256 --cpu-bind=cores python -u unbound_gas/check_masked_maps.py -p $CFG &&
  srun --nodes=1 --ntasks=1 -c 256 --cpu-bind=cores python -u unbound_gas/simulated_tSZ_masked.py -p $CFG
