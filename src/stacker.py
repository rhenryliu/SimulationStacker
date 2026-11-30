# !pip install illustris_python
import sys

import numpy as np
import matplotlib.pyplot as plt
import h5py
import warnings

import scipy
from scipy.stats import binned_statistic_2d
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import InterpolatedUnivariateSpline
from astropy.cosmology import FlatLambdaCDM
from astropy import units as u

# from abacusnbody.analysis.tsc import tsc_parallel
import time
import yaml
import glob
# import json
# import pprint 

# sys.path.append('../../illustrisPython/')
try:
    # illustris_python is only needed for IllustrisTNG I/O (handled in loadIO);
    # this import is vestigial here. Guard it so SIMBA/FLAMINGO-only and demo
    # workflows import without illustris_python installed.
    import illustris_python as il
except ImportError:
    il = None

# from tools import numba_tsc_3D, hist2d_numba_seq
from utils import fft_smoothed_map, comoving_to_arcmin, bins_from_geomean_monotonic
from halos import halo_ind, select_halos
from filters import total_mass, delta_sigma, CAP, CAP_ringring, CAP_from_mass, DSigma_from_mass, delta_sigma_mccarthy, delta_sigma_kernel, delta_sigma_ring, upsilon, delta_sigma_lensing_weights, sigma_ring, sigma_lensing_weights
from loadIO import load_subhalos, snap_path, load_halos, load_subsets, load_subset, load_data, save_data, load_flamingo_header, resolve_data_root
from loadIO import cache_p_type
from mapMaker import create_field, create_masked_field

try:
    import Pk_library as PKL
    import MAS_library as MASL
    HAS_PK_LIBRARY = True
except ImportError:
    HAS_PK_LIBRARY = False


# Tolerance for the snapshot-redshift consistency check in __init__. Wide enough
# to permit legitimate rounding (e.g. TNG snapshot 80 is z=0.2607, configured as
# 0.26) while still catching genuine mismatches (e.g. a FLAMINGO z=0.30 snapshot
# run at z=0.26).
_Z_MATCH_TOL = 0.02


class SimulationStacker(object):

    # Class-level default so instances made without __init__ (tests) read the
    # stored ElectronAbundance; __init__ sets the per-instance value.
    ea_correction = False

    def __init__(self, 
                 sim: str, 
                 snapshot: int, 
                 nPixels=2000, 
                 simType='IllustrisTNG',
                 feedback=None, # Only for SIMBA
                 z=0.0,
                 sim_root=None,
                 ea_correction=False):
        """Initialize a SimulationStacker for field creation and halo stacking.

        Sets up simulation paths, loads the snapshot header, and initializes
        in-memory caches for fields and maps.

        Args:
            sim (str): Simulation name. IllustrisTNG options: 'TNG300-1',
                'TNG300-2', 'TNG100-1', 'TNG100-2', 'TNG50-1', 'Illustris-1'.
                SIMBA options: 'm50n512', 'm100n1024'.
                FLAMINGO options: 'L1_m9'.
            snapshot (int): Snapshot number in the simulation.
            nPixels (int, optional): Number of pixels per side of 2D fields,
                i.e. field shape will be (nPixels, nPixels). Defaults to 2000.
            simType (str, optional): Simulation code, one of
                ['IllustrisTNG', 'SIMBA', 'FLAMINGO']. Defaults to 'IllustrisTNG'.
            feedback (str, optional): Feedback model variant for SIMBA and
                FLAMINGO. SIMBA: one of ['s50', 's50nox', 's50noagn',
                's50nofb', 's50nojet']. FLAMINGO: one of ['L1_m9' (fiducial),
                'fgas-8sigma', 'Jet_fgas-4sigma', 'Mstar-1sigma',
                'Mstar-1sigma_fgas-4sigma'] (raw directory names).
                Required for both. Defaults to None.
            z (float, optional): Redshift of the snapshot. Used for
                cosmological distance calculations in maps. Defaults to 0.0.
            sim_root (str, optional): Base directory holding the simulation
                suites and the products cache. Defaults to None, which resolves
                to the ``SIMSTACK_DATA_ROOT`` environment variable, or the
                historical NERSC default if that is also unset. Set this (or the
                env var) to run on a machine where the data lives elsewhere.
                See :func:`loadIO.resolve_data_root`.
            ea_correction (bool, optional): SIMBA only. Build EA-dependent
                products (ionized_gas, neutral_gas, tau, kSZ, tSZ) from
                n_e/n_H = min(EA / (GrackleHI + GrackleHII), 1 + 2y) instead of
                the stored ElectronAbundance (see
                :func:`mapMaker.simba_electron_abundance`). Their cache files
                and in-memory keys carry '_eacorr' after the particle type
                (:func:`loadIO.cache_p_type`), so corrected and as-read
                products never mix. Defaults to False (stored EA, unchanged
                names).

        Raises:
            ValueError: If ea_correction is set for a simulation other than SIMBA.

        Note:
            TODO: Implement automatic snapshot selection from redshift.
        """

        self.simType = simType
        if ea_correction and simType != 'SIMBA':
            raise ValueError(f"ea_correction applies to SIMBA only (got simType={simType!r} "
                             f"for {sim}); remove 'ea_correction' from that simulation entry.")
        self.ea_correction = bool(ea_correction)
        # Resolve the data root once (explicit sim_root -> SIMSTACK_DATA_ROOT env
        # var -> historical NERSC default). It roots both the raw simulation data
        # (self.simPath) and the products cache (self.base_path is threaded in as
        # the default base_path for makeField/makeMap/loadData below).
        self.base_path = resolve_data_root(sim_root)
        if self.simType == 'IllustrisTNG':
            self.simPath = self.base_path + 'IllustrisTNG/' + sim + '/output/'
        elif self.simType == 'SIMBA':
            self.simPath = self.base_path + 'SIMBA/' + sim + '/' + feedback + '/' # type: ignore
            assert feedback in ['s50', 's50nox', 's50noagn', 's50nofb', 's50nojet']
        elif self.simType == 'FLAMINGO':
            # feedback holds the FLAMINGO variant, using raw directory names
            # (the fiducial run is 'L1_m9', i.e. sim == feedback for it).
            self.simPath = self.base_path + 'FLAMINGO/' + sim + '/' + feedback + '/' # type: ignore
            assert feedback in ['L1_m9', 'fgas-8sigma', 'Jet_fgas-4sigma',
                                'Mstar-1sigma', 'Mstar-1sigma_fgas-4sigma']
        else:
            raise NotImplementedError('Simulation type not implemented')

        self.sim = sim
        self.snapshot = snapshot
        self.nPixels = nPixels
        self.feedback = feedback
        self.z = z

        if self.simType == 'FLAMINGO':
            # SWIFT headers use different units/keys (comoving Mpc, no h,
            # cosmology in a separate group); normalize to TNG-style.
            self.header = load_flamingo_header(self.snapPath())
        else:
            # with h5py.File(il.snapshot.snapPath(self.simPath, self.snapshot), 'r') as f:
            with h5py.File(self.snapPath(), 'r') as f:
                self.header = dict(f['Header'].attrs.items())
        
        # Guard against a redshift that does not match the loaded snapshot.
        # self.z drives BOTH the angular projection (makeMap / stack_on_array) and
        # the scale factor a = 1/(1+z) used for the ionized_gas / SZ fields, so a
        # silent mismatch (e.g. a FLAMINGO z=0.30 snapshot requested at z=0.26)
        # would bias those amplitudes by ~(1+z)^3. Warn loudly rather than fail
        # silently; set a per-sim 'redshift' in the config to match the snapshot.
        if 'Redshift' in self.header:
            z_true = float(np.asarray(self.header['Redshift']).ravel()[0])
            if abs(self.z - z_true) > _Z_MATCH_TOL:
                feedback_str = f"/{self.feedback}" if self.feedback else ""
                warnings.warn(
                    f"Requested z={self.z} disagrees with snapshot {self.snapshot} "
                    f"true redshift z={z_true:.4f} for {self.simType} "
                    f"{self.sim}{feedback_str}. self.z sets both the angular "
                    f"projection and the scale factor a=1/(1+z); set a per-sim "
                    f"'redshift' in the config to match the snapshot.",
                    stacklevel=2,
                )

        # self.Lbox = self.header['BoxSize'] # kpc/h
        self.h = self.header['HubbleParam'] # Hubble parameter

        # Define cosmology
        self.cosmo = FlatLambdaCDM(H0=100 * self.header['HubbleParam'], Om0=self.header['Omega0'], Tcmb0=2.7255 * u.K)
        
        # self.kpcPerPixel = self.Lbox / self.nPixels # technically kpc/h per pixel
        self.fields = {}
        self.maps = {}

    def makeField(self, pType, nPixels=None, projection='xy', save=False, load=True, 
                  mask=False, maskRad=3.0, mask_target_mass=10**(13.22), mask_upper_mass=5*10**(14),
                  base_path=None, dim='2D'):
        """Uses a histogram binning to make projected fields (either 2D or 3D) of a given particle type from the simulation.

        Args:
            pType (str): Particle Type. One of 'gas', 'DM', 'Stars', 'BH' for mass maps, 'tSZ', 'kSZ', or 'tau' for SZ maps,
                and 'total' for all masses combined.
            nPixels (int, optional): Number of pixels in each direction of the 2D Field. Defaults to self.nPixels.
            projection (str, optional): Direction of the field projection. Currently only 'xy' is implemented. Defaults to 'xy'.
            save (bool, optional): If True, saves the field to a file. Defaults to False.
            load (bool, optional): If True, loads the field from a file if it exists and returns the field. Defaults to True.
            mask (bool, optional): If True, masks out areas outside of haloes in the field. Defaults to False.
            maskRad (float, optional): Number of virial radii around each halo to keep unmasked. Only used if mask=True. 
                Defaults to 3x virial radii.
            base_path (str, optional): Base path for loading/saving data. Defaults to None, which uses the default path.
            dim (str, optional): Dimension of the field to create. Either '2D' or '3D'. Defaults to '2D'.

        Raises:
            NotImplementedError: If field is not one of the ones listed above.

        Returns:
            np.ndarray: 2D or 3D numpy array of the field for the given particle type.

        TODO: Handle saving and loading of the fields for the masked case.
        """
    
        if nPixels is None:
            nPixels = self.nPixels
        if base_path is None:
            base_path = self.base_path

        if load:
            try:
                return self.loadData(pType, nPixels=nPixels, projection=projection, type='field',
                                     mask=mask, maskRad=maskRad, base_path=base_path, dim=dim)
            except ValueError as e:
                print(e)
                print("Computing the field instead...")
                
        if mask:
            haloes = self.loadHalos()
            haloMass = haloes['GroupMass']
            
            halo_mask = select_halos(haloMass, 'massive', target_average_mass=mask_target_mass, upper_mass_bound=mask_upper_mass)
            haloes['GroupMass'] = haloes['GroupMass'][halo_mask]
            haloes['GroupRad'] = haloes['GroupRad'][halo_mask] * maskRad # in kpc/h
            haloes['GroupPos'] = haloes['GroupPos'][halo_mask]

            field = create_masked_field(self, halo_cat=haloes, pType=pType, nPixels=nPixels, projection=projection,
                                        save3D=True, load3D=load, base_path=base_path, dim=dim) # TODO: make save3D and load3D configurable
        else:
            field = create_field(self, pType, nPixels, projection, dim=dim, load=load, base_path=base_path)
        
        if save:
            # TODO: Handle saving and loading of the fields for the masked case.
            save_data(field, self.simType, self.sim, self.snapshot, 
                      self.feedback, pType, nPixels, projection, 'field', 
                      mask=mask, maskRad=maskRad, base_path=base_path, dim=dim,
                      ea_correction=self.ea_correction)

        return field

    def makeMap(self, pType, z=None, projection='xy', beamSize=1.6, save=False, load=True, 
                pixelSize=0.5, mask=False, maskRad=3.0, base_path=None):
        """Make a 2D map convolved with a beam for a given particle type.
        This is more realistic than makeField

        Args:
            pType (str): Particle Type. One of 'gas', 'DM', 'Stars', 'BH' for mass maps, 'tSZ', 'kSZ', or 'tau' for SZ maps,
                and 'total' for all masses combined.
            z (float, optional): Redshift of the snapshot. Defaults to None, in which case self.z is used.
            # nPixels (int, optional): Number of pixels in each direction of the 2D map. Defaults to self.nPixels.
            projection (str, optional): Direction of the map projection. Currently only 'xy' is implemented. Defaults to 'xy'.
            beamSize (float, optional): Size of the beam in arcminutes. Defaults to 1.6.
            save (bool, optional): If True, saves the map to a file. Defaults to False.
            load (bool, optional): If True, loads the map from a file if it exists and returns the map. Defaults to True.
            pixelSize (float, optional): The theoretical expected size of each pixel in arcminutes. Defaults to 0.5. arcminPerPixel overrides this to the exact size.
            mask (bool, optional): If True, masks out areas outside of haloes in the map. Defaults to False.
            maskRad (float, optional): Number of virial radii around each halo to keep unmasked. Only used if mask=True.
                Defaults to 3x virial radii.
            base_path (str, optional): Base path for loading/saving data. Defaults to None, which uses the default path.

        Returns:
            np.ndarray: 2D numpy array of the map for the given particle type.
        """        
        if z is None:
            z = self.z
        if base_path is None:
            base_path = self.base_path

        if beamSize == 0.0:
            # Zero beamsize is same as None, so we just change it to None here.
            beamSize = None

        if (beamSize is None) and save:
            print('Saving field instead of map, since beamSize is None.')
            saveField = True
            save = False # Don't save the map if we aren't convolving it, since it's just the same as the field.
        else:
            saveField = False
            
        # First define cosmology
        cosmo = FlatLambdaCDM(H0=100 * self.header['HubbleParam'], Om0=self.header['Omega0'], Tcmb0=2.7255 * u.K)

        # Get distance to the snapshot redshift
        # dA = cosmo.angular_diameter_distance(z).to(u.kpc).value
        # dA *= self.header['HubbleParam']  # Convert to kpc/h
        
        # Get the box size in angular units.
        # theta_arcmin = np.degrees(self.header['BoxSize'] / dA) * 60  # Convert to arcminutes # TODO: this is wrong for sure!! Change ASAP
        theta_arcmin = comoving_to_arcmin(self.header['BoxSize'], z, cosmo=cosmo)
        print(f"Box size: {self.header['BoxSize']} kpc/h , Map size at z={z}: {theta_arcmin:.2f} arcmin")

        # Round up to the nearest integer, pixel size is 0.5 arcmin as in ACT
        nPixels = np.ceil(theta_arcmin / pixelSize).astype(int)
        arcminPerPixel = theta_arcmin / nPixels  # Arcminutes per pixel, this is the true pixelSize after rounding.
        # beamSize_pixel = beamSize / arcminPerPixel  # Convert arcminutes to pixels

        
        # Now that we know the expected pixel size, we try to load the map first before computing it:
        if load:
            try:
                return self.loadData(pType, nPixels=nPixels, projection=projection, type='map', 
                                     mask=mask, maskRad=maskRad, base_path=base_path)
            except ValueError as e:
                print(e)
                print("Computing the map instead...")    
        
        # If we don't have the map pre-saved, we then make the map. 
        # Since this is before doing beam convolution, this step is fine to do using makeField.
        map_ = self.makeField(pType, nPixels=nPixels, projection=projection, save=saveField, load=load, 
                              mask=mask, maskRad=maskRad, base_path=base_path)

        # Convolve the map with a Gaussian beam (only if beamSize is not None)
        if beamSize is not None:
            map_ = fft_smoothed_map(map_, beamSize, pixel_size_arcmin=arcminPerPixel)

        if save:
            save_data(map_, self.simType, self.sim, self.snapshot, 
                      self.feedback, pType, nPixels, projection, 'map', 
                      mask=mask, maskRad=maskRad, base_path=base_path,
                      ea_correction=self.ea_correction)


        return map_

    def convolveMap(self, map_, fwhm_arcmin, pixel_size_arcmin):
        """
        DEPRECIATED: Check fft_smoothed_map function in utils.py for new convolution code.
        Convolve the map with a Gaussian beam.

        Args:
            map_ (np.ndarray): 2D numpy array of the field for the given particle type.
            fwhm_arcmin (float): Full width at half maximum of the Gaussian beam in arcminutes.
            pixel_size_arcmin (float): Size of the pixel in arcminutes.

        Returns:
            np.ndarray: Convolved 2D numpy array.
        """
        
        sigma_pixels = fwhm_arcmin / (2.355 * pixel_size_arcmin)

        # Apply Gaussian filter
        convolved_map = gaussian_filter(map_, sigma=sigma_pixels, mode='wrap')
        
        return convolved_map
    
    def setMap(self, pType, map_, z=None, projection='xy', pixelSize=0.5):
        """Set a precomputed map for a given particle type.

        Args:
            pType (str): Particle type to set the map for.
            map_ (np.ndarray): 2D numpy array of the map.
            z (float, optional): Redshift of the snapshot. Defaults to None, in which case self.z is used.
            projection (str, optional): Direction of the field projection. Defaults to 'xy'. Options are ['xy', 'yz', 'xz']
        """

        if z is None:
            z = self.z

        self.maps[(cache_p_type(pType, self.ea_correction), z, projection, pixelSize)] = map_

    def setField(self, pType, field_, nPixels=None, projection='xy'):
        """Set a precomputed field for a given particle type.

        Args:
            pType (str): Particle type to set the field for.
            field_ (np.ndarray): 2D numpy array of the field.
            nPixels (int, optional): Number of pixels in each direction of the 2D Field. Defaults to self.nPixels.
            projection (str, optional): Direction of the field projection. Currently only 'xy' is implemented. Defaults to 'xy'.
        """

        if nPixels is None:
            nPixels = self.nPixels

        self.fields[(cache_p_type(pType, self.ea_correction), nPixels, projection)] = field_
    

    def stackMap(self, pType, filterType='cumulative', minRadius=0.5, maxRadius=6.0, numRadii=11,
                 z=None, projection='xy', save=False, load=True, radDistance=1.0,
                 pixelSize=0.5, beamSize=1.6,
                 mask=False, maskRad=3.0, subtract_mean=False,
                 use_subhalos=False, halo_abundance_target=5e-4,
                 halo_mass_avg=10**(13.22), halo_mass_upper=5*10**(14),
                 halo_mask=None, stampRes=None, lensEdge0=None):
        """Stack the map of a given particle type.

        Args:
            pType (str): Particle type to stack.
            filterType (str, optional): Type of filter to apply. Defaults to 'cumulative'.
            minRadius (float, optional): Minimum radius for stacking. Defaults to 0.2.
            maxRadius (float, optional): Maximum radius for stacking. Defaults to 6.0.
            numRadii (int, optional): Number of radial bins for stacking. Defaults to 11.
            z (float, optional): Redshift of the snapshot. Defaults to None, in which case self.z is used.
            projection (str, optional): Direction of the field projection. Defaults to 'xy'. Options are ['xy', 'yz', 'xz']
            save (bool, optional): If True, saves the stacked map to a file. Defaults to True.
            load (bool, optional): If True, loads the stacked map from a file if it exists. Defaults to True.
            radDistance (float, optional): Radial distance units for stacking. Defaults to 1 arcmin.
                Note there is no None option here as in stackField.
            pixelSize (float, optional): Size of each pixel in arcminutes. Defaults to 0.5.
            beamSize (float, optional): Size of the Gaussian beam in arcminutes, defaults to 1.6. If None, no beam convolution is applied.
            mask (bool, optional): If True, masks out areas outside of haloes in the map. Defaults to False.
            maskRad (float, optional): Number of virial radii around each halo to keep unmasked. Only used if mask=True.
                Defaults to 3x virial radii.
            subtract_mean (bool, optional): If True, subtracts the mean of the map before stacking. Defaults to False.
            use_subhalos (bool, optional): If True, uses subhalos in the stacking process. Defaults to False.
            halo_abundance_target (float, optional): Target halo abundance for subhalo selection. If None, falls back to the default of 5e-4. Defaults to 5e-4.
            halo_mass_avg (float, optional): Average halo mass for selecting halos. Defaults to 10**(13.22).
            halo_mass_upper (float, optional): Upper mass bound for selecting halos. Defaults to None.
            halo_mask (np.ndarray, optional): Pre-selected integer index array into the halo
                catalogue. When provided, internal halo selection is skipped entirely.
                Defaults to None.
            stampRes (float, optional): 'DSigma_lensing' only: filter each halo on a stamp of
                this pixel size in arcmin, bilinearly interpolated from the map and centred on the
                halo, as ThumbStack does to the data (DESIxHSC-Lensing
                docs/ksz_lensing_matched_filter.md, "ThumbStack's stamp cutout"). See stack_on_array. Defaults to None (filter
                the map directly).
            lensEdge0 (float, optional): 'DSigma_lensing'/'Sigma_lensing' only: inner edge of the
                first lensing bin, in radDistance units. See stack_on_array. Defaults to None.

        Returns:
            radii, profiles: Stacked radial profiles (2D) and their corresponding radii (1D).

        Raises:
            ValueError: From stack_on_array, if stampRes is set for a filter other than
                'DSigma_lensing' or is not positive.

        TODO:
            Add a wrapper for automatic stacking along all 3 projections.
            Implement the DSigma filter for stacking.
        """

        if z is None:
            z = self.z
        if filterType in ('DSigma_lensing', 'Sigma_lensing') and mask:
            raise NotImplementedError(
                f"{filterType} assumes pixel i spans [i d, (i+1) d) (binned_statistic_2d); "
                "masked maps are TSC-deposited with cell i centred at i d.")

        # Load or create the map
        fieldKey = (cache_p_type(pType, self.ea_correction), z, projection, pixelSize, beamSize)
        if not (fieldKey in self.maps and self.maps[fieldKey] is not None):
            self.maps[fieldKey] = self.makeMap(pType, z=z, projection=projection, save=save, load=load,
                                               pixelSize=pixelSize, beamSize=beamSize, mask=mask, maskRad=maskRad)

        # If subtract_mean is True, subtract the mean of the map before stacking.
        if subtract_mean:
            map_mean = np.mean(self.maps[fieldKey])
            self.maps[fieldKey] -= map_mean

        # Use the abstracted stacking function
        radii, profiles = self.stack_on_array(
            array=self.maps[fieldKey],
            filterType=filterType,
            minRadius=minRadius,
            maxRadius=maxRadius,
            numRadii=numRadii,
            projection=projection,
            radDistance=radDistance,
            radDistanceUnits='arcmin',
            z=z,
            pixelSize=pixelSize,
            use_subhalos=use_subhalos,
            halo_abundance_target=halo_abundance_target,
            halo_mass_avg=halo_mass_avg,
            halo_mass_upper=halo_mass_upper,
            halo_mask=halo_mask,
            stampRes=stampRes,
            lensEdge0=lensEdge0,
        )

        # restore the mean if subtracted
        if subtract_mean:
            self.maps[fieldKey] += map_mean

        # Unit Conversion specific to SZ maps:
        T_CMB = 2.7255
        if pType == 'tau':
            # In the case of the tau field, we want to do unit conversion from optical depth units to micro-Kelvin.
            # This is done by multiplying the tau field by T_CMB * (v/c)
            v_c = 300000 / 299792458 # velocity over speed of light.
            pixArea = (pixelSize**2) # Convert to arcmin^2 units
            # factor = 1
            profiles = profiles * T_CMB * 1e6 * v_c * pixArea # Convert to micro-Kelvin, the units for kSZ in data.
        elif pType == 'kSZ':
            # TODO: kSZ unit conversion
            pixArea = (pixelSize**2) # Convert to arcmin^2 units
            profiles = profiles * pixArea # Convert to arcmin^2 units
            # pass
        elif pType == 'tSZ':
            # TODO: tSZ unit conversion
            # factor = (180.*60./np.pi)**2
            pixArea = (pixelSize**2) # Convert to arcmin^2 units
            profiles = profiles * pixArea # Convert to arcmin^2 units
            # pass
        else:
            # No unit conversion for other fields.
            pass
        
        return radii, profiles 

    def stackField(self, pType, filterType='cumulative', minRadius=0.1, maxRadius=4.5, numRadii=25,
                   projection='xy', nPixels=None, save=False, load=True, radDistance=1000.0,
                   mask=False, maskRad=3.0, subtract_mean=False,
                   use_subhalos=False, halo_abundance_target=5e-4,
                   halo_mass_avg=10**(13.22), halo_mass_upper=5*10**(14),
                   halo_mask=None, dr=None):
        """Do stacking on the computed field.

        Args:
            pType (str): Particle Type. One of 'gas', 'DM', or 'Stars'
            filterType (str, optional): Stacked Filter Types. One of ['cumulative', 'CAP', 'DSigma', 'upsilon', 'ringring', 'Sigma']. Defaults to 'cumulative'.
            minRadius (float, optional): Minimum radius in kpc/h for the stacking. Defaults to 0.1.
            maxRadius (float, optional): Maximum radius in kpc/h for the stacking. Defaults to 4.5.
            numRadii (int, optional): Number of radial bins for the stacking. Defaults to 25.
            projection (str, optional): Direction of the field projection. Currently only 'xy' is implemented. Defaults to 'xy'.
            nPixels (int, optional): Number of pixels in each direction of the 2D Field. Defaults to self.nPixels.
            save (bool, optional): If True, saves the stacked field to a file. Defaults to True.
            load (bool, optional): If True, loads the stacked field from a file if it exists. Defaults to True.
            radDistance (float, optional): Radial distance units for stacking. Defaults to 1000 kpc/h (so converts to 1 Mpc/h).
                If None, uses the mean halo radius from the halo catalog.
            mask (bool, optional): If True, masks out areas outside of haloes in the field. Defaults to False.
            maskRad (float, optional): Number of virial radii around each halo to keep unmasked. Only used if mask=True. 
                Defaults to 3x virial radii.
            subtract_mean (bool, optional): If True, subtracts the mean of the field before stacking. Defaults to False.
            use_subhalos (bool, optional): If True, uses subhalos in the stacking. Defaults to False.
            halo_abundance_target (float, optional): Target halo abundance for subhalo selection. If None, falls back to the default of 5e-4. Defaults to 5e-4.
            halo_mass_avg (float, optional): Average halo mass for subhalo selection. Defaults to 10^(13.22).
            halo_mass_upper (float, optional): Upper halo mass limit for subhalo selection. Defaults to 5*10^(14).
            halo_mask (np.ndarray, optional): Pre-selected integer index array into the halo
                catalogue. When provided, internal halo selection is skipped entirely.
                Defaults to None.
            dr (float, optional): Annulus width of the compensated ('DSigma',
                'upsilon') filters and of the 'Sigma' ring, in the same units as
                ``radDistance``.
                Defaults to None, meaning ``stack_on_array``'s own fallback of
                3 pixels. The fallback is a fixed pixel count, so it scales with
                the field resolution; pass ``dr`` explicitly when the annulus
                width has to be a fixed physical (or angular) scale.
        Raises:
            NotImplementedError: If pType is not one of the ones listed above.

        Returns:
            radii, profiles : 1D radii and 2D profiles for the stacked field.
        """

        if nPixels is None:
            nPixels = self.nPixels
        if filterType in ('DSigma_lensing', 'Sigma_lensing') and mask:
            raise NotImplementedError(
                f"{filterType} assumes pixel i spans [i d, (i+1) d) (binned_statistic_2d); "
                "masked fields are TSC-deposited with cell i centred at i d.")

        # Load or create the field
        fieldKey = (cache_p_type(pType, self.ea_correction), nPixels, projection)
        if not (fieldKey in self.fields and self.fields[fieldKey] is not None):
            self.fields[fieldKey] = self.makeField(pType, nPixels=nPixels, projection=projection,
                                                   save=save, load=load, mask=mask, maskRad=maskRad)
        else:
            assert self.fields[fieldKey].shape == (nPixels, nPixels), \
                f"Field shape mismatch: {self.fields[fieldKey].shape} != {(nPixels, nPixels)}"

        # Handle radDistance = None case
        if radDistance is None:
            haloes = self.loadHalos()
            mass_min, mass_max, _ = halo_ind(2)
            halo_mask = np.where(np.logical_and((haloes['GroupMass'] > mass_min), (haloes['GroupMass'] < mass_max)))[0]
            radDistance = haloes['GroupRad'][halo_mask].mean()

        # If subtract_mean is True, subtract the mean of the map before stacking.
        if subtract_mean:
            field_mean = np.mean(self.fields[fieldKey])
            self.fields[fieldKey] -= field_mean

        # Use the abstracted stacking function
        radii, profiles = self.stack_on_array(
            array=self.fields[fieldKey],
            filterType=filterType,
            minRadius=minRadius,
            maxRadius=maxRadius,
            numRadii=numRadii,
            projection=projection,
            radDistance=radDistance,
            radDistanceUnits='kpc/h',
            use_subhalos=use_subhalos,
            halo_abundance_target=halo_abundance_target,
            halo_mass_avg=halo_mass_avg,
            halo_mass_upper=halo_mass_upper,
            halo_mask=halo_mask,
            dr=dr,
        )
        
        # restore the mean if subtracted
        # TODO: this may introduce weird numerics behaviour, check later
        if subtract_mean:
            self.fields[fieldKey] += field_mean

        # Apply post-processing for CAP filter
        # This is taken care of in the `stack_on_array` function now
        # if filterType == 'CAP':
        #     radii_CAP = np.linspace(minRadius, maxRadius, 25)
        #     cap_profiles = CAP_from_mass(radii_CAP, radii, profiles.mean(axis=1))
        #     return radii_CAP, cap_profiles
        
        return radii, profiles

    def stack_on_array(self, array, filterType='cumulative', minRadius=0.1, maxRadius=4.5, numRadii=25,
                       projection='xy', radDistance=1000.0, radDistanceUnits='kpc/h', use_subhalos=False,
                       halo_mass_avg=10**(13.22), halo_mass_upper=5*10**(14), halo_abundance_target=5e-4,
                       z=None, pixelSize=0.5, halo_mask=None, dr=None, r0=1.0, stampRes=None,
                       lensEdge0=None):
        """Abstract stacking function that works on any 2D array.

        Args:
            array (np.ndarray): 2D array to stack on. Requires shape (nPixels, nPixels) such that the array is square.
            filterType (str, optional): Stacked Filter Types. One of ['cumulative', 'CAP', 'DSigma', 'upsilon', 'ringring', 'DSigma_lensing', 'Sigma', 'Sigma_lensing']. Defaults to 'cumulative'.
                'Sigma' is the mean surface density in the annulus [R, R + dr) (filters.sigma_ring), the ring
                the 'DSigma' filter subtracts, in mass per true unit area. Unlike 'DSigma', it is not invariant
                to a uniform background, so with stackMap/stackField's subtract_mean it is the mean-subtracted Σ.
                'DSigma_lensing' is the lensing-bin average of DeltaSigma (filters.delta_sigma_lensing_weights)
                over bins whose geometric-mean centres are the stacking radii, centred on each halo's true position.
                It assumes pixel i spans [i d, (i+1) d), as binned_statistic_2d maps do (not masked TSC fields),
                and ignores dr and the beam. Mass is taken as uniform within each pixel, which on 0.2 arcmin
                maps costs up to ~2% in the innermost bin for compact profiles (tests/test_delta_sigma_lensing.py).
                'Sigma_lensing' is the lensing-bin (area-weighted) average of Sigma over the same bins
                (filters.sigma_lensing_weights): the annulus mass over its area, with pixels straddling a bin
                edge weighted by their area inside it. Same centring and pixel convention. Unlike
                'DSigma_lensing' it is not invariant to a uniform background (with subtract_mean it is the
                mean-subtracted Sigma), and its uniform-pixel error grows where Sigma steepens across a bin
                (see the comment above exact_sigma_bin_average in tests/test_delta_sigma_lensing.py).
            minRadius (float, optional): Minimum radius for stacking. Defaults to 0.1.
            maxRadius (float, optional): Maximum radius for stacking. Defaults to 4.5.
            numRadii (int, optional): Number of radial bins for stacking. Defaults to 25.
            projection (str, optional): Direction projection used. Defaults to 'xy'.
            radDistance (float, optional): Radial distance units for stacking. Defaults to 1000.
            radDistanceUnits (str, optional): Units for radDistance. Either 'kpc/h' or 'arcmin'. Defaults to 'kpc/h'.
            halo_mass_avg (float, optional): Average halo mass for selecting halos ('massive' method). Defaults to 10**(13.22).
            halo_mass_upper (float, optional): Upper mass bound for selecting halos ('massive' method). Defaults to 5*10**(14).
            halo_abundance_target (float, optional): Target number density in (cMpc/h)^-3 for subhalo abundance matching ('abundance' method). Subhalos are ranked by stellar mass (SubhaloMStar) rather than total bound mass, following the observational motivation for stellar-mass-based SHAM (Reddick et al. 2013). If None, falls back to the default of 5e-4. Defaults to 5e-4.
            z (float, optional): Redshift for angular distance calculation (required if radDistanceUnits='arcmin'). Defaults to None.
            pixelSize (float, optional): Pixel size in arcminutes (required if radDistanceUnits='arcmin'). Defaults to 0.5.
            halo_mask (np.ndarray, optional): Pre-selected integer index array into the halo
                catalogue. When provided, internal halo selection is skipped entirely.
                Defaults to None.
            dr (float, optional): Annulus width of the compensated ('DSigma',
                'upsilon') filters and of the 'Sigma' ring, in the same units as
                ``radDistance``.
                Defaults to None, meaning 0.75 arcmin for arcmin units and
                3 pixels otherwise.
            r0 (float, optional): Reference radius of the 'upsilon' filter, in
                the same units as ``radDistance``. Defaults to 1.0.
            stampRes (float, optional): 'DSigma_lensing' on arcmin maps only. The data's
                kSZ is filtered after ThumbStack bilinearly interpolates the map onto a stamp
                centred on each galaxy (0.25 arcmin pixels for the ACT stacks). With stampRes set,
                each halo is filtered the same way: the map is sampled bilinearly (periodic) on a
                grid of stampRes arcmin centred on the halo's true position
                (``interpolated_stamp``), and the lensing-bin weights are applied on that grid.
                Defaults to None: the weights are applied to the map pixels directly.
            lensEdge0 (float, optional): 'DSigma_lensing'/'Sigma_lensing' only: inner edge of the
                first lensing bin, in radDistance units (utils.bins_from_geomean_monotonic's bins0).
                The edges depend on the whole radius grid, so a grid extended beyond the data's nine
                bins (1-6 arcmin) keeps their edges only with the first edge pinned to the data's
                (0.7406 arcmin). Defaults to None: the first edge is picked from the grid ('geom').

        Returns:
            tuple: (radii, profiles) - 1D radii array and 2D profiles array.

        Raises:
            ValueError: If stampRes is set for a filter other than 'DSigma_lensing', for
                radDistanceUnits other than 'arcmin', or is not positive; if lensEdge0 is set
                for another filter or does not give increasing edges.
        """

        nPixels = array.shape[0]
        assert array.shape == (nPixels, nPixels), f"Array must be square, got shape: {array.shape}"
        if stampRes is not None:
            if filterType != 'DSigma_lensing':
                raise ValueError(f"stampRes is implemented for 'DSigma_lensing' only, got {filterType}")
            if radDistanceUnits != 'arcmin':
                raise ValueError("stampRes is in arcmin and needs radDistanceUnits='arcmin'")
            if not stampRes > 0:
                raise ValueError(f'stampRes must be positive, got {stampRes}')
        if lensEdge0 is not None and filterType not in ('DSigma_lensing', 'Sigma_lensing'):
            raise ValueError(f"lensEdge0 applies to 'DSigma_lensing'/'Sigma_lensing' only, got {filterType}")

        # Allow callers to pass halo_abundance_target=None to request the default.
        if halo_abundance_target is None:
            halo_abundance_target = 5e-4

        # Load the halo catalog (always needed for haloPos in the stacking loop below).
        if use_subhalos:
            subhalos = self.loadSubHalos()
            # haloMass = subhalos['SubhaloMass']
            # Using stellar mass for subhalo selection and abundance matching, 
            # since it's more observationally relevant. This is only used if 
            # use_subhalos is True, otherwise we use the halo mass from the main halo catalog.
            haloMass = subhalos['SubhaloMStar'] 
            haloPos = subhalos['SubhaloPos']
        else:
            haloes = self.loadHalos()
            haloMass = haloes['GroupMass']
            haloPos = haloes['GroupPos']

        if halo_mask is None:
            # If halo_mask is not supplied, perform internal halo selection.
            if use_subhalos:
                if halo_mass_upper is not None:
                    # Pre-filter subhalos by their parent FoF group mass, then
                    # abundance-match within that restricted sample.
                    parent_haloes = self.loadHalos()
                    parent_mass = parent_haloes['GroupMass'][subhalos['SubhaloGrNr']]
                    valid = np.where(parent_mass <= halo_mass_upper)[0]
                    local_mask = select_halos(haloMass[valid], 'abundance',
                                             target_number=halo_abundance_target,
                                             Lbox=self.header['BoxSize'])
                    halo_mask = valid[local_mask]
                else:
                    halo_mask = select_halos(haloMass, 'abundance',
                                            target_number=halo_abundance_target,
                                            Lbox=self.header['BoxSize'])
            elif halo_mass_avg is None:
                # Use legacy selection method for backward compatibility
                warnings.warn("halo_mass_avg is None, using legacy halo selection method. This may lead to unexpected results. Please specify halo_mass_avg explicitly for consistent behavior.",
                            DeprecationWarning, stacklevel=2)
                halo_mask = select_halos(haloMass, 'binned', ind=2)
            else:
                halo_mask = select_halos(haloMass, 'massive',
                                        target_average_mass=halo_mass_avg,
                                        upper_mass_bound=halo_mass_upper)
        
        print(f'Number of halos selected: {halo_mask.shape[0]}')
        
        # Convert radDistance to pixels based on units
        if radDistanceUnits == 'kpc/h':
            kpcPerPixel = self.header['BoxSize'] / nPixels
            RadPixel = radDistance / kpcPerPixel
            pixelSize_true = kpcPerPixel
        elif radDistanceUnits == 'arcmin':
            if z is None:
                z = self.z
            # Calculate arcmin per pixel
            cosmo = FlatLambdaCDM(H0=100 * self.header['HubbleParam'], Om0=self.header['Omega0'], Tcmb0=2.7255 * u.K)
            # dA = cosmo.angular_diameter_distance(z).to(u.kpc).value
            # dA *= self.header['HubbleParam']  # Convert to kpc/h
            # theta_arcmin = np.degrees(self.header['BoxSize'] / dA) * 60
            theta_arcmin = comoving_to_arcmin(self.header['BoxSize'], z, cosmo=cosmo)
            arcminPerPixel = theta_arcmin / nPixels
            RadPixel = radDistance / arcminPerPixel
            pixelSize_true = arcminPerPixel
        else:
            raise ValueError(f"radDistanceUnits must be 'kpc/h' or 'arcmin', got: {radDistanceUnits}")
        
        # Set up filter function
        if filterType == 'cumulative':
            filterFunc = total_mass
        elif filterType == 'CAP':
            filterFunc = CAP
        elif filterType == 'ringring':
            filterFunc = CAP_ringring
        elif filterType == 'DSigma':
            filterFunc = delta_sigma_kernel
            # filterFunc = delta_sigma_ring
        elif filterType == 'upsilon':
            filterFunc = upsilon
        elif filterType == 'Sigma':
            filterFunc = sigma_ring
        elif filterType in ('DSigma_lensing', 'Sigma_lensing'):
            # Weights depend on each halo's sub-pixel position; built in the stacking loop.
            filterFunc = None
        elif filterType == 'DSigma_mccarthy':
            filterFunc = delta_sigma_mccarthy
            if radDistanceUnits != 'arcmin':
                raise ValueError('DSigma_mccarthy filter currently requires radDistanceUnits to be arcmin')
            if z is None:
                raise ValueError('DSigma_mccarthy filter requires a redshift z to be specified')
        else:
            raise NotImplementedError('Filter Type not implemented: ' + filterType)

        # Annulus width of the compensated filters, resolved once rather than
        # per halo. 0.75 arcmin is the f_gas paper convention: the DSigma
        # filter needs a slightly wider annulus than 0.5 to be stable at the
        # smallest radii. Resolved before the cutout is sized, which needs it.
        if dr is None:
            dr_filter = 0.75 if radDistanceUnits == 'arcmin' else 3 / RadPixel
        else:
            dr_filter = dr

        # Set up radial bins and cutout size
        radii = np.linspace(minRadius, maxRadius, numRadii)
        if filterType in ('CAP', 'ringring'):
            # Both CAP and CAP_ringring compare against an outer ring reaching
            # r*sqrt(2), so the cutout must extend that far. Without this,
            # 'ringring' got n_vir = maxRadius + 1 and the outer ring was clipped
            # by the square cutout for r > n_vir/sqrt(2) -- surviving only near
            # the diagonals, i.e. sampled anisotropically rather than as a full
            # annulus. The renormalisation inside the filter hides it, so the
            # symptom was a quietly biased profile at the largest radii.
            n_vir = int(np.ceil(np.sqrt(2) * maxRadius)) + 1
        elif filterType in ('DSigma', 'upsilon', 'Sigma'):
            # The compensated kernels subtract an annulus reaching r + dr, the
            # 'Sigma' ring is that annulus, and 'upsilon' also evaluates one at
            # r0, so the cutout must reach the
            # outermost annulus edge. Sizing it on radii.max() alone clipped
            # that annulus whenever its edge overshot the square cutout by more
            # than a pixel, silently dropping its pixels near the x/y axes.
            # Whenever the edge already fell inside the old int(radii.max() + 1)
            # bound, the value below is that same integer, so the cutout (and
            # the result) is unchanged.
            r_outer = radii.max() + dr_filter
            if filterType == 'upsilon':
                r_outer = max(r_outer, r0 + dr_filter)
            n_vir = int(r_outer + 1)
        elif filterType in ('DSigma_lensing', 'Sigma_lensing'):
            # Lensing bins: edges whose geometric means are the stacking radii, as the
            # DESI x HSC 'convert_arcmin' bins are built. The cutout must contain the
            # outer edge around the halo, which sits up to a pixel off the cutout centre.
            lens_edges = bins_from_geomean_monotonic(radii, bins0=lensEdge0, pick='geom')[0]
            if numRadii < 3 or not np.isfinite(lens_edges[-1]) or lens_edges[-1] > 1.5 * radii.max():
                raise ValueError(f'{filterType} needs >= 3 radii whose geometric-mean bins stay near '
                                 f'maxRadius; got edges {lens_edges}')
            n_vir = int(np.ceil(lens_edges[-1] + 2.0 / RadPixel))
        else:
            n_vir = int(radii.max() + 1)  # number of virial radii to cutout

        # 'upsilon' takes a reference radius on top of the compensated kernel;
        # 'DSigma' does not accept the keyword at all.
        filter_extra = {'r0': r0} if filterType == 'upsilon' else {}

        if filterType in ('DSigma_lensing', 'Sigma_lensing'):
            # Weights in true units (pixelSize_true per pixel, edges scaled by radDistance),
            # so the output is mass per true unit area like delta_sigma_kernel's. They are
            # built for N_OFF x N_OFF classes of the halo's sub-pixel position (residual
            # offset <= half a class, 1/8 pixel) and cached per class.
            lens_weight_func = (delta_sigma_lensing_weights if filterType == 'DSigma_lensing'
                                else sigma_lensing_weights)
            N_OFF = 4
            lens_half = int(round(n_vir * RadPixel))   # as cutout_2d_periodic rounds it
            lens_weights = {}
            box_pixel = self.header['BoxSize'] / nPixels

        if stampRes is not None:
            # ThumbStack-like stamps: one grid for every halo, centred on the halo itself (no offset classes).
            # The interpolated values are mass per map pixel, so the weights (per true unit
            # area, on stampRes pixels) are scaled by the stamp-to-map pixel area ratio.
            stamp_half = int(np.ceil(lens_edges[-1] * radDistance / stampRes)) + 1
            stamp_step = stampRes / pixelSize_true          # stamp spacing in map pixels
            stamp_weights = delta_sigma_lensing_weights(
                stamp_half, stampRes, lens_edges * radDistance) * stamp_step**2

        # Do stacking
        profiles = []
        for j, haloID in enumerate(halo_mask):
            # Get halo position for the specified projection
            if projection == 'xy':
                haloPos_2D = haloPos[haloID, :2]
            elif projection == 'xz':
                haloPos_2D = haloPos[haloID, [0, 2]]
            elif projection == 'yz':
                haloPos_2D = haloPos[haloID, 1:]
            else:
                raise NotImplementedError('Projection type not implemented: ' + projection)
            
            if stampRes is not None:
                stamp = SimulationStacker.interpolated_stamp(array, haloPos_2D / box_pixel,
                                                             stamp_step, stamp_half)
                profiles.append(np.tensordot(stamp_weights, stamp, axes=([1, 2], [0, 1])))
                continue

            # Convert halo position to pixel coordinates
            if radDistanceUnits == 'kpc/h':
                haloLoc = np.round(haloPos_2D / (self.header['BoxSize'] / nPixels)).astype(int)
            else:  # arcmin units
                haloLoc = np.round(haloPos_2D / (self.header['BoxSize'] / nPixels)).astype(int)
            
            # Create cutout and radial distance grid
            cutout = SimulationStacker.cutout_2d_periodic(array, haloLoc, n_vir*RadPixel)
            rr = SimulationStacker.radial_distance_grid(cutout, (-n_vir, n_vir))
            
            
            if filterType == 'DSigma_mccarthy':
                # Use the Delta Sigma filter from Ian McCarthy et al. 2024
                # pass
                if radDistanceUnits != 'arcmin':
                    raise ValueError('DSigma_mccarthy filter currently requires radDistanceUnits to be arcmin')
                radii, profile, _ = delta_sigma_mccarthy(cutout, rr, pixel_scale_arcmin=pixelSize, z=z, # type: ignore
                                                         cosmo=cosmo, rmin_theta=minRadius, rmax_theta=maxRadius, n_rbins=numRadii)
            elif filterType in ('DSigma_lensing', 'Sigma_lensing'):
                # Maps bin pixel i over [i d, (i+1) d) (mapMaker, binned_statistic_2d over
                # [0, BoxSize]), so the cutout's central pixel haloLoc is centred at
                # (haloLoc + 0.5) d and the halo lies in [-d, 0) per axis from it.
                rel = haloPos_2D / box_pixel - haloLoc - 0.5          # pixels, in [-1, 0)
                cls = tuple(np.clip(np.floor((rel + 1.0) * N_OFF).astype(int), 0, N_OFF - 1))
                if cls not in lens_weights:
                    centre = (-1.0 + (np.asarray(cls) + 0.5) / N_OFF) * pixelSize_true
                    lens_weights[cls] = lens_weight_func(
                        lens_half, pixelSize_true, lens_edges * radDistance, offset=tuple(centre))
                if cutout.shape != lens_weights[cls].shape[1:]:
                    raise ValueError(f'cutout {cutout.shape} does not match the {filterType} '
                                     f'weights {lens_weights[cls].shape[1:]}')
                profile = np.tensordot(lens_weights[cls], cutout, axes=([1, 2], [0, 1]))
            elif filterType in ('DSigma', 'upsilon', 'Sigma'):
                # TODO: This does not work with stackField for some reason. (I think fixed?)
                # 'upsilon' is the same compensated kernel plus the
                # (r0/R)^2 * DSigma(r0) reference term, so it needs the same dr
                # and the same physical pixel area. Routing it through the
                # generic branch below would silently fall back to
                # filters.upsilon's defaults (dr=0.5, r0=1.0, pixel_size=1.0),
                # which is a different filter from the one specified in
                # docs/cross_corr/filter_specification.md. 'Sigma' is that same
                # annulus on its own, so it takes the same dr and pixel area.
                profile = []
                for rad in radii:
                    # TODO: pixel_size unit conversions!! Important
                    # filt_result = filterFunc(cutout, rr, rad, pixel_size=1.)  # type: ignore
                    filt_result = filterFunc(cutout, rr, rad, dr=dr_filter, pixel_size=pixelSize_true, **filter_extra)  # type: ignore
                    profile.append(filt_result)

                profile = np.array(profile)
            else:
                
                # Apply filters at each radius
                profile = []
                for rad in radii:
                    # TODO: pixel_size here is placeholder. Carefully check units!
                    filt_result = filterFunc(cutout, rr, rad, pixel_size=1.) # type: ignore
                    profile.append(filt_result)
                
                profile = np.array(profile)
            
            profiles.append(profile)
            
        profiles = np.array(profiles).T

        # if filterType == 'CAP':
        #     # Post-process CAP profiles to convert to physical units
        #     radii_CAP = np.linspace(minRadius, maxRadius, 25)
        #     cap_profiles = CAP_from_mass(radii_CAP, radii, profiles.mean(axis=1))
        #     return radii_CAP, cap_profiles
        # if filterType == 'DSigma':
        #     # Post-process DSigma profiles to convert to physical units
        #     # radii_DSigma = np.linspace(minRadius, maxRadius, 9)
        #     dsigma_profiles = DSigma_from_mass(radii, radii, profiles)
        #     return radii, dsigma_profiles
        
        return radii, profiles

    # Other util functions:

    @staticmethod
    def interpolated_stamp(array, position, step, half):
        """Bilinear samples of a periodic map on a square grid centred on a position.

        This is ThumbStack's cutout: the map is sampled on a grid centred on each
        object, interpolating linearly between pixel values. Pixel i spans [i, i + 1) in pixel
        units and its value sits at the pixel centre i + 1/2, as in maps binned with
        binned_statistic_2d (mapMaker).

        Args:
            array (np.ndarray): 2D periodic map.
            position (array-like): (row, column) position of the grid centre, in map pixels.
            step (float): Grid spacing, in map pixels.
            half (int): Half-width of the grid in grid points; the grid is (2*half+1)^2.

        Returns:
            np.ndarray: (2*half+1, 2*half+1) samples, first axis along the map rows.
        """
        k = np.arange(-half, half + 1) * step
        rows = np.broadcast_to(position[0] - 0.5 + k[:, None], (k.size, k.size))
        cols = np.broadcast_to(position[1] - 0.5 + k[None, :], (k.size, k.size))
        return map_coordinates(array, [rows, cols], order=1, mode='grid-wrap')

    @staticmethod
    def cutout_2d_periodic(array, center, length):
        """Extract a square cutout from a 2D array with periodic boundary conditions.

        Args:
            array (np.ndarray): 2D input array.
            center (tuple): (x, y) center pixel coordinates for the cutout.
            length (float or int): Half-width of the cutout in pixels.
                Rounded to the nearest integer.

        Returns:
            np.ndarray: Square cutout, shape (2*length+1, 2*length+1).
        """
        length = int(round(length))
        x, y = center
        size = 2 * length + 1
    
        # Generate index ranges with wrapping
        row_indices = [(x + i) % array.shape[0] for i in range(-length, length + 1)]
        col_indices = [(y + j) % array.shape[1] for j in range(-length, length + 1)]
    
        # Use np.ix_ to create a 2D index grid
        cutout = array[np.ix_(row_indices, col_indices)]
    
        return cutout
    
    @staticmethod
    def radial_distance_grid(array, bounds):
        """Create a 2D radial distance grid centred at (0, 0) in physical coordinates.

        Args:
            array (np.ndarray): 2D array whose shape (rows, cols) defines the
                grid resolution (only shape is used).
            bounds (tuple): (xy_min, xy_max) physical coordinate range applied
                equally to both axes (e.g. in kpc/h or virial radii).

        Returns:
            np.ndarray: 2D array of radial distances from (0, 0), same shape
                as array.
        """
        rows, cols = array.shape
        xy_min, xy_max = bounds
    
        # Generate coordinate values for each axis
        x_coords = np.linspace(xy_min, xy_max, cols)
        y_coords = np.linspace(xy_min, xy_max, rows)
    
        # Create meshgrid of coordinates
        X, Y = np.meshgrid(x_coords, y_coords)
    
        # Calculate distances from the center (0,0)
        radial_distances = np.sqrt(X**2 + Y**2)
        
        return radial_distances
    

    
    # Some tools for file handling and loading:

    def snapPath(self, chunkNum=0, pathOnly=False):
        """Get the snapshot file path for the current simulation.

        Args:
            chunkNum (int, optional): Chunk number for multi-file snapshots
                (IllustrisTNG only). Defaults to 0.
            pathOnly (bool, optional): If True, return only the directory path.
                Defaults to False.

        Returns:
            str: Full path to the snapshot HDF5 file, or directory if pathOnly.
        """
        return snap_path(self.simPath, self.snapshot, self.simType, 
                        sim_name=self.sim, feedback=self.feedback, 
                        chunk_num=chunkNum, path_only=pathOnly)

    def loadHalos(self):
        """Load the FoF halo catalogue for the current simulation and snapshot.

        Returns:
            dict: Halo catalogue with keys 'GroupMass' (FoF total mass in
                M_sun/h, the quantity halo selection runs on), 'GroupPos'
                (kpc/h, shape (nHalos, 3)), 'GroupRad' (R200m in kpc/h), and
                the spherical-overdensity diagnostics 'GroupMass_m200m',
                'GroupMass_m200c' and 'GroupMass_TopHat' (M_sun/h, NaN where
                the catalogue did not compute them, and None for the
                definitions SIMBA does not record). See
                :func:`loadIO.load_halos` for the definitions, the per-suite
                sources and the measured missing fractions.
        """
        return load_halos(self.simPath, self.snapshot, self.simType, 
                         sim_name=self.sim, header=self.header)
    
    def loadSubHalos(self):
        """Load the subhalo catalogue for the current simulation and snapshot.

        Returns:
            dict: Subhalo catalogue with keys 'SubhaloMass' (M_sun/h),
                'SubhaloPos' (kpc/h, shape (nSubhalos, 3)), 'SubhaloGrNr',
                and 'SubhaloMStar' (M_sun/h).
        """
        return load_subhalos(self.simPath, self.snapshot, self.simType, 
                            sim_name=self.sim, header=self.header)

    def loadSubsets(self, pType, keys=None):
        """Load particle data for the specified type from the full snapshot.

        Args:
            pType (str): Particle type, e.g. 'gas', 'DM', 'Stars', 'BH'.
            keys (list, optional): Specific fields to load, e.g.
                ['Coordinates', 'Masses']. Defaults to None (uses defaults
                from loadIO based on pType).

        Returns:
            dict: Particle data arrays keyed by field name.
        """
        return load_subsets(self.simPath, self.snapshot, self.simType, pType,
                           sim_name=self.sim, feedback=self.feedback, header=self.header, keys=keys)

    def loadSubset(self, pType, snapPath, keys=None):
        """Load particle data for the specified type from a specific snapshot file.

        Args:
            pType (str): Particle type, e.g. 'gas', 'DM', 'Stars', 'BH'.
            snapPath (str): Full path to the snapshot HDF5 file.
            keys (list, optional): Specific fields to load. Defaults to None
                (uses ['Coordinates', 'Masses']).

        Returns:
            dict: Particle data arrays keyed by field name.
        """
        return load_subset(self.simPath, self.snapshot, self.simType, pType, snapPath,
                          header=self.header, keys=keys, sim_name=self.sim)

    def loadData(self, pType, nPixels=None, projection='xy', type='field',
                 mask=False, maskRad=3.0, base_path=None, dim='2D'):
        """Load a cached field or map from file.

        Args:
            pType (str): Particle type identifier.
            nPixels (int, optional): Number of pixels per side. Defaults to
                self.nPixels.
            projection (str, optional): Projection direction, one of
                ['xy', 'xz', 'yz']. Defaults to 'xy'.
            type (str, optional): Data type, one of ['field', 'map'].
                Defaults to 'field'.
            mask (bool, optional): If True, load the masked version.
                Defaults to False.
            maskRad (float, optional): Mask radius scale used in filename.
                Defaults to 3.0.
            base_path (str, optional): Base directory for cached files.
                Defaults to None (uses /pscratch/ default).
            dim (str, optional): Dimensionality, one of ['2D', '3D'].
                Defaults to '2D'.

        Returns:
            np.ndarray: Cached field or map.

        Raises:
            ValueError: If the file does not exist.
        """
        if nPixels is None:
            nPixels = self.nPixels
        if base_path is None:
            base_path = self.base_path
        return load_data(self.simType, self.sim, self.snapshot,
                         self.feedback, pType, nPixels, projection, type,
                         mask=mask, maskRad=maskRad, base_path=base_path, dim=dim,
                         ea_correction=self.ea_correction)



    # ------------------------------------------------------------------ #
    # Power spectrum and baryon suppression                               #
    # ------------------------------------------------------------------ #

    def get_field_baryon_suppression(self, grid=512, save=False, load=False,
                                     threads=1, base_path=None):
        """Compute baryon suppression in 3D using power spectrum and correlation functions.

        Uses the DM field from the hydro simulation as a proxy for the
        dark-matter-only (DMO) reference — an approximation relative to using
        a paired DMO run.  The suppression proxy is P_tot(k) / P_dm(k).

        Args:
            grid (int): Grid resolution for the 3D density field (grid^3 voxels).
                Defaults to 512.
            save (bool): If True, saves the results dict to an .npz file.
                Defaults to False.
            load (bool): If True, tries to load cached results before computing.
                Defaults to False.
            threads (int): Number of threads for power spectrum calculation.
                Defaults to 1; set higher (e.g. 32) in SLURM jobs.
            base_path (str, optional): Base directory for cache files.
                Defaults to None (uses /pscratch/ convention).

        Returns:
            dict: Keys and values:
                - 'k'         : wavenumber array (h/Mpc)
                - 'P_dm'      : DM auto power spectrum P_dm(k)
                - 'P_tot'     : total matter auto power spectrum P_tot(k)
                - 'PX_dm_tot' : cross power spectrum P_dm×tot(k)
                - 'r'         : comoving separation array (Mpc/h)
                - 'X_dm'      : DM auto correlation function ξ_dm(r)
                - 'X_tot'     : total matter auto correlation function ξ_tot(r)
                - 'XX_dm_tot' : DM×total cross correlation function ξ_dm×tot(r)

        Notes:
            Suppression proxy: SP(k) ≈ P_tot(k) / P_dm(k).
            The cross-correlation coefficient is R(k) = PX_dm_tot / sqrt(P_dm * P_tot).
            BoxSize is converted from kpc/h (simulation header) to Mpc/h so that
            k is in h/Mpc, consistent with paper conventions.

        Raises:
            ImportError: If Pylians (Pk_library / MAS_library) is not installed.
        """
        if not HAS_PK_LIBRARY:
            raise ImportError(
                "Pylians (Pk_library / MAS_library) is required. "
                "Install with: pip install Pylians3"
            )

        if load:
            try:
                return self.load_pk_results(grid, base_path=base_path)
            except (FileNotFoundError, ValueError) as e:
                print(e)
                print("Computing power spectrum instead...")

        # BoxSize in Mpc/h (header stores kpc/h)
        BoxSize = self.header['BoxSize'] / 1000.0

        print(f"Computing 3D density fields at grid resolution {grid}^3...")

        print("Computing DM field...")
        field_dm = self.makeField('DM', nPixels=grid, save=True, load=True, dim='3D')

        print("Computing total matter field...")
        field_tot = self.makeField('total', nPixels=grid, save=True, load=True, dim='3D')

        print("Converting to overdensity fields...")
        delta_dm = field_dm / np.mean(field_dm, dtype=np.float64) - 1.0
        delta_tot = field_tot / np.mean(field_tot, dtype=np.float64) - 1.0

        print("Computing power spectra...")
        k, P_dm = self._compute_pk_3D(delta_dm, None, BoxSize, grid, threads)
        _, P_tot = self._compute_pk_3D(delta_tot, None, BoxSize, grid, threads)
        kX, PX_dm_tot = self._compute_pk_3D(delta_dm, delta_tot, BoxSize, grid, threads)

        print("Computing correlation functions...")
        r, X_dm = self._compute_corr_3D(delta_dm, None, BoxSize, grid, threads)
        _, X_tot = self._compute_corr_3D(delta_tot, None, BoxSize, grid, threads)
        rX, XX_dm_tot = self._compute_corr_3D(delta_dm, delta_tot, BoxSize, grid, threads)

        results = {
            'k': k,
            'P_dm': P_dm,
            'P_tot': P_tot,
            'PX_dm_tot': PX_dm_tot,
            'r': r,
            'X_dm': X_dm,
            'X_tot': X_tot,
            'XX_dm_tot': XX_dm_tot,
        }

        if save:
            self.save_pk_results(results, grid, base_path=base_path)

        return results

    def _compute_pk_3D(self, field, field_b=None, BoxSize=205.0, grid=512, threads=1):
        """Compute the 3D power spectrum (auto or cross) for a density contrast field.

        Args:
            field (np.ndarray): Primary overdensity field, shape (grid, grid, grid).
            field_b (np.ndarray, optional): Secondary overdensity field for cross
                power spectrum. If None, computes auto power spectrum of field.
            BoxSize (float): Physical box size in Mpc/h. Defaults to 205.0 (TNG300-1).
            grid (int): Grid resolution. Defaults to 512.
            threads (int): Number of threads. Defaults to 1.

        Returns:
            tuple: (k, Pk) — wavenumber array (h/Mpc) and power spectrum (Mpc/h)^3,
                truncated at the Nyquist frequency.
        """
        assert field.ndim == 3, "Input field must have shape (N, N, N)"

        MAS = 'TSC'  # must match makeField(dim='3D'), which uses tsc_parallel
        axis = 0
        k_nyq = np.pi * grid / BoxSize

        field = field.astype(np.float32)

        if field_b is None:
            Pk3D = PKL.Pk(field, BoxSize, axis=axis, MAS=MAS, threads=threads, verbose=False)
            k = Pk3D.k3D
            Pk_val = Pk3D.Pk[:, 0]
        else:
            field_b = field_b.astype(np.float32)
            XPk3D = PKL.XPk([field, field_b], BoxSize, axis=axis, MAS=[MAS, MAS], threads=threads)
            k = XPk3D.k3D
            Pk_val = XPk3D.XPk[:, 0, 0]

        mask = k <= k_nyq
        return k[mask], Pk_val[mask]

    def _compute_corr_3D(self, field, field_b=None, BoxSize=205.0, grid=512, threads=1):
        """Compute the 3D correlation function (auto or cross) for a density contrast field.

        Args:
            field (np.ndarray): Primary overdensity field, shape (grid, grid, grid).
            field_b (np.ndarray, optional): Secondary overdensity field for cross
                correlation. If None, computes auto correlation of field.
            BoxSize (float): Physical box size in Mpc/h. Defaults to 205.0 (TNG300-1).
            grid (int): Grid resolution. Defaults to 512.
            threads (int): Number of threads. Defaults to 1.

        Returns:
            tuple: (r, xi) — comoving separation array (Mpc/h) and correlation function,
                limited to r <= BoxSize.
        """
        assert field.ndim == 3, "Input field must have shape (N, N, N)"

        MAS = 'TSC'  # must match makeField(dim='3D'), which uses tsc_parallel
        axis = 0

        field = field.astype(np.float32)

        if field_b is None:
            CF = PKL.Xi(field, BoxSize, MAS, axis, threads)
            r = CF.r3D
            xi = CF.xi[:, 0]
        else:
            field_b = field_b.astype(np.float32)
            CCF = PKL.XXi(field, field_b, BoxSize, axis=axis, MAS=[MAS, MAS], threads=threads)
            r = CCF.r3D
            xi = CCF.xi[:, 0]

        mask = r <= BoxSize
        return r[mask], xi[mask]

    def _pk_results_path(self, grid, base_path=None):
        """Return the Path for a cached power spectrum results file.

        Args:
            grid (int): Grid resolution used when computing the power spectrum.
            base_path (str, optional): Override for the base data directory.

        Returns:
            pathlib.Path: Full path to the .npz file.
        """
        from pathlib import Path
        if base_path is None:
            base_path = self.base_path
        if self.simType in ('SIMBA', 'FLAMINGO'):
            # Both suites have feedback variants, included in the filename
            fname = f'{self.sim}_{self.feedback}_{self.snapshot}_Pk_{grid}.npz'
        else:
            fname = f'{self.sim}_{self.snapshot}_Pk_{grid}.npz'
        return Path(base_path) / self.simType / 'products' / '3D' / fname

    def save_pk_results(self, results, grid, base_path=None):
        """Save power spectrum results dict to a .npz file.

        Args:
            results (dict): Dict returned by get_field_baryon_suppression.
            grid (int): Grid resolution — used to construct the filename.
            base_path (str, optional): Override for the base data directory.
        """
        path = self._pk_results_path(grid, base_path=base_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **results)
        print(f'Saved power spectrum results to: {path}')

    def load_pk_results(self, grid, base_path=None):
        """Load cached power spectrum results from a .npz file.

        Args:
            grid (int): Grid resolution — used to construct the filename.
            base_path (str, optional): Override for the base data directory.

        Returns:
            dict: Power spectrum results (same keys as get_field_baryon_suppression).

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = self._pk_results_path(grid, base_path=base_path)
        if not path.exists():
            raise FileNotFoundError(
                f"No cached power spectrum found at '{path}'. "
                "Run get_field_baryon_suppression(save=True) first."
            )
        data = np.load(path)
        return {k: data[k] for k in data.files}


if __name__ == "__main__":
    pass