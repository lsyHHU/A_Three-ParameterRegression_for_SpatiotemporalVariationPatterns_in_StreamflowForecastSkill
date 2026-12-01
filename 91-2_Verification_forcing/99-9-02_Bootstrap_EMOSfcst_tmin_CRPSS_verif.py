#%%
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import xarray as xr


"""
Issuetime-bootstrap CRPSS for ECMWF EMOS precipitation forecasts.

Bootstrap design
----------------
1. The bootstrap unit is issuetime.
2. All common issuetimes from 2010-2013 are pooled without separating seasons.
3. The same bootstrap issuetime indices are reused for:
   - all 7 accumulation time scales;
   - all 54 lead/verification-target combinations;
   - all CAMELS basins.
4. CRPS is first calculated for each individual issuetime. Bootstrap CRPSS is
   then calculated from the resampled mean CRPS values:

       CRPSS = 1 - mean(CRPS_fcst) / mean(CRPS_clima)

Output
------
crpss_bootstrap dimensions:
    bootstrap, skill_point, basin_id

where skill_point = 54 = 30 + 10 + 6 + 4 + 2 + 1 + 1.
"""


# ============================================================
# 1. Basic configuration
# ============================================================

tscale_list = [
    'daily', '3days', '5days', 'weekly',
    'biweekly', '3weeks', '4weeks'
]

lead_name_list = [
    '30lead', '10lead', '6lead', '4lead',
    '2lead', '1lead', '1lead'
]

lead_list_list = [
    [f'day-{i}' for i in range(1, 31)],
    [f'3days-{i}' for i in range(1, 11)],
    [f'5days-{i}' for i in range(1, 7)],
    [f'week-{i}' for i in range(1, 5)],
    [f'2weeks-{i}' for i in range(1, 3)],
    [f'3weeks-{i}' for i in range(1, 2)],
    [f'4weeks-{i}' for i in range(1, 2)],
]

acc_days_dict = {
    'daily': 1,
    '3days': 3,
    '5days': 5,
    'weekly': 7,
    'biweekly': 14,
    '3weeks': 21,
    '4weeks': 28,
}

# Issuetime years used for the bootstrap analysis.
years = np.arange(2010, 2014)

# Input paths.
basin_csv_path = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '00_CAMELS_dataset_precessing/guage_coords.csv'
)

fcst_dir = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '98_EMOS_Results/00_nc_After_Schaake_Shuffle/'
)

obs_dir = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '000_npy/camels/'
)

clima_dir = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '01_CAMELS_obs_clima_100mem_nc/'
)

# Output path.
savedir = (
    '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/'
    '99_Results/91-2_Verification_forcing/'
    '99-9-02_Bootstrap_EMOSfcst_tmin_CRPSS/'
)
os.makedirs(savedir, exist_ok=True)

# Bootstrap settings.
n_boot = 1000
random_seed = 20260609

# Parallel and memory settings.
n_proc = int(os.environ.get('SLURM_CPUS_PER_TASK', 8))
basin_chunk_size = 25
lead_batch_size = 2
boot_block_size = 20

# At least this many valid resampled issuetimes are needed for CRPSS.
min_valid_samples = 2

# Observation time coordinate corresponding to axis 1 of the .npy files.
obs_start_date = '1985-01-01'
obs_end_date = '2014-07-31'

# False reproduces the usual empirical-ensemble CRPS used by standard CRPS
# implementations. Set True only when you intentionally want fair CRPS.
use_fair_crps = False


# ============================================================
# 2. Path and metadata utilities
# ============================================================

def get_fcst_path(tscale, lead_name):
    return os.path.join(
        fcst_dir,
        f'ECMWFemosfcst_{tscale}_{lead_name}_meanTmin_2010-2013_Shuffled.nc'
    )


def get_clima_path(tscale, lead_name):
    return os.path.join(
        clima_dir,
        f'CAMELSclima_{tscale}_{lead_name}_meanTmin_2010-2013.nc'
    )


def get_obs_path(tscale):
    return os.path.join(obs_dir, f'obs_forcing_fcst_{tscale}.npy')


def get_member_dim(da):
    """Return the ensemble/member dimension name."""
    for dim in ['number', 'ens', 'member', 'ensemble']:
        if dim in da.dims:
            return dim

    raise ValueError(
        f'Cannot identify ensemble/member dimension. Available dims: {da.dims}'
    )


def make_skill_metadata():
    """Create metadata for all 54 lead-accumulation skill points."""
    records = []
    point = 0

    for tscale, lead_name, leads in zip(
        tscale_list, lead_name_list, lead_list_list
    ):
        acc_days = acc_days_dict[tscale]

        for i, lead in enumerate(leads, start=1):
            start_day = (i - 1) * acc_days + 1
            end_day = i * acc_days
            horizon_center = (start_day + end_day) / 2.0

            records.append({
                'skill_point': point,
                'skill_name': f'{tscale}_{lead}',
                'tscale': tscale,
                'lead_name': lead_name,
                'lead': lead,
                'lead_index': i,
                'acc_days': acc_days,
                'start_day': start_day,
                'end_day': end_day,
                'horizon_center': horizon_center,
            })
            point += 1

    return pd.DataFrame(records)


def get_common_issuetime():
    """
    Find issuetimes shared by every forecast and climatology file.

    The observation .npy files use one continuous daily time axis, so their
    available time range is also enforced here. Restricting all time scales to
    one common issuetime array allows the same bootstrap indices to be reused
    for all 54 skill points.
    """
    common = None
    obs_full_time = pd.date_range(obs_start_date, obs_end_date, freq='D').values

    for tscale, lead_name in zip(tscale_list, lead_name_list):
        fcst_da = xr.open_dataarray(get_fcst_path(tscale, lead_name))
        clima_da = xr.open_dataarray(get_clima_path(tscale, lead_name))

        try:
            fcst_time = fcst_da['issuetime']
            clima_time = clima_da['issuetime']

            fcst_time = fcst_time.where(
                (fcst_time.dt.year >= years.min())
                & (fcst_time.dt.year <= years.max()),
                drop=True,
            ).values

            clima_time = clima_time.where(
                (clima_time.dt.year >= years.min())
                & (clima_time.dt.year <= years.max()),
                drop=True,
            ).values

            this_common = np.intersect1d(fcst_time, clima_time)
            this_common = np.intersect1d(this_common, obs_full_time)

            common = (
                this_common
                if common is None
                else np.intersect1d(common, this_common)
            )
        finally:
            fcst_da.close()
            clima_da.close()

    if common is None or len(common) < min_valid_samples:
        n_found = 0 if common is None else len(common)
        raise ValueError(
            f'Only {n_found} common issuetimes were found across input files.'
        )

    return np.sort(common)


def make_bootstrap_indices(ntime):
    """Generate one common set of issuetime-bootstrap indices."""
    if ntime < min_valid_samples:
        raise ValueError(
            f'At least {min_valid_samples} issuetimes are required, got {ntime}.'
        )

    rng = np.random.default_rng(random_seed)
    return rng.integers(
        0,
        ntime,
        size=(n_boot, ntime),
        dtype=np.int32,
    )


def split_basin_chunks(basin_ids, chunk_size):
    """Return basin chunks together with their integer positions."""
    chunks = []

    for i0 in range(0, len(basin_ids), chunk_size):
        i1 = min(i0 + chunk_size, len(basin_ids))
        chunks.append((i0, i1, basin_ids[i0:i1]))

    return chunks


# ============================================================
# 3. CRPS and bootstrap calculations
# ============================================================

def ensemble_crps(ensemble, obs, fair=False):
    """
    Calculate CRPS for every sample using an ensemble forecast.

    Parameters
    ----------
    ensemble : ndarray
        Shape [ntime, nmember, nlead, nbasin].
    obs : ndarray
        Shape [ntime, nlead, nbasin].
    fair : bool
        False: empirical-ensemble CRPS.
        True: fair CRPS estimator.

    Returns
    -------
    crps : ndarray
        Shape [ntime, nlead, nbasin].

    Notes
    -----
    The sorted-ensemble identity is used, avoiding construction of an
    nmember x nmember pairwise-difference matrix.
    """
    ensemble = np.asarray(ensemble, dtype=np.float32)
    obs = np.asarray(obs, dtype=np.float32)

    if ensemble.ndim != 4:
        raise ValueError(
            'ensemble must have dimensions [ntime, nmember, nlead, nbasin].'
        )

    expected_obs_shape = (
        ensemble.shape[0],
        ensemble.shape[2],
        ensemble.shape[3],
    )
    if obs.shape != expected_obs_shape:
        raise ValueError(
            f'obs shape {obs.shape} is incompatible with ensemble shape '
            f'{ensemble.shape}. Expected {expected_obs_shape}.'
        )

    finite_member = np.isfinite(ensemble)
    member_count = finite_member.sum(axis=1).astype(np.int32)
    obs_valid = np.isfinite(obs)

    # First CRPS term: ensemble mean absolute error against observation.
    abs_error_sum = np.where(
        finite_member & obs_valid[:, None, :, :],
        np.abs(ensemble - obs[:, None, :, :]),
        0.0,
    ).sum(axis=1, dtype=np.float64)

    term1 = np.divide(
        abs_error_sum,
        member_count,
        out=np.full(obs.shape, np.nan, dtype=np.float64),
        where=(member_count > 0) & obs_valid,
    )

    # Second CRPS term derived from sorted ensemble members.
    # NaNs are moved to the end and excluded using member_count.
    ensemble_for_sort = np.where(finite_member, ensemble, np.inf)
    ensemble_sorted = np.sort(ensemble_for_sort, axis=1)

    nmember_max = ensemble.shape[1]
    rank = np.arange(1, nmember_max + 1, dtype=np.float64).reshape(
        1, nmember_max, 1, 1
    )

    count_expanded = member_count[:, None, :, :].astype(np.float64)
    valid_rank = rank <= count_expanded
    sorted_valid = np.where(valid_rank, ensemble_sorted, 0.0).astype(np.float64)

    rank_coefficient = 2.0 * rank - count_expanded - 1.0
    weighted_sorted_sum = np.sum(
        np.where(valid_rank, rank_coefficient * sorted_valid, 0.0),
        axis=1,
        dtype=np.float64,
    )

    if fair:
        denominator = member_count.astype(np.float64) * (
            member_count.astype(np.float64) - 1.0
        )
        valid_denominator = member_count >= 2
    else:
        denominator = member_count.astype(np.float64) ** 2
        valid_denominator = member_count >= 1

    term2 = np.divide(
        weighted_sorted_sum,
        denominator,
        out=np.full(obs.shape, np.nan, dtype=np.float64),
        where=valid_denominator & obs_valid,
    )

    crps = term1 - term2
    crps[~obs_valid | ~valid_denominator] = np.nan

    return crps.astype(np.float32)


def calc_bootstrap_crpss(
    fcst_crps,
    clima_crps,
    boot_indices,
    block_size=20,
    min_samples=2,
):
    """
    Calculate bootstrap CRPSS from per-issuetime CRPS arrays.

    Parameters
    ----------
    fcst_crps, clima_crps : ndarray
        Shape [ntime, nlead, nbasin].
    boot_indices : ndarray
        Shape [n_boot, ntime]. Indices refer to the full common issuetime array.

    Returns
    -------
    crpss_boot : ndarray
        Shape [n_boot, nlead, nbasin].
    """
    fcst_crps = np.asarray(fcst_crps, dtype=np.float32)
    clima_crps = np.asarray(clima_crps, dtype=np.float32)
    boot_indices = np.asarray(boot_indices, dtype=np.int32)

    if fcst_crps.shape != clima_crps.shape:
        raise ValueError('Forecast and climatology CRPS shapes do not match.')
    if fcst_crps.ndim != 3:
        raise ValueError(
            'fcst_crps and clima_crps must have shape [ntime, nlead, nbasin].'
        )
    if boot_indices.ndim != 2:
        raise ValueError('boot_indices must have shape [n_boot, ntime].')
    if boot_indices.shape[1] != fcst_crps.shape[0]:
        raise ValueError(
            f'Bootstrap sample length {boot_indices.shape[1]} does not match '
            f'CRPS time dimension {fcst_crps.shape[0]}.'
        )

    n_boot_local = boot_indices.shape[0]
    _, nlead, nbasin_local = fcst_crps.shape

    out = np.full(
        (n_boot_local, nlead, nbasin_local),
        np.nan,
        dtype=np.float32,
    )

    for ib0 in range(0, n_boot_local, block_size):
        ib1 = min(ib0 + block_size, n_boot_local)
        idx = boot_indices[ib0:ib1]

        # [bootstrap_block, issuetime, lead, basin]
        fcst_b = fcst_crps[idx, :, :]
        clima_b = clima_crps[idx, :, :]

        # Use exactly the same valid samples for numerator and denominator.
        valid = np.isfinite(fcst_b) & np.isfinite(clima_b)
        count = valid.sum(axis=1)

        fcst_sum = np.where(valid, fcst_b, 0.0).sum(
            axis=1,
            dtype=np.float64,
        )
        clima_sum = np.where(valid, clima_b, 0.0).sum(
            axis=1,
            dtype=np.float64,
        )

        fcst_mean = np.divide(
            fcst_sum,
            count,
            out=np.full(fcst_sum.shape, np.nan, dtype=np.float64),
            where=count > 0,
        )
        clima_mean = np.divide(
            clima_sum,
            count,
            out=np.full(clima_sum.shape, np.nan, dtype=np.float64),
            where=count > 0,
        )

        with np.errstate(divide='ignore', invalid='ignore'):
            crpss = 1.0 - fcst_mean / clima_mean

        invalid = (
            (count < min_samples)
            | (~np.isfinite(fcst_mean))
            | (~np.isfinite(clima_mean))
            | (clima_mean <= 0)
        )
        crpss[invalid] = np.nan

        out[ib0:ib1] = crpss.astype(np.float32)

    return out * 100.   # 转换为百分制


# ============================================================
# 4. Data loading and worker
# ============================================================

def get_observation_time_indices(common_issuetime):
    """Map common issuetimes to integer positions of the observation .npy."""
    obs_time = pd.date_range(obs_start_date, obs_end_date, freq='D')
    common_index = pd.DatetimeIndex(common_issuetime)
    positions = obs_time.get_indexer(common_index)

    if np.any(positions < 0):
        missing = common_index[positions < 0]
        raise ValueError(
            f'{len(missing)} common issuetimes are absent from observation time axis.'
        )

    return positions.astype(np.int32)


def worker_calculate_for_basin_chunk(args):
    """Calculate nonseasonal bootstrap CRPSS for one basin chunk."""
    (
        chunk_id,
        basin_start,
        basin_end,
        basin_subset,
        common_issuetime,
        obs_time_indices,
        boot_indices,
        skill_meta,
    ) = args

    n_basin_chunk = len(basin_subset)
    n_skill = len(skill_meta)

    crpss_chunk = np.full(
        (n_boot, n_skill, n_basin_chunk),
        np.nan,
        dtype=np.float32,
    )

    basin_integer_indices = np.arange(
        basin_start,
        basin_end,
        dtype=np.int32,
    )

    point0 = 0

    for tscale, lead_name, leads in zip(
        tscale_list, lead_name_list, lead_list_list
    ):
        fcst_da = xr.open_dataarray(get_fcst_path(tscale, lead_name))
        clima_da = xr.open_dataarray(get_clima_path(tscale, lead_name))
        obs_memmap = np.load(get_obs_path(tscale), mmap_mode='r')

        try:
            member_dim_fcst = get_member_dim(fcst_da)
            member_dim_clima = get_member_dim(clima_da)
            nlead = len(leads)

            if obs_memmap.ndim != 4:
                raise ValueError(
                    f'Observation file for {tscale} must have shape '
                    f'[basin, time, lead, variable], but got {obs_memmap.shape}.'
                )
            if obs_memmap.shape[0] < basin_end:
                raise ValueError(
                    f'Observation basin dimension {obs_memmap.shape[0]} is '
                    f'smaller than requested basin index {basin_end - 1}.'
                )
            if obs_memmap.shape[2] < nlead:
                raise ValueError(
                    f'Observation lead dimension {obs_memmap.shape[2]} is '
                    f'smaller than expected nlead={nlead} for {tscale}.'
                )

            for lead0 in range(0, nlead, lead_batch_size):
                lead1 = min(lead0 + lead_batch_size, nlead)
                lead_batch = leads[lead0:lead1]
                lead_integer_indices = np.arange(
                    lead0,
                    lead1,
                    dtype=np.int32,
                )

                # Observation: [basin, time, lead, variable] ->
                #              [time, lead, basin]
                obs_batch = np.asarray(
                    obs_memmap[
                        basin_integer_indices[:, None, None],
                        obs_time_indices[None, :, None],
                        lead_integer_indices[None, None, :],
                        1,      # TODO: 这里要注意修改，因为不同变量的索引不同！！！！！！
                    ],
                    dtype=np.float32,
                ).transpose(1, 2, 0)

                # Forecast ensemble: [time, member, lead, basin].
                fcst_batch_da = fcst_da.sel(
                    basin_id=basin_subset,
                    issuetime=common_issuetime,
                    lead=lead_batch,
                ).transpose(
                    'issuetime',
                    member_dim_fcst,
                    'lead',
                    'basin_id',
                )
                fcst_batch = fcst_batch_da.load().values.astype(
                    np.float32,
                    copy=False,
                )
                fcst_crps = ensemble_crps(
                    fcst_batch + 273.15,    # 转换为K进行计算
                    obs_batch + 273.15,
                    fair=use_fair_crps,
                )
                del fcst_batch, fcst_batch_da

                # Climatology ensemble: [time, member, lead, basin].
                clima_batch_da = clima_da.sel(
                    basin_id=basin_subset,
                    issuetime=common_issuetime,
                    lead=lead_batch,
                ).transpose(
                    'issuetime',
                    member_dim_clima,
                    'lead',
                    'basin_id',
                )
                clima_batch = clima_batch_da.load().values.astype(
                    np.float32,
                    copy=False,
                )
                clima_crps = ensemble_crps(
                    clima_batch + 273.15,
                    obs_batch + 273.15,
                    fair=use_fair_crps,
                )
                del clima_batch, clima_batch_da, obs_batch

                crpss_this = calc_bootstrap_crpss(
                    fcst_crps=fcst_crps,
                    clima_crps=clima_crps,
                    boot_indices=boot_indices,
                    block_size=boot_block_size,
                    min_samples=min_valid_samples,
                )

                skill_slice = slice(
                    point0 + lead0,
                    point0 + lead1,
                )
                crpss_chunk[:, skill_slice, :] = crpss_this

                del fcst_crps, clima_crps, crpss_this

                print(
                    f'Chunk {chunk_id}: {tscale}, '
                    f'leads {lead0 + 1}-{lead1} finished',
                    flush=True,
                )

            point0 += nlead

        finally:
            fcst_da.close()
            clima_da.close()
            del obs_memmap

    if point0 != n_skill:
        raise RuntimeError(
            f'Worker assembled {point0} skill points, expected {n_skill}.'
        )

    return basin_start, basin_end, crpss_chunk


# ============================================================
# 5. Saving reproducibility information
# ============================================================

def save_bootstrap_sampling_files(common_issuetime, boot_indices):
    """Save the common issuetime array and its bootstrap indices."""
    time_da = xr.DataArray(
        common_issuetime,
        coords={'issuetime': common_issuetime},
        dims=['issuetime'],
        name='common_issuetime',
        attrs={
            'description': (
                'Issuetimes shared by all forecast and climatology files '
                'and used in the nonseasonal bootstrap analysis.'
            ),
            'start_year': int(years.min()),
            'end_year': int(years.max()),
        },
    )
    time_da.to_netcdf(
        os.path.join(savedir, 'bootstrap_common_issuetime.nc')
    )

    idx_da = xr.DataArray(
        boot_indices,
        coords={
            'bootstrap': np.arange(n_boot, dtype=np.int32),
            'sample': np.arange(len(common_issuetime), dtype=np.int32),
        },
        dims=['bootstrap', 'sample'],
        name='bootstrap_issuetime_index',
        attrs={
            'description': (
                'Indices into bootstrap_common_issuetime.nc used for '
                'issuetime bootstrap.'
            ),
            'random_seed': random_seed,
            'bootstrap_unit': 'issuetime',
        },
    )
    idx_da.to_netcdf(
        os.path.join(savedir, 'bootstrap_issuetime_indices.nc')
    )


# ============================================================
# 6. Main program
# ============================================================

if __name__ == '__main__':

    # Basin IDs. Their row order is assumed to match axis 0 of the observation
    # .npy files, consistent with the original verification script.
    basin_df = pd.read_csv(basin_csv_path)
    basin_df['gauge_id'] = basin_df['gauge_id'].astype(str).str.zfill(8)
    basin_ids = basin_df['gauge_id'].values.astype(str)
    nbasin = len(basin_ids)

    # Metadata for the 54 response-surface points.
    skill_meta = make_skill_metadata()
    n_skill = len(skill_meta)
    metadata_path = os.path.join(
        savedir,
        'bootstrap_CRPSS_skill_point_metadata.csv',
    )
    skill_meta.to_csv(metadata_path, index=False)

    print(f'Number of basins: {nbasin}')
    print(f'Number of skill points: {n_skill}')

    # One common issuetime axis and one common bootstrap index matrix.
    common_issuetime = get_common_issuetime()
    obs_time_indices = get_observation_time_indices(common_issuetime)
    boot_indices = make_bootstrap_indices(len(common_issuetime))

    print(f'Number of common issuetimes: {len(common_issuetime)}')
    print(f'Number of bootstrap replicates: {n_boot}')
    print(f'Random seed: {random_seed}')

    save_bootstrap_sampling_files(common_issuetime, boot_indices)

    # Output array: [bootstrap, skill_point, basin]
    crpss_boot_all = np.full(
        (n_boot, n_skill, nbasin),
        np.nan,
        dtype=np.float32,
    )

    basin_chunks = split_basin_chunks(basin_ids, basin_chunk_size)
    tasks = []

    for chunk_id, (i0, i1, basin_subset) in enumerate(basin_chunks):
        tasks.append((
            chunk_id,
            i0,
            i1,
            basin_subset,
            common_issuetime,
            obs_time_indices,
            boot_indices,
            skill_meta,
        ))

    n_proc_eff = max(1, min(n_proc, len(tasks)))
    print(f'Number of basin chunks: {len(tasks)}')
    print(f'Using {n_proc_eff} processes')

    if n_proc_eff == 1:
        for task in tasks:
            i0, i1, crpss_chunk = worker_calculate_for_basin_chunk(task)
            crpss_boot_all[:, :, i0:i1] = crpss_chunk
            print(f'Collected basin chunk {i0}:{i1}', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_proc_eff) as executor:
            futures = [
                executor.submit(worker_calculate_for_basin_chunk, task)
                for task in tasks
            ]

            for future in as_completed(futures):
                i0, i1, crpss_chunk = future.result()
                crpss_boot_all[:, :, i0:i1] = crpss_chunk
                print(f'Collected basin chunk {i0}:{i1}', flush=True)

    crpss_boot_da = xr.DataArray(
        crpss_boot_all,
        coords={
            'bootstrap': np.arange(n_boot, dtype=np.int32),
            'skill_point': skill_meta['skill_point'].values.astype(np.int16),
            'basin_id': basin_ids,
            'skill_name': (
                'skill_point',
                skill_meta['skill_name'].values.astype(str),
            ),
            'tscale': (
                'skill_point',
                skill_meta['tscale'].values.astype(str),
            ),
            'lead': (
                'skill_point',
                skill_meta['lead'].values.astype(str),
            ),
            'lead_index': (
                'skill_point',
                skill_meta['lead_index'].values.astype(np.int16),
            ),
            'acc_days': (
                'skill_point',
                skill_meta['acc_days'].values.astype(np.int16),
            ),
            'start_day': (
                'skill_point',
                skill_meta['start_day'].values.astype(np.int16),
            ),
            'end_day': (
                'skill_point',
                skill_meta['end_day'].values.astype(np.int16),
            ),
            'horizon_center': (
                'skill_point',
                skill_meta['horizon_center'].values.astype(np.float32),
            ),
        },
        dims=['bootstrap', 'skill_point', 'basin_id'],
        name='crpss_bootstrap',
        attrs={
            'description': (
                'Nonseasonal issuetime-bootstrap CRPSS for ECMWF EMOS '
                'minimum air temperature forecasts.'
            ),
            'crpss_definition': (
                '1 - mean(forecast CRPS) / mean(climatology CRPS)'
            ),
            'bootstrap_unit': 'issuetime',
            'n_boot': n_boot,
            'random_seed': random_seed,
            'sample_period': (
                f'{int(years.min())}-{int(years.max())}, all months pooled'
            ),
            'same_indices_for_all_cases': (
                'The same bootstrap issuetime indices are used across all '
                'time scales, leads, and basins.'
            ),
            'crps_estimator': (
                'fair ensemble CRPS' if use_fair_crps
                else 'empirical ensemble CRPS'
            ),
            'minimum_valid_samples': min_valid_samples,
        },
    )

    outfile = os.path.join(
        savedir,
        f'ECMWFemosfcst_CAMELS_crpss_issuetimeBootstrap_'
        f'{n_boot}boot_54points_meanTmin_2010-2013.nc',
    )

    encoding = {
        'crpss_bootstrap': {
            'zlib': True,
            'complevel': 4,
            'dtype': 'float32',
        }
    }
    crpss_boot_da.to_netcdf(outfile, encoding=encoding)

    print(f'Done. Saved to: {outfile}')





# %%
