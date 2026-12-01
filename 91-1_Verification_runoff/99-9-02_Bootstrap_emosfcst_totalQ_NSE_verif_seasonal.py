# %%
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.append('/home/liusy')
from pyNMME import module_verification


"""
Seasonal issuetime-bootstrap NSE for different runoff forecast time scales and leads.

Season definition based on forecast issuetime month:
    cold: October-March
    warm: April-September

Main output:
    nse_boot_da dims = [season, bootstrap, skill_point, basin_id]
    where skill_point = 54 = 30 + 10 + 6 + 4 + 2 + 1 + 1.

Bootstrap design:
    - cold and warm seasons are bootstrapped independently;
    - within each season, the same bootstrap issuetime indices are reused for
      all time-scale/lead combinations and all basin chunks;
    - deterministic forecast used for NSE is the ensemble mean over the
      ens/number/member/ensemble dimension, when such a dimension exists.
"""

# ============================================================
# 1. Basic configuration
# ============================================================

tscale_list = ['daily', '3days', '5days', 'weekly', 'biweekly', '3weeks', '4weeks']
lead_name_list = ['30lead', '10lead', '6lead', '4lead', '2lead', '1lead', '1lead']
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

# The order here is also the order of the output season dimension.
season_list = ['cold', 'warm']
season_months_dict = {
    'cold': [10, 11, 12, 1, 2, 3],
    'warm': [4, 5, 6, 7, 8, 9],
}

years = np.arange(2010, 2014)

# Paths. Modify only here if your directory changes.
basin_csv_path = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/guage_coords.csv'
pred_root = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/02-2_LSTM_EMOSForcing_Fcst'
obs_dir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/00_CAMELS_dataset_precessing/camels_usgs_streamflow_mmd'
savedir = '/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Results/91-1_Verification_runoff/99-9-02_Bootstrap_emosfcst_totalQ_NSE_seasonal/'
os.makedirs(savedir, exist_ok=True)

# Bootstrap settings
n_boot = 1000
random_seed = 20260609
n_proc = 8             # adjust according to your machine
basin_chunk_size = 100 # smaller -> less memory per process; larger -> less I/O overhead
boot_block_size = 20   # smaller -> less memory per process; larger -> faster if memory allows


# ============================================================
# 2. Utility functions
# ============================================================

def get_pred_path(tscale):
    return f'{pred_root}/{tscale}/Output/q_pred/q_pred.nc'


def get_obs_path(tscale, lead_name):
    return f'{obs_dir}/camels_{tscale}_{lead_name}_totalQ_mmd_1980-2014.nc'


def get_ens_dim(da):
    """Return ensemble/member dimension name if it exists."""
    for dim in ['ens', 'number', 'member', 'ensemble']:
        if dim in da.dims:
            return dim
    return None


def get_common_issuetime():
    """
    Get the common issuetime across all tscales, forecast files and observation files.
    This ensures one bootstrap index array can be reused for all 54 skill points.
    """
    common = None

    for tscale, lead_name in zip(tscale_list, lead_name_list):
        q_pred = xr.open_dataarray(get_pred_path(tscale))
        q_obs = xr.open_dataarray(get_obs_path(tscale, lead_name))

        pred_time = q_pred['issuetime']
        obs_time = q_obs['issuetime']

        pred_time = pred_time.where(
            (pred_time.dt.year >= years.min()) & (pred_time.dt.year <= years.max()),
            drop=True,
        ).values
        obs_time = obs_time.where(
            (obs_time.dt.year >= years.min()) & (obs_time.dt.year <= years.max()),
            drop=True,
        ).values

        this_common = np.intersect1d(pred_time, obs_time)
        common = this_common if common is None else np.intersect1d(common, this_common)

        q_pred.close()
        q_obs.close()

    common = np.sort(common)
    return common


def make_season_bootstrap_design(common_issuetime):
    """
    Split common issuetimes by season and generate independent bootstrap indices.

    Returns
    -------
    season_positions : dict[str, np.ndarray]
        Positions of each season in the all-season common_issuetime array.
    season_issuetime : dict[str, np.ndarray]
        Datetimes belonging to each season.
    boot_indices_dict : dict[str, np.ndarray]
        Season-local bootstrap indices, each shaped [n_boot, ntime_season].
    season_seed_dict : dict[str, int]
        Reproducible random seed used for each season.
    """
    time_index = pd.DatetimeIndex(common_issuetime)
    months = time_index.month.to_numpy()

    season_positions = {}
    season_issuetime = {}
    boot_indices_dict = {}
    season_seed_dict = {}

    for iseason, season in enumerate(season_list):
        positions = np.flatnonzero(
            np.isin(months, season_months_dict[season])
        ).astype(np.int32)

        if positions.size < 2:
            raise RuntimeError(
                f'Season {season!r} contains only {positions.size} common '
                'issuetime sample(s); at least two are required for NSE.'
            )

        season_times = common_issuetime[positions]

        # Use different but reproducible random streams for the two seasons.
        season_seed = random_seed + iseason
        rng = np.random.default_rng(season_seed)
        boot_indices = rng.integers(
            0,
            positions.size,
            size=(n_boot, positions.size),
            dtype=np.int32,
        )

        season_positions[season] = positions
        season_issuetime[season] = season_times
        boot_indices_dict[season] = boot_indices
        season_seed_dict[season] = season_seed

    return (
        season_positions,
        season_issuetime,
        boot_indices_dict,
        season_seed_dict,
    )


def save_season_bootstrap_design(
    season_issuetime,
    boot_indices_dict,
    season_seed_dict,
):
    """Save season-specific time axes and bootstrap indices for reproducibility."""
    for season in season_list:
        season_times = season_issuetime[season]
        boot_indices = boot_indices_dict[season]
        season_months = season_months_dict[season]

        boot_idx_da = xr.DataArray(
            boot_indices,
            coords={
                'bootstrap': np.arange(n_boot),
                'sample': np.arange(len(season_times)),
            },
            dims=['bootstrap', 'sample'],
            name='bootstrap_issuetime_index',
            attrs={
                'description': (
                    f'Indices into the {season}-season common_issuetime array '
                    'used for seasonal issuetime bootstrap.'
                ),
                'season': season,
                'season_months': ','.join(map(str, season_months)),
                'random_seed': season_seed_dict[season],
                'bootstrap_unit': 'issuetime',
            },
        )
        boot_idx_da.to_netcdf(
            os.path.join(savedir, f'bootstrap_issuetime_indices_{season}.nc')
        )

        common_time_da = xr.DataArray(
            season_times,
            coords={'issuetime': season_times},
            dims=['issuetime'],
            name='common_issuetime',
            attrs={
                'season': season,
                'season_months': ','.join(map(str, season_months)),
                'year_filter': f'{years.min()}-{years.max()}',
                'season_reference': 'forecast issuetime month',
            },
        )
        common_time_da.to_netcdf(
            os.path.join(savedir, f'bootstrap_common_issuetime_{season}.nc')
        )


def make_skill_metadata():
    """Metadata for the 54 response-surface points."""
    records = []
    point = 0

    for tscale, lead_name, leads in zip(tscale_list, lead_name_list, lead_list_list):
        acc_days = acc_days_dict[tscale]
        for i, lead in enumerate(leads, start=1):
            start_day = (i - 1) * acc_days + 1
            end_day = i * acc_days
            horizon_center = (start_day + end_day) / 2.0

            records.append({
                'skill_point': point,
                'skill_name': f'{tscale}_{lead}',
                'tscale': tscale,
                'lead': lead,
                'lead_index': i,
                'acc_days': acc_days,
                'start_day': start_day,
                'end_day': end_day,
                'horizon_center': horizon_center,
            })
            point += 1

    return pd.DataFrame(records)


def calc_bootstrap_nse(pred, obs, boot_indices, boot_block_size=20):
    """
    Vectorized bootstrap NSE.

    Parameters
    ----------
    pred : np.ndarray, shape = [ntime, nlead, nbasin]
        Deterministic forecast, usually ensemble mean.
    obs : np.ndarray, shape = [ntime, nlead, nbasin]
        Observation.
    boot_indices : np.ndarray, shape = [n_boot, ntime]
        Season-local resampled issuetime indices.
    boot_block_size : int
        Number of bootstrap realizations processed at once.

    Returns
    -------
    nse_boot : np.ndarray, shape = [n_boot, nlead, nbasin]
    """
    pred = pred.astype(np.float32, copy=False)
    obs = obs.astype(np.float32, copy=False)

    n_boot, ntime = boot_indices.shape
    _, nlead, nbasin = pred.shape
    out = np.full((n_boot, nlead, nbasin), np.nan, dtype=np.float32)

    for ib0 in range(0, n_boot, boot_block_size):
        ib1 = min(ib0 + boot_block_size, n_boot)
        idx = boot_indices[ib0:ib1]

        # Shape: [boot_block, ntime, nlead, nbasin]
        pred_b = pred[idx, :, :]
        obs_b = obs[idx, :, :]

        valid = np.isfinite(pred_b) & np.isfinite(obs_b)
        count = valid.sum(axis=1)

        obs_sum = np.where(valid, obs_b, 0.0).sum(axis=1)
        obs_mean = np.divide(
            obs_sum,
            count,
            out=np.full_like(obs_sum, np.nan, dtype=np.float32),
            where=count > 0,
        )

        sse = np.where(valid, (obs_b - pred_b) ** 2, 0.0).sum(axis=1)
        sst = np.where(valid, (obs_b - obs_mean[:, None, :, :]) ** 2, 0.0).sum(axis=1)

        nse = 1.0 - sse / sst
        nse[(count < 2) | (~np.isfinite(sst)) | (sst <= 0)] = np.nan

        out[ib0:ib1] = nse.astype(np.float32)

    return out


def load_one_tscale_arrays(tscale, lead_name, leads, basin_subset, common_issuetime):
    """
    Load forecast and observation arrays for one tscale and one basin subset.

    Returns
    -------
    pred_arr : [ntime, nlead, nbasin]
    obs_arr  : [ntime, nlead, nbasin]
    """
    q_pred = xr.open_dataarray(get_pred_path(tscale))
    q_obs = xr.open_dataarray(get_obs_path(tscale, lead_name))

    q_pred = q_pred.sel(issuetime=common_issuetime, lead=leads, basin=basin_subset)
    q_obs = q_obs.sel(issuetime=common_issuetime, lead=leads, basin=basin_subset)

    ens_dim = get_ens_dim(q_pred)
    if ens_dim is not None:
        # Keep consistency with deterministic NSE evaluation: use ensemble mean.
        # If your module_verification.nse uses another deterministic conversion,
        # replace this line accordingly.
        q_pred = q_pred.mean(dim=ens_dim, skipna=True)

    q_pred = q_pred.transpose('issuetime', 'lead', 'basin').load()
    q_obs = q_obs.transpose('issuetime', 'lead', 'basin').load()

    pred_arr = q_pred.values.astype(np.float32)
    obs_arr = q_obs.values.astype(np.float32)

    q_pred.close()
    q_obs.close()

    return pred_arr, obs_arr


def split_basin_chunks(basin_id, chunk_size):
    chunks = []
    for i0 in range(0, len(basin_id), chunk_size):
        i1 = min(i0 + chunk_size, len(basin_id))
        chunks.append((i0, i1, basin_id[i0:i1]))
    return chunks


def worker_calculate_for_basin_chunk(args):
    """Calculate cold- and warm-season bootstrap NSE for one basin chunk."""
    (
        chunk_id,
        i0,
        i1,
        basin_subset,
        common_issuetime,
        season_positions,
        boot_indices_dict,
        n_skill,
    ) = args

    n_season = len(season_list)
    n_basin_chunk = len(basin_subset)

    nse_chunk = np.full(
        (n_season, n_boot, n_skill, n_basin_chunk),
        np.nan,
        dtype=np.float32,
    )

    point0 = 0

    for tscale, lead_name, leads in zip(
        tscale_list,
        lead_name_list,
        lead_list_list,
    ):
        # Load the all-season array only once for this time scale and basin chunk.
        pred_all, obs_all = load_one_tscale_arrays(
            tscale=tscale,
            lead_name=lead_name,
            leads=leads,
            basin_subset=basin_subset,
            common_issuetime=common_issuetime,
        )

        nlead = len(leads)

        for iseason, season in enumerate(season_list):
            positions = season_positions[season]
            pred_season = pred_all[positions, :, :]
            obs_season = obs_all[positions, :, :]

            nse_this = calc_bootstrap_nse(
                pred=pred_season,
                obs=obs_season,
                boot_indices=boot_indices_dict[season],
                boot_block_size=boot_block_size,
            )

            nse_chunk[
                iseason,
                :,
                point0:point0 + nlead,
                :,
            ] = nse_this

        point0 += nlead
        print(f'Chunk {chunk_id}: finished {tscale} for cold and warm seasons')

    return i0, i1, nse_chunk


# ============================================================
# 3. Main program
# ============================================================

if __name__ == '__main__':

    # Basin IDs
    basin_id_csv = pd.read_csv(basin_csv_path)
    basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
    basin_id = basin_id_csv['gauge_id'].values
    nbasin = len(basin_id)

    # Skill-point metadata
    skill_meta = make_skill_metadata()
    n_skill = len(skill_meta)
    skill_meta.to_csv(os.path.join(savedir, 'bootstrap_NSE_skill_point_metadata_seasonal.csv'), index=False)

    print(f'Number of basins: {nbasin}')
    print(f'Number of skill points: {n_skill}')

    # All-season common issuetime
    common_issuetime = get_common_issuetime()
    print(f'Number of all-season common issuetime samples: {len(common_issuetime)}')

    # Seasonal subsets and independent bootstrap samples
    (
        season_positions,
        season_issuetime,
        boot_indices_dict,
        season_seed_dict,
    ) = make_season_bootstrap_design(common_issuetime)

    for season in season_list:
        print(
            f'{season.capitalize()} season: '
            f'{len(season_issuetime[season])} common issuetime samples; '
            f'months={season_months_dict[season]}; '
            f'seed={season_seed_dict[season]}'
        )

    save_season_bootstrap_design(
        season_issuetime=season_issuetime,
        boot_indices_dict=boot_indices_dict,
        season_seed_dict=season_seed_dict,
    )

    # Output shape: [season, bootstrap, skill_point, basin_id]
    nse_boot_all = np.full(
        (len(season_list), n_boot, n_skill, nbasin),
        np.nan,
        dtype=np.float32,
    )

    basin_chunks = split_basin_chunks(basin_id, basin_chunk_size)
    tasks = []

    for chunk_id, (i0, i1, basin_subset) in enumerate(basin_chunks):
        tasks.append((
            chunk_id,
            i0,
            i1,
            basin_subset,
            common_issuetime,
            season_positions,
            boot_indices_dict,
            n_skill,
        ))

    print(f'Number of basin chunks: {len(tasks)}')
    print(f'Using {n_proc} processes')

    if n_proc == 1:
        for task in tasks:
            i0, i1, nse_chunk = worker_calculate_for_basin_chunk(task)
            nse_boot_all[:, :, :, i0:i1] = nse_chunk
            print(f'Collected basin chunk {i0}:{i1}')
    else:
        with ProcessPoolExecutor(max_workers=n_proc) as executor:
            futures = [
                executor.submit(worker_calculate_for_basin_chunk, task)
                for task in tasks
            ]

            for future in as_completed(futures):
                i0, i1, nse_chunk = future.result()
                nse_boot_all[:, :, :, i0:i1] = nse_chunk
                print(f'Collected basin chunk {i0}:{i1}')

    # Save final seasonal bootstrap NSE as one NetCDF file.
    nse_boot_da = xr.DataArray(
        nse_boot_all,
        coords={
            'season': np.asarray(season_list, dtype=str),
            'bootstrap': np.arange(n_boot),
            'skill_point': skill_meta['skill_point'].values,
            'basin_id': basin_id,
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
        dims=['season', 'bootstrap', 'skill_point', 'basin_id'],
        name='nse_bootstrap',
        attrs={
            'description': (
                'Cold- and warm-season issuetime-bootstrap NSE for runoff '
                'forecast response-surface fitting.'
            ),
            'n_boot': n_boot,
            'base_random_seed': random_seed,
            'cold_random_seed': season_seed_dict['cold'],
            'warm_random_seed': season_seed_dict['warm'],
            'bootstrap_unit': 'issuetime',
            'season_reference': 'forecast issuetime month',
            'cold_season_months': 'October-March (10,11,12,1,2,3)',
            'warm_season_months': 'April-September (4,5,6,7,8,9)',
            'year_filter': f'{years.min()}-{years.max()}',
            'forecast_for_nse': (
                'ensemble mean if an ensemble dimension exists'
            ),
        },
    )

    outfile = os.path.join(
        savedir,
        (
            f'ECMWFemosfcst_CAMELS_nse_issuetimeBootstrap_'
            f'{n_boot}boot_54points_totalQ_mm_'
            f'{years.min()}-{years.max()}_seasonal.nc'
        ),
    )

    encoding = {
        'nse_bootstrap': {
            'zlib': True,
            'complevel': 4,
            'dtype': 'float32',
        }
    }
    nse_boot_da.to_netcdf(outfile, encoding=encoding)

    print(f'Done. Saved to: {outfile}')




# %%
