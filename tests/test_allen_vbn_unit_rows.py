"""Region averages must use the selected units' own spike trains.

Regression test for a bug in extract_region_presentation_matrix: the filtered unit table was re-indexed and the new
positions were used to read the NWB spike_times_index, so each region averaged the first rows of the full table.
"""
import h5py
import numpy as np

from dvc_package.real_data.allen_vbn import extract_region_presentation_matrix

# NWB row -> (quality, region, spikes per presentation window)
UNITS = [('noise', 'CA1', 10), ('noise', 'CA1', 10),
         ('good', 'VISp', 1), ('good', 'VISp', 3), ('good', 'VISp', 5),
         ('good', 'LGd', 2), ('good', 'LGd', 8)]
STARTS = np.array([0.0, 1.0, 2.0, 3.0])


def write_session(path):
    spikes, index = [], []
    for _, _, count in UNITS:
        spikes.extend(sorted(start + 0.01*(j+1) for start in STARTS for j in range(count)))
        index.append(len(spikes))
    regions = sorted({region for _, region, _ in UNITS})
    with h5py.File(path, 'w') as f:
        f['identifier'] = '1234'
        f['general/subject/subject_id'] = 'mouse'
        f['intervals/test_presentations/start_time'] = STARTS
        f['intervals/test_presentations/active'] = np.ones(len(STARTS), dtype=bool)
        f['intervals/test_presentations/omitted'] = np.zeros(len(STARTS), dtype=bool)
        f['units/id'] = np.arange(100, 100+len(UNITS))
        f['units/quality'] = np.array([q for q, _, _ in UNITS], dtype='S')
        f['units/presence_ratio'] = np.ones(len(UNITS))
        f['units/firing_rate'] = np.full(len(UNITS), 5.0)
        f['units/peak_channel_id'] = np.array([regions.index(r) for _, r, _ in UNITS])
        f['units/spike_times'] = np.array(spikes)
        f['units/spike_times_index'] = np.array(index)
        f['general/extracellular_ephys/electrodes/id'] = np.arange(len(regions))
        f['general/extracellular_ephys/electrodes/location'] = np.array(regions, dtype='S')


def test_region_columns_average_selected_units(tmp_path):
    path = tmp_path/'session.nwb'
    write_session(path)
    data = extract_region_presentation_matrix(path, top_k_regions=2, min_units_per_region=2, min_regions=2)
    assert data.region_names == ['VISp', 'LGd']
    np.testing.assert_array_equal(data.presentation_matrix, np.tile([3.0, 5.0], (len(STARTS), 1)))
    assert data.unit_table['nwb_row'].tolist() == [2, 3, 4, 5, 6]
    assert data.unit_table['unit_id'].tolist() == [102, 103, 104, 105, 106]
