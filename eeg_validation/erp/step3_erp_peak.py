# -*- coding: utf-8 -*-
"""STEP 3: Estimate grand-average ERP peaks and participant-bootstrap CIs.

Run beside step2_erp_curve.py. Input is the same subject x channel x time
MAT data used in Step 2. No additional baseline correction or smoothing.
Peak windows are exploratory settings, not validated component identities.
"""
import csv
import numpy as np
import h5py
from step2_erp_curve import read_task, MAT_ROOT, TASKS, CHANNELS

# 1. Project paths and configuration
OUT_DIR = MAT_ROOT  # Reuse the project-relative data directory from Step 2.
N_BOOTSTRAP = 10000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 2026
BATCH_SIZE = 256

# Exploratory windows selected after inspecting the ERP waveforms.
# Each entry: channel, descriptive label, polarity, inclusive window (ms).
# Early peaks are candidates, not established component identities.
PEAKS = [
    ('Fz', 'N1 candidate', 'negative', 100, 150),
    ('Fz', 'Late negativity', 'negative', 250, 450),
    ('Oz', 'P1 candidate', 'positive', 80, 140),
    ('Oz', 'Late positivity', 'positive', 250, 450),
]

FIELDS = ['Task', 'Channel', 'PeakLabel', 'Polarity', 'WindowStartMs',
          'WindowEndMs', 'Participants', 'Epochs', 'PeakLatencyMs',
          'LatencyCILowerMs', 'LatencyCIUpperMs', 'PeakAmplitudeUV',
          'AmplitudeCILowerUV', 'AmplitudeCIUpperUV', 'BootstrapReplicates',
          'ConfidenceLevel', 'SmoothingSigmaSamples', 'PeakAtWindowBoundary', 'ExpectedPolarity',
          'BootstrapBoundaryPct', 'Status']


def peak_indices(curves, polarity):
    """Select the first sampled extremum in the event-relative window."""
    if polarity == 'positive':
        return np.argmax(curves, axis=-1)
    if polarity == 'negative':
        return np.argmin(curves, axis=-1)
    raise ValueError(f'Invalid polarity: {polarity}')


def estimate_peak(times, data, polarity, start, end, rng):
    """Return a sampled group peak and percentile CIs from resampled people."""
    if start >= end:
        raise ValueError('Peak window must have positive duration.')
    if start < times[0] or end > times[-1]:
        return {'Status': 'Window outside available time range'}
    mask = (times >= start) & (times <= end)
    t = times[mask]
    x = data[:, mask]
    n, m = x.shape
    if m < 3:
        return {'Status': 'Fewer than three window samples'}
    if n < 2:
        return {'Status': 'Fewer than two participants'}
    if not np.isfinite(x).all():
        raise ValueError('Non-finite ERP data.')
    mean = x.mean(axis=0)
    idx = int(peak_indices(mean, polarity))
    latency = float(t[idx])
    amplitude = float(mean[idx])
    boundary = idx in (0, m - 1)
    sign_ok = amplitude > 0 if polarity == 'positive' else amplitude < 0
    boot_latency = np.empty(N_BOOTSTRAP)
    boot_amplitude = np.empty(N_BOOTSTRAP)
    boot_boundary = np.empty(N_BOOTSTRAP, dtype=bool)
    # Multinomial counts are equivalent to resampling n participants with
    # replacement. Batching avoids allocating a large replicate x n x time array.
    for offset in range(0, N_BOOTSTRAP, BATCH_SIZE):
        size = min(BATCH_SIZE, N_BOOTSTRAP - offset)
        weights = rng.multinomial(n, np.full(n, 1.0 / n), size=size)
        curves = (weights @ x) / n
        indices = peak_indices(curves, polarity)
        sl = slice(offset, offset + size)
        boot_latency[sl] = t[indices]
        boot_amplitude[sl] = curves[np.arange(size), indices]
        boot_boundary[sl] = (indices == 0) | (indices == m - 1)
    alpha = (1 - CONFIDENCE_LEVEL) / 2
    q = [100 * alpha, 100 * (1 - alpha)]
    lci = np.percentile(boot_latency, q)
    aci = np.percentile(boot_amplitude, q)
    flags = []
    if boundary:
        flags.append('Boundary extremum')
    if not sign_ok:
        flags.append('Unexpected polarity')
    return dict(PeakLatencyMs=latency, LatencyCILowerMs=lci[0],
                LatencyCIUpperMs=lci[1], PeakAmplitudeUV=amplitude,
                AmplitudeCILowerUV=aci[0], AmplitudeCIUpperUV=aci[1],
                BootstrapReplicates=N_BOOTSTRAP,
                ConfidenceLevel=CONFIDENCE_LEVEL,
                PeakAtWindowBoundary=boundary, ExpectedPolarity=sign_ok,
                BootstrapBoundaryPct=100 * boot_boundary.mean(),
                Status='; '.join(flags + ['Identity unverified']) if flags else 'Estimated; identity unverified')


def main():
    if N_BOOTSTRAP < 1 or BATCH_SIZE < 1 or not 0 < CONFIDENCE_LEVEL < 1:
        raise ValueError('Invalid bootstrap configuration.')
    print(f"Input directory: {MAT_ROOT}")
    print("Peak analysis: unsmoothed ERP; Step 2 display smoothing is not applied.")
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for task in TASKS:
        times, data = read_task(task)
        with h5py.File(MAT_ROOT / f'task{task}_erp_channel_subject.mat', 'r') as f:
            counts = f['n_epochs_used'][()].ravel()
        for channel, label, polarity, start, end in PEAKS:
            x = data[:, CHANNELS.index(channel), :]
            row = dict(Task=f'task{task}', Channel=channel, PeakLabel=label,
                       Polarity=polarity, WindowStartMs=start, WindowEndMs=end,
                       Participants=x.shape[0], Epochs=int(counts.sum()),
                       SmoothingSigmaSamples=0)
            row.update(estimate_peak(times, x, polarity, start, end, rng))
            rows.append(row)
            print(f"Task {task} | {channel} | {label} | {start}-{end} ms")
            if 'PeakLatencyMs' in row:
                print(f"  Latency: {row['PeakLatencyMs']:.1f} ms "
                      f"[{row['LatencyCILowerMs']:.1f}, {row['LatencyCIUpperMs']:.1f}]")
                print(f"  Amplitude: {row['PeakAmplitudeUV']:.3f} uV "
                      f"[{row['AmplitudeCILowerUV']:.3f}, {row['AmplitudeCIUpperUV']:.3f}]")
                print(f"  Bootstrap boundary: {row['BootstrapBoundaryPct']:.2f}%")
            print(f"  Status: {row['Status']}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / 'step3_erp_peak_summary.csv'
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'[OK] Saved: {output}')
    print('STEP 3 COMPLETED. Inspect boundary flags and waveform morphology before assigning component labels.')


if __name__ == '__main__':
    main()
