import numpy as np
from scipy import signal as scipy_signal
import warnings
warnings.filterwarnings('ignore')   

FS = 256
EPOCH_DURATION = 0.8        # signal AFTER the stimulus flash (what we analyze for P300)
BASELINE_DURATION = 0.1     # signal BEFORE the stimulus flash (used only to correct drift)
# Total length of one recorded epoch = baseline (before) + response window (after).
# baseline actually exists.
TOTAL_EPOCH_DURATION = BASELINE_DURATION + EPOCH_DURATION
N_CHANNELS = 8
CHANNEL_NAMES = ['Oz', 'Pz', 'P3', 'P4', 'Cz', 'Fz', 'C3', 'C4']

P300_LATENCY_MS = 300
P300_DURATION_MS = 150
P300_AMPLITUDE_UV = {
    'Oz': 3.5, 'Pz': 6.0, 'P3': 4.5, 'P4': 4.2,
    'Cz': 3.0, 'Fz': 1.5, 'C3': 2.0, 'C4': 2.0
}

# Channel-specific P300 peak latency (ms) — reflects real propagation:
# parieto-occipital regions (Oz/Pz) respond earliest, frontal (Fz) latest.
CHANNEL_LATENCY_MS = {
    'Oz': 280, 'Pz': 300, 'P3': 295, 'P4': 295,
    'Cz': 310, 'Fz': 330, 'C3': 315, 'C4': 315
}

# Channel-specific alpha rhythm weighting — alpha is occipital-dominant,
# tapers off moving toward frontal channels (graded, not binary).
ALPHA_WEIGHTS = {
    'Oz': 1.8, 'Pz': 1.5, 'P3': 1.3, 'P4': 1.3,
    'Cz': 1.1, 'Fz': 0.8, 'C3': 1.0, 'C4': 1.0
}

EEG_BANDS = {
    'delta': {'freq': (0.5, 4),   'amplitude': 6.0},
    'theta': {'freq': (4, 8),     'amplitude': 3.0},
    'alpha': {'freq': (8, 13),    'amplitude': 8.0},
    'beta':  {'freq': (13, 30),   'amplitude': 2.0},
    'gamma': {'freq': (30, 50),   'amplitude': 0.8},
}

WHITE_NOISE_STD = 1.5
COMMON_MODE_AMPLITUDE = 2.0


class BackgroundEEG:
    # Generates the "resting brain" signal that's always present in the
    # background, even when there's no stimulus — made of frequency bands
    # (alpha, beta, etc.), 1/f pink noise, and realistic noise between channels.
    def __init__(self, fs=FS, n_channels=N_CHANNELS, seed=None):
        self.fs = fs
        self.n_channels = n_channels
        self.rng = np.random.RandomState(seed)
        self.alpha_phases = self.rng.uniform(0, 2*np.pi, n_channels)

        # Subject-specific connectivity: real people don't all have the
        # exact same inter-channel correlation -- each brain's wiring is a
        # little different. We start from a physiologically-grounded
        # TEMPLATE (correct anatomical pattern: nearby regions correlate
        # more), then perturb it once per subject to get that subject's
        # own fixed correlation matrix, used for their entire session.
        self.correlation_template = self._build_correlation_template()
        self.correlation_matrix = self._generate_subject_correlation_matrix(self.correlation_template)

        # Non-stationarity: real EEG isn't the same from minute to minute --
        # vigilance/arousal drifts slowly (drowsier moments have more alpha,
        # alert moments less). This starts at 1.0 (neutral) and takes a
        # small random step every time generate() is called, so background
        # EEG properties drift gradually across a session instead of being
        # perfectly static.
        self.arousal_state = 1.0
    
    def _build_correlation_template(self):
        # How similar the signal is between channel pairs (nearby electrodes
        # on the scalp pick up more of each other's signal — this is called
        # volume conduction). Parietal channels (Pz, P3, P4) are close
        # together, so they're set to be highly correlated. This is the
        # shared ANATOMICAL PATTERN every subject starts from -- each
        # subject then gets their own small variation on top of it (see
        # _generate_subject_correlation_matrix).
        corr = np.array([
            [1.0, 0.7, 0.5, 0.5, 0.3, 0.1, 0.2, 0.2],
            [0.7, 1.0, 0.8, 0.8, 0.6, 0.3, 0.4, 0.4],
            [0.5, 0.8, 1.0, 0.5, 0.5, 0.2, 0.6, 0.3],
            [0.5, 0.8, 0.5, 1.0, 0.5, 0.2, 0.3, 0.6],
            [0.3, 0.6, 0.5, 0.5, 1.0, 0.6, 0.7, 0.7],
            [0.1, 0.3, 0.2, 0.2, 0.6, 1.0, 0.5, 0.5],
            [0.2, 0.4, 0.6, 0.3, 0.7, 0.5, 1.0, 0.4],
            [0.2, 0.4, 0.3, 0.6, 0.7, 0.5, 0.4, 1.0],
        ])
        return corr

    def _nearest_valid_correlation(self, matrix, min_eigenvalue=1e-6):
        # Repairs a matrix back into a mathematically valid correlation
        # matrix: symmetric, unit diagonal, and positive-definite (so
        # Cholesky decomposition in generate() never fails). Any random
        # perturbation we add to a correlation matrix can accidentally
        # break these properties -- this function guarantees they hold
        # afterward, no matter how the matrix got perturbed.
        symmetric = (matrix + matrix.T) / 2.0
        eigvals, eigvecs = np.linalg.eigh(symmetric)
        # Clip away any zero/negative eigenvalues -- these are what would
        # make Cholesky decomposition fail.
        eigvals_fixed = np.clip(eigvals, min_eigenvalue, None)
        repaired = eigvecs @ np.diag(eigvals_fixed) @ eigvecs.T
        # Rescale so the diagonal is exactly 1.0 again (a correlation
        # matrix's diagonal must always be 1 -- a channel is perfectly
        # correlated with itself).
        diag_sqrt = np.sqrt(np.diag(repaired))
        diag_sqrt[diag_sqrt == 0] = 1e-8
        repaired = repaired / np.outer(diag_sqrt, diag_sqrt)
        np.fill_diagonal(repaired, 1.0)
        return (repaired + repaired.T) / 2.0

    def _generate_subject_correlation_matrix(self, template):
        # Perturbs the shared anatomical template by a small, random,
        # symmetric amount -- representing this one subject's individual
        # connectivity pattern -- then repairs it back into a valid
        # correlation matrix. This runs ONCE per subject (in __init__),
        # so every epoch this subject produces uses the same matrix.
        subject_variability_std = 0.06
        noise = self.rng.normal(0, subject_variability_std, size=template.shape)
        noise = (noise + noise.T) / 2.0
        np.fill_diagonal(noise, 0)
        return self._nearest_valid_correlation(template + noise)
    
    def _band_limited_noise(self, n_samples, low_hz, high_hz, amplitude):
        # Makes random noise, then filters it so only a specific frequency
        # range survives (e.g. only 8-13Hz for alpha waves).
        white = self.rng.randn(n_samples)
        nyq = self.fs / 2.0
        low = low_hz / nyq
        high = min(high_hz / nyq, 0.99)
        if low >= high or low <= 0:
            return np.zeros(n_samples)
        try:
            b, a = scipy_signal.butter(4, [low, high], btype='band')
            filtered = scipy_signal.filtfilt(b, a, white)
            if np.std(filtered) > 0:
                filtered = filtered / np.std(filtered) * amplitude
        except Exception:
            filtered = white * amplitude * 0.1
        return filtered
    
    def _pink_noise(self, n_samples):
        # 1/f "pink" noise — real neural signals naturally have more power
        # at low frequencies and less at high frequencies, unlike plain
        # random (white) noise which is flat across all frequencies.
        f = np.fft.rfftfreq(n_samples, d=1.0/self.fs)
        f[0] = 1
        power = 1.0 / np.sqrt(f)
        power[0] = 0
        white_fft = np.fft.rfft(self.rng.randn(n_samples))
        pink_fft = white_fft * power
        pink = np.fft.irfft(pink_fft, n=n_samples)
        if np.std(pink) > 0:
            pink = pink / np.std(pink) * 10.0
        return pink
    
    def generate(self, n_samples, channel_names=CHANNEL_NAMES):
      # Full pipeline for one epoch of background EEG:
      # 1) update the slow-drifting arousal state (non-stationarity)
      # 2) build each channel from its frequency bands + pink noise
      # 3) make channels realistically correlated with each other
      # 4) add sensor noise and 60Hz interference on top

      # Small random step + gentle pull back toward 1.0, so arousal drifts
      # slowly instead of jumping around or wandering off indefinitely.
      self.arousal_state = 0.97 * self.arousal_state + 0.03 * 1.0 + self.rng.normal(0, 0.04)
      self.arousal_state = np.clip(self.arousal_state, 0.6, 1.5)

      n_ch = self.n_channels
      band_signals = np.zeros((n_ch, n_samples))
      for ch_idx in range(n_ch):
         ch_name = channel_names[ch_idx] if ch_idx < len(channel_names) else None
         ch_signal = np.zeros(n_samples)
         for band_name, band_params in EEG_BANDS.items():
               low, high = band_params['freq']
               amp = band_params['amplitude']
               if band_name == 'alpha':
                  # Graded, per-channel alpha weighting (occipital-dominant)
                  # instead of a binary "first two channels" rule.
                  spatial_weight = ALPHA_WEIGHTS.get(ch_name, 1.0)
                  amp *= spatial_weight
                  # Alpha is the band most sensitive to vigilance state --
                  # drowsier moments show noticeably more alpha power.
                  amp *= self.arousal_state
               band_noise = self._band_limited_noise(n_samples, low, high, amp)
               ch_signal += band_noise
         ch_signal += self._pink_noise(n_samples) * 0.15
         band_signals[ch_idx] = ch_signal
      try:
         # Small per-epoch drift on top of this subject's own base
         # correlation matrix -- real connectivity isn't perfectly frozen
         # even within one subject's session, just mostly stable. Kept
         # small (2% std) so the subject's overall connectivity pattern is
         # still clearly preserved epoch to epoch, only lightly perturbed.
         epoch_noise = self.rng.normal(0, 0.02, size=self.correlation_matrix.shape)
         epoch_noise = (epoch_noise + epoch_noise.T) / 2.0
         np.fill_diagonal(epoch_noise, 0)
         epoch_correlation_matrix = self._nearest_valid_correlation(self.correlation_matrix + epoch_noise)
         L = np.linalg.cholesky(epoch_correlation_matrix)
         correlated = L @ band_signals
      except np.linalg.LinAlgError:
         correlated = band_signals
      white_noise = self.rng.randn(n_ch, n_samples) * WHITE_NOISE_STD
      common_mode = self._band_limited_noise(n_samples, 58, 62, COMMON_MODE_AMPLITUDE)
      eeg = correlated + white_noise + common_mode[np.newaxis, :]
      return eeg


class P300Component:
    # Builds the brain's actual response to a stimulus flash: a mix of
    # small ERP "bumps" (N200, P300, LPC) riding on top of the background
    # EEG. Target flashes get a strong P300; non-target flashes don't.
    def __init__(self, fs=FS, snr_db=5.0, seed=None):
        self.fs = fs
        self.snr_db = snr_db
        self.snr_linear = 10 ** (snr_db / 20.0)
        self.rng = np.random.RandomState(seed)

        # Subject variability: every real person's P300 is a bit different
        # in strength, timing, and width. These three factors are drawn
        # ONCE per instance (representing one simulated subject/session)
        # and then applied consistently across every trial that subject
        # does, instead of every subject having identical P300 properties.
        self.subject_amplitude_factor = self.rng.uniform(0.75, 1.25)
        self.subject_latency_shift_ms = self.rng.normal(0, 15)
        self.subject_width_factor = self.rng.uniform(0.85, 1.15)

        # t=0 is the moment the stimulus flashes. Negative values are the
        # pre-stimulus baseline period; positive values are the response window.
        self.n_samples = int(TOTAL_EPOCH_DURATION * fs)
        self.t = np.linspace(-BASELINE_DURATION, EPOCH_DURATION, self.n_samples)
    
    def _gaussian_component(self, t, peak_ms, duration_ms, amplitude_uv):
        # One ERP "bump" shaped like a bell curve (Gaussian) — peaking at
        # peak_ms with a given width and height.
        peak_sec = peak_ms / 1000.0
        sigma_sec = duration_ms / 1000.0 / 2.355
        component = amplitude_uv * np.exp(-0.5 * ((t - peak_sec) / sigma_sec) ** 2)
        return component
    
    def generate_target_erp(self, channel_name='Pz', trial_variability=True, repetition_index=0):
        base_amplitude = P300_AMPLITUDE_UV.get(channel_name, 3.0) * self.snr_linear
        # Apply this subject's own amplitude/width tendency (fixed per subject).
        base_amplitude *= self.subject_amplitude_factor

        # Habituation: the brain responds a little less to a stimulus the
        # more times it's repeated in a row. Capped at a 30% reduction so
        # it doesn't unrealistically vanish over many repetitions.
        habituation_factor = max(0.7, 1.0 - 0.015 * repetition_index)
        base_amplitude *= habituation_factor

        # Channel-specific P300 peak latency (propagation across scalp),
        # shifted by this subject's own overall timing tendency.
        channel_peak_ms = CHANNEL_LATENCY_MS.get(channel_name, P300_LATENCY_MS) + self.subject_latency_shift_ms
        subject_duration_ms = P300_DURATION_MS * self.subject_width_factor
        if trial_variability:
            amp_factor = self.rng.normal(1.0, 0.30)
            # Independent trial-to-trial jitter per component — N200, P300,
            # and LPC arise from separate neural processes, so their latency
            # jitter should not move together.
            n200_jitter = self.rng.normal(0, 15)
            p300_jitter = self.rng.normal(0, 20)
            lpc_jitter = self.rng.normal(0, 30)
        else:
            amp_factor = 1.0
            n200_jitter = p300_jitter = lpc_jitter = 0
        erp = np.zeros(len(self.t))
        n200_amp = -base_amplitude * 0.4 * amp_factor
        erp += self._gaussian_component(self.t, peak_ms=200 + n200_jitter, duration_ms=80, amplitude_uv=n200_amp)
        p300_amp = base_amplitude * amp_factor
        erp += self._gaussian_component(self.t, peak_ms=channel_peak_ms + p300_jitter, duration_ms=subject_duration_ms, amplitude_uv=p300_amp)
        lpc_amp = base_amplitude * 0.3 * amp_factor
        erp += self._gaussian_component(self.t, peak_ms=500 + lpc_jitter, duration_ms=200, amplitude_uv=lpc_amp)
        return erp
    
    def generate_nontarget_erp(self, channel_name='Pz'):
      # Non-target flashes still cause a small automatic sensory response
      # (N100, P200) — this happens for every flash regardless of attention.
      # There's no P300 here, which is exactly what makes target flashes
      # stand out and detectable.
      base_amplitude = P300_AMPLITUDE_UV.get(channel_name, 3.0)
      amp_factor = self.rng.normal(1.0, 0.25)
      erp = np.zeros(len(self.t))
      erp += self._gaussian_component(self.t, peak_ms=100, duration_ms=60, amplitude_uv=-base_amplitude * 0.5 * amp_factor)
      erp += self._gaussian_component(self.t, peak_ms=200, duration_ms=80, amplitude_uv=base_amplitude * 0.15 * amp_factor)
      return erp


class ArtifactSimulator:
    # Randomly adds real-world contamination on top of clean signal —
    # eye blinks and muscle movements — the way it would happen in an
    # actual recording session.
    def __init__(self, fs=FS, seed=None):
        self.fs = fs
        self.rng = np.random.RandomState(seed)
        self.blink_prob = 0.03
        self.muscle_prob = 0.05
        self.electrode_prob = 0.02
        self.eye_movement_prob = 0.04
        self.spike_prob = 0.02
    
    def eye_blink(self, n_samples, amplitude_uv=80):
        artifact = np.zeros(n_samples)
        duration = int(self.rng.uniform(0.15, 0.35) * self.fs)
        # Stimulus happens at this sample index (epoch now includes a
        # pre-stimulus segment). Blink onset must come after the P300
        # window (>450ms post-stimulus), measured from the stimulus, not
        # from the start of the array.
        stim_onset = int(BASELINE_DURATION * self.fs)
        onset_min = stim_onset + int(0.45 * self.fs)
        onset_max = max(onset_min + 1, n_samples - duration)
        onset = self.rng.randint(onset_min, onset_max) if onset_max > onset_min else onset_min
        t_blink = np.linspace(0, np.pi, duration)
        blink_wave = amplitude_uv * np.sin(t_blink) ** 2
        end = min(onset + duration, n_samples)
        artifact[onset:end] = blink_wave[:end-onset]
        return artifact
    
    def muscle_artifact(self, n_samples, amplitude_uv=15):
        # Muscle movement (jaw clench, neck tension) shows up as a short
        # burst of high-frequency noise on one channel.
        artifact = np.zeros(n_samples)
        onset = self.rng.randint(0, n_samples - int(0.1*self.fs))
        duration = int(self.rng.uniform(0.05, 0.20) * self.fs)
        burst = self.rng.randn(duration) * amplitude_uv
        envelope = np.hanning(duration)
        burst *= envelope
        end = min(onset + duration, n_samples)
        artifact[onset:end] = burst[:end-onset]
        return artifact

    def eye_movement(self, n_samples, amplitude_uv=30):
        # Saccades (eye movements without a blink) look different from
        # blinks in real EEG: instead of a quick rise-and-fall bump, the
        # eye moves to a new position and STAYS there, so the electrical
        # shift is a fast ramp that then holds steady for the rest of the
        # epoch, rather than returning to baseline.
        artifact = np.zeros(n_samples)
        ramp_samples = max(1, int(0.03 * self.fs))
        onset = self.rng.randint(0, max(1, n_samples - ramp_samples))
        ramp = np.linspace(0, amplitude_uv, ramp_samples)
        end_ramp = min(onset + ramp_samples, n_samples)
        artifact[onset:end_ramp] = ramp[:end_ramp - onset]
        if end_ramp < n_samples:
            artifact[end_ramp:] = amplitude_uv
        return artifact

    def transient_spike(self, n_samples, amplitude_uv=100):
        # Rare, brief, large-amplitude spikes -- like an electrode
        # momentarily losing contact or a cable jerk. Real EEG noise isn't
        # purely Gaussian; occasional outlier spikes like this are exactly
        # what breaks that assumption, unlike the smooth background noise
        # generated elsewhere in this file.
        artifact = np.zeros(n_samples)
        n_spikes = self.rng.randint(1, 3)
        for _ in range(n_spikes):
            spike_loc = self.rng.randint(0, n_samples)
            spike_width = self.rng.randint(1, 4)
            sign = self.rng.choice([-1, 1])
            end = min(spike_loc + spike_width, n_samples)
            artifact[spike_loc:end] = sign * amplitude_uv * self.rng.uniform(0.5, 1.0)
        return artifact
    
    def apply_artifacts(self, eeg_data, channel_names=CHANNEL_NAMES):
        # With some probability, contaminate this epoch with a blink
        # and/or a muscle burst. Blinks affect frontal channels most
        # (Fz gets the full hit, occipital channels barely feel it).
        n_channels, n_samples = eeg_data.shape
        contaminated = eeg_data.copy()
        artifact_log = []
        if self.rng.random() < self.blink_prob:
            blink = self.eye_blink(n_samples)
            frontal_weights = np.array([0.2, 0.3, 0.2, 0.2, 0.5, 1.0, 0.4, 0.4])
            for ch in range(n_channels):
                contaminated[ch] += blink * frontal_weights[ch]
            artifact_log.append('eye_blink')
        if self.rng.random() < self.muscle_prob:
            ch_idx = self.rng.randint(0, n_channels)
            contaminated[ch_idx] += self.muscle_artifact(n_samples)
            artifact_log.append(f'muscle@{channel_names[ch_idx]}')

        # Eye movement (saccade) -- similar frontal bias to blinks (the eye
        # is close to frontal electrodes), but a different waveform shape
        # (sustained shift, not a transient bump) and independent probability.
        if self.rng.random() < self.eye_movement_prob:
            eye_move = self.eye_movement(n_samples)
            frontal_weights = np.array([0.15, 0.25, 0.15, 0.15, 0.45, 1.0, 0.35, 0.35])
            for ch in range(n_channels):
                contaminated[ch] += eye_move * frontal_weights[ch]
            artifact_log.append('eye_movement')

        # Rare non-Gaussian transient spike on one random channel -- not
        # tied to any particular scalp region, since it's a hardware/contact
        # issue rather than a biological signal.
        if self.rng.random() < self.spike_prob:
            ch_idx = self.rng.randint(0, n_channels)
            contaminated[ch_idx] += self.transient_spike(n_samples)
            artifact_log.append(f'spike@{channel_names[ch_idx]}')

        return contaminated, artifact_log


class SignalProcessor:
    # Cleans up a raw noisy epoch before it's analyzed: removes powerline
    # hum, keeps only the useful frequency range, and corrects for drift
    # using the pre-stimulus baseline.
    def __init__(self, fs=FS, lowcut=0.5, highcut=45.0, notch_hz=50.0):
        self.fs = fs
        self.lowcut = lowcut
        self.highcut = highcut
        self.notch_hz = notch_hz
        self._design_bandpass()
        self._design_notch()
    
    def _design_bandpass(self):
        # Keeps only frequencies between lowcut and highcut, throws away
        # everything else (removes slow drift and high-frequency noise).
        nyq = self.fs / 2.0
        low = self.lowcut / nyq
        high = self.highcut / nyq
        self.bp_b, self.bp_a = scipy_signal.butter(4, [low, high], btype='band')
    
    def _design_notch(self):
        # Removes just the 50Hz powerline hum (from wall power/lights)
        # without touching frequencies around it. Only useful if 50Hz is
        # actually inside the bandpass range above — otherwise it has
        # nothing left to remove.
        nyq = self.fs / 2.0
        notch_norm = self.notch_hz / nyq
        if notch_norm < 1.0:
            self.notch_b, self.notch_a = scipy_signal.iirnotch(notch_norm, Q=30)
        else:
            self.notch_b = np.array([1.0])
            self.notch_a = np.array([1.0])
    
    def bandpass_filter(self, data):
        if data.ndim == 1:
            return scipy_signal.filtfilt(self.bp_b, self.bp_a, data)
        else:
            filtered = np.zeros_like(data)
            for ch in range(data.shape[0]):
                filtered[ch] = scipy_signal.filtfilt(self.bp_b, self.bp_a, data[ch])
            return filtered
    
    def notch_filter(self, data):
        if len(self.notch_b) == 1:
            return data
        if data.ndim == 1:
            return scipy_signal.filtfilt(self.notch_b, self.notch_a, data)
        else:
            filtered = np.zeros_like(data)
            for ch in range(data.shape[0]):
                filtered[ch] = scipy_signal.filtfilt(self.notch_b, self.notch_a, data[ch])
            return filtered
    
    def baseline_correction(self, epoch, baseline_samples=None):
        # baseline_samples now correctly covers the PRE-stimulus segment,
        # since the epoch array itself starts before the stimulus (t=-0.1s).
        if baseline_samples is None:
            baseline_samples = int(BASELINE_DURATION * self.fs)
        baseline_mean = np.mean(epoch[:, :baseline_samples], axis=1, keepdims=True)
        return epoch - baseline_mean
    
    def downsample(self, data, target_fs=64):
        # Reduces the sample rate to save space/compute — used later for
        # real-time streaming (Phase 4), not needed in Phase 1.
        ratio = target_fs / self.fs
        n_new = int(data.shape[1] * ratio)
        downsampled = scipy_signal.resample(data, n_new, axis=1)
        return downsampled, target_fs
    
    def preprocess_epoch(self, epoch, do_downsample=False):
        # Full cleanup pipeline, in order: remove 50Hz hum, bandpass
        # filter, correct baseline drift, then flag if anything still
        # looks too extreme to trust (likely an artifact).
        meta = {}
        epoch = self.notch_filter(epoch)
        epoch = self.bandpass_filter(epoch)
        epoch = self.baseline_correction(epoch)
        if do_downsample:
            epoch, new_fs = self.downsample(epoch)
            meta['fs'] = new_fs
        else:
            meta['fs'] = self.fs
        peak_amplitude = np.max(np.abs(epoch))
        meta['artifact_detected'] = peak_amplitude > 150
        meta['peak_amplitude_uv'] = peak_amplitude
        return epoch, meta


class EpochExtractor:
    # Cuts fixed-length windows out of one long, continuous EEG recording
    # around known trigger points. Not used yet in Phase 1 (where epochs
    # are generated one at a time already) — this becomes relevant in
    # Phase 4 for real-time streaming data.
    def __init__(self, fs=FS, pre_stim_ms=100, post_stim_ms=700):
        self.fs = fs
        self.pre_stim_samples = int(pre_stim_ms / 1000 * fs)
        self.post_stim_samples = int(post_stim_ms / 1000 * fs)
        self.epoch_length = self.pre_stim_samples + self.post_stim_samples
    
    def extract(self, continuous_eeg, trigger_samples, labels):
        n_channels = continuous_eeg.shape[0]
        total_samples = continuous_eeg.shape[1]
        epochs = []
        valid_labels = []
        rejected = 0
        for i, (t_sample, label) in enumerate(zip(trigger_samples, labels)):
            start = t_sample - self.pre_stim_samples
            end = t_sample + self.post_stim_samples
            if start < 0 or end > total_samples:
                rejected += 1
                continue
            epoch = continuous_eeg[:, start:end]
            if np.max(np.abs(epoch)) > 150:
                rejected += 1
                continue
            epochs.append(epoch)
            valid_labels.append(label)
        if epochs:
            epochs_array = np.array(epochs)
        else:
            epochs_array = np.empty((0, n_channels, self.epoch_length))
        return epochs_array, np.array(valid_labels), rejected


class BCISignalGenerator:
    # Main entry point — wires together background EEG, P300 response,
    # artifacts, and filtering to simulate a full P300 speller session:
    # flashing rows/columns and predicting which one the user looked at.
    def __init__(self, fs=FS, n_channels=N_CHANNELS, snr_db=6.0, seed=42):
        self.fs = fs
        self.n_channels = n_channels
        self.snr_db = snr_db
        self.background_eeg = BackgroundEEG(fs=fs, n_channels=n_channels, seed=seed)
        self.p300 = P300Component(fs=fs, snr_db=snr_db, seed=seed+1)
        self.artifact_sim = ArtifactSimulator(fs=fs, seed=seed+2)
        self.processor = SignalProcessor(fs=fs)
        self.rng = np.random.RandomState(seed)
        self.epoch_samples = int(TOTAL_EPOCH_DURATION * fs)
        # Index inside the epoch array where the stimulus actually happens.
        # Everything before this index is pre-stimulus baseline;
        # everything from this index onward is the post-stimulus response.
        self.stim_onset_samples = int(BASELINE_DURATION * fs)
    
    def generate_single_epoch(self, is_target, channel_names=CHANNEL_NAMES, repetition_index=0):
        # One full epoch = background EEG + ERP response + artifacts,
        # then cleaned up by the signal processor.
        epoch = self.background_eeg.generate(self.epoch_samples, channel_names=channel_names)
        for ch_idx, ch_name in enumerate(channel_names):
            if is_target:
                erp = self.p300.generate_target_erp(ch_name, repetition_index=repetition_index)
            else:
                erp = self.p300.generate_nontarget_erp(ch_name)
            epoch[ch_idx] += erp
        epoch, artifact_log = self.artifact_sim.apply_artifacts(epoch, channel_names)
        epoch, meta = self.processor.preprocess_epoch(epoch)
        meta['artifacts'] = artifact_log
        meta['is_target'] = is_target
        return epoch, int(is_target), meta
    
    def generate_flash_sequence(self, target_row, target_col, n_rows=6, n_cols=6, n_repetitions=15, start_repetition_index=0):
        # Simulates a P300 speller session: each row and column flashes
        # in random order, repeated n_repetitions times. Only the flash
        # that matches the target row/col should produce a strong P300.
        # start_repetition_index lets a caller that generates repetitions
        # one at a time (like adaptive stopping) tell habituation the true
        # overall repetition count, instead of it resetting to 0 every call.
        n_total = (n_rows + n_cols) * n_repetitions
        epochs_list = []
        labels_list = []
        flash_ids = []
        for rep in range(n_repetitions):
            actual_repetition_index = start_repetition_index + rep
            flash_order = []
            flash_order += [('row', r) for r in range(n_rows)]
            flash_order += [('col', c) for c in range(n_cols)]
            self.rng.shuffle(flash_order)
            for flash_type, flash_idx in flash_order:
                if flash_type == 'row':
                    is_target = (flash_idx == target_row)
                else:
                    is_target = (flash_idx == target_col)
                epoch, label, meta = self.generate_single_epoch(is_target, repetition_index=actual_repetition_index)
                if not meta.get('artifact_detected', False):
                    epochs_list.append(epoch)
                    labels_list.append(label)
                    flash_ids.append((flash_type, flash_idx))
        epochs_array = np.array(epochs_list)
        labels_array = np.array(labels_list)
        return epochs_array, labels_array, flash_ids
    
    def compute_row_col_scores(self, epochs, labels, flash_ids, n_rows=6, n_cols=6):
        # P300 window: 250-450ms AFTER the stimulus. Because the epoch array
        # now starts before the stimulus, we add stim_onset_samples to land
        # on the correct point in the array.
        p300_start = self.stim_onset_samples + int(0.25 * self.fs)
        p300_end = self.stim_onset_samples + int(0.45 * self.fs)
        pz_idx = 1
        row_amplitudes = np.zeros(n_rows)
        row_counts = np.zeros(n_rows)
        col_amplitudes = np.zeros(n_cols)
        col_counts = np.zeros(n_cols)
        for i, (flash_type, flash_idx) in enumerate(flash_ids):
            if i >= len(epochs):
                break
            epoch = epochs[i]
            p300_amp = np.max(epoch[pz_idx, p300_start:p300_end])
            if flash_type == 'row':
                row_amplitudes[flash_idx] += p300_amp
                row_counts[flash_idx] += 1
            else:
                col_amplitudes[flash_idx] += p300_amp
                col_counts[flash_idx] += 1
        row_scores = np.divide(row_amplitudes, row_counts, where=row_counts > 0, out=np.zeros(n_rows))
        col_scores = np.divide(col_amplitudes, col_counts, where=col_counts > 0, out=np.zeros(n_cols))
        predicted_row = int(np.argmax(row_scores))
        predicted_col = int(np.argmax(col_scores))
        return row_scores, col_scores, predicted_row, predicted_col
    
    def get_signal_stats(self, epochs, labels):
        if len(epochs) == 0:
            return {}
        pz_idx = 1
        # Same offset logic as compute_row_col_scores — see comment there.
        p300_start = self.stim_onset_samples + int(0.25 * self.fs)
        p300_end = self.stim_onset_samples + int(0.45 * self.fs)
        target_epochs = epochs[labels == 1]
        nontarget_epochs = epochs[labels == 0]
        stats = {
            'n_target_epochs': len(target_epochs),
            'n_nontarget_epochs': len(nontarget_epochs),
            'snr_db': self.snr_db,
        }
        if len(target_epochs) > 0 and len(nontarget_epochs) > 0:
            target_peak = np.max(target_epochs[:, pz_idx, p300_start:p300_end], axis=1)
            nontarget_peak = np.max(nontarget_epochs[:, pz_idx, p300_start:p300_end], axis=1)
            target_mean = np.mean(target_peak)
            nontarget_mean = np.mean(nontarget_peak)

            # target_mean/nontarget_mean are AVERAGES over many trials, so the
            # noise we compare them against must also reflect an average, not
            # a single trial. This is "standard error of the mean" (SEM):
            # std / sqrt(n) — the standard way ERP research measures how
            # reliable an averaged signal is. More trials -> smaller SEM ->
            # higher SNR, which matches how real P300 spellers actually work
            # (repeated flashes are averaged together before deciding).
            n_nontarget = len(nontarget_peak)
            noise_std = np.std(nontarget_peak) / np.sqrt(n_nontarget)

            stats['target_p300_amplitude_uv'] = float(target_mean)
            stats['nontarget_amplitude_uv'] = float(nontarget_mean)
            stats['amplitude_separation_uv'] = float(target_mean - nontarget_mean)
            stats['noise_std_uv'] = float(noise_std)
            if noise_std > 0:
                stats['measured_snr_db'] = float(20 * np.log10(abs(target_mean - nontarget_mean) / noise_std))
        return stats


if __name__ == "__main__":
    print("=" * 60)
    print("BCI P300 Speller — brain_signal.py Test")
    print("=" * 60)
    gen = BCISignalGenerator(snr_db=6.0, seed=42)
    print(f"\n[1] Generating single target epoch...")
    epoch_t, label_t, meta_t = gen.generate_single_epoch(is_target=True)
    print(f"    Shape: {epoch_t.shape}")
    print(f"    Label: {label_t} (target)")
    print(f"    Peak amplitude: {meta_t['peak_amplitude_uv']:.2f} µV")
    print(f"\n[2] Generating single non-target epoch...")
    epoch_nt, label_nt, meta_nt = gen.generate_single_epoch(is_target=False)
    print(f"    Shape: {epoch_nt.shape}")
    print(f"    Label: {label_nt} (non-target)")
    print(f"\n[3] Generating flash sequence for target (row=2, col=3)...")
    epochs, labels, flash_ids = gen.generate_flash_sequence(target_row=2, target_col=3, n_repetitions=15)
    print(f"    Total epochs: {len(epochs)}")
    print(f"    Target epochs: {np.sum(labels==1)}")
    print(f"    Non-target epochs: {np.sum(labels==0)}")
    print(f"\n[4] Computing row/col scores...")
    row_sc, col_sc, pred_row, pred_col = gen.compute_row_col_scores(epochs, labels, flash_ids)
    print(f"    Row scores: {np.round(row_sc, 3)}")
    print(f"    Col scores: {np.round(col_sc, 3)}")
    print(f"    Predicted: row={pred_row}, col={pred_col}")
    print(f"    Actual:    row=2, col=3")
    print(f"    Correct: {pred_row == 2 and pred_col == 3}")
    print(f"\n[5] Signal quality metrics...")
    stats = gen.get_signal_stats(epochs, labels)
    for k, v in stats.items():
        print(f"    {k}: {v}")

    # [6] Multi-target, multi-seed validation.
    # A single (row=2, col=3) test with one fixed seed only proves the
    # system works for ONE lucky/unlucky random draw. To actually trust
    # the system, we test it against many different target letters,
    # each generated with a different random seed, and report the
    # overall accuracy — this is the real measure of reliability.
    print(f"\n[6] Multi-target validation (different targets, different seeds)...")
    n_trials = 15
    validation_rng = np.random.RandomState(123)
    correct_count = 0
    results = []

    for trial_idx in range(n_trials):
        trial_row = int(validation_rng.randint(0, 6))
        trial_col = int(validation_rng.randint(0, 6))
        trial_seed = int(validation_rng.randint(0, 100000))

        trial_gen = BCISignalGenerator(snr_db=6.0, seed=trial_seed)
        trial_epochs, trial_labels, trial_flash_ids = trial_gen.generate_flash_sequence(
            target_row=trial_row, target_col=trial_col, n_repetitions=15
        )
        _, _, pred_row_t, pred_col_t = trial_gen.compute_row_col_scores(
            trial_epochs, trial_labels, trial_flash_ids
        )
        is_correct = (pred_row_t == trial_row) and (pred_col_t == trial_col)
        correct_count += int(is_correct)
        results.append((trial_row, trial_col, pred_row_t, pred_col_t, is_correct))

    for r in results:
        mark = "✅" if r[4] else "❌"
        print(f"    target=({r[0]},{r[1]})  predicted=({r[2]},{r[3]})  {mark}")

    accuracy = 100.0 * correct_count / n_trials
    print(f"\n    Overall accuracy: {correct_count}/{n_trials} = {accuracy:.1f}%")
    print("    (This is the number that actually matters — not any single run.)")

    print("\n✅ brain_signal.py — All systems operational!")
    print("=" * 60)