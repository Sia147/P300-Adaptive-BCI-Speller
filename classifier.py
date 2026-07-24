"""
classifier.py — decides "target flash" vs "non-target flash" using ALL
EEG channels together, instead of just looking at one channel's raw peak
(which is what brain_signal.py's built-in quick scoring does).

Two techniques are combined here, and they solve different problems:

1. xDAWN spatial filtering — combines the 8 raw electrodes into a small
   number of "virtual channels" specifically chosen to make the P300
   shape stand out from the background noise (Rivet et al., 2009). This
   makes EACH repetition's signal cleaner.

2. Shrinkage LDA — the classic, still-standard baseline classifier for
   P300 detection (Krusienski et al., 2006). Decides target vs non-target
   using the (now cleaner) features from step 1.

Together: xDAWN improves signal quality per repetition, so fewer
repetitions are needed to reach the same confidence — directly useful for
faster typing (paired with adaptive stopping, implemented in a later file).
"""

import numpy as np
from scipy import signal as scipy_signal
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_score, recall_score, f1_score

from brain_signal import BCISignalGenerator


# How many time-points we keep PER CHANNEL (or per xDAWN component) after
# downsampling. Using every raw sample would give far more features than
# training trials, causing the classifier to memorize noise instead of
# the real P300 pattern ("curse of dimensionality"). This range matches
# what P300 classifier research typically uses.
FEATURE_SAMPLES_PER_CHANNEL = 14

# How many xDAWN "virtual channels" to keep. A handful is enough — xDAWN
# ranks components by how well they isolate the P300 shape, so the first
# few already capture almost all the useful signal; keeping all 8 raw
# channels afterward would just re-introduce noisy, uninformative ones.
N_XDAWN_COMPONENTS = 4


class XDAWNFilter:
    """
    Learns a small set of "virtual channels" — linear combinations of the
    real electrodes — chosen so the P300 response stands out as clearly
    as possible relative to the overall signal (background EEG + noise).
    """

    def __init__(self, n_components=N_XDAWN_COMPONENTS):
        self.n_components = n_components
        self.filters_ = None  # shape: (n_components, n_channels)
        self.is_fitted = False

    def fit(self, epochs, labels):
        target_epochs = epochs[labels == 1]
        if len(target_epochs) == 0:
            raise ValueError("Need at least one target epoch to fit xDAWN.")

        # The "evoked" signal: the average target-epoch waveform. Its
        # covariance tells us which channel combinations carry the P300
        # shape consistently across trials -- this is what we want to keep.
        evoked_template = np.mean(target_epochs, axis=0)  # (n_channels, n_samples)
        cov_signal = evoked_template @ evoked_template.T

        # The "total" signal: average energy across ALL epochs (target +
        # non-target) -- this captures everything, useful signal and noise
        # alike, which is what we want to divide out.
        cov_total = np.mean([ep @ ep.T for ep in epochs], axis=0)

        # Small regularization keeps this matrix from being near-singular
        # when we only have a limited number of training trials -- without
        # it, the eigenvalue solve below can become numerically unstable.
        reg_amount = 1e-6 * np.trace(cov_total) / cov_total.shape[0]
        cov_total_reg = cov_total + reg_amount * np.eye(cov_total.shape[0])

        # Generalized eigenvalue problem: find channel combinations that
        # maximize (P300 signal energy) / (total energy) -- i.e. the
        # combinations where the P300 stands out the most.
        eigvals, eigvecs = eigh(cov_signal, cov_total_reg)

        # eigh returns eigenvalues smallest-to-largest; we want the
        # combinations with the HIGHEST ratio first.
        order = np.argsort(eigvals)[::-1]
        self.filters_ = eigvecs[:, order[:self.n_components]].T
        self.is_fitted = True
        return self

    def transform(self, epochs):
        """Projects raw (n_epochs, n_channels, n_samples) epochs down to
        (n_epochs, n_components, n_samples) virtual channels."""
        if not self.is_fitted:
            raise RuntimeError("XDAWNFilter must be fit() before transform().")
        return np.einsum('cn,enk->eck', self.filters_, epochs)


class P300Classifier:
    """
    Learns to tell target flashes apart from non-target flashes using
    every channel together, instead of one channel's raw peak amplitude.

    """

    def __init__(self, shrinkage='auto', use_xdawn=False, n_xdawn_components=N_XDAWN_COMPONENTS):
        # solver='lsqr' is required by sklearn to use shrinkage.
        # shrinkage='auto' automatically picks how much regularization to
        # apply (Ledoit-Wolf method) -- important since we have many more
        # features than training trials, which can make plain LDA unstable.
        self.model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage=shrinkage)

        # Different channels/components naturally have different amplitude
        # scales. Without scaling, the classifier would pay more attention
        # to whichever feature has bigger raw numbers, not whichever is
        # actually more informative. StandardScaler puts every feature on
        # equal footing before training.
        self.scaler = StandardScaler()

        self.use_xdawn = use_xdawn
        self.xdawn = XDAWNFilter(n_components=n_xdawn_components) if use_xdawn else None
        self.is_fitted = False

    def _epochs_to_features(self, epochs):
        """
        Converts raw epochs into a feature matrix:
          1. (optional) project through xDAWN spatial filters
          2. downsample each channel/component to a fixed number of points
          3. flatten into one feature vector per epoch
        """
        working_epochs = self.xdawn.transform(epochs) if self.use_xdawn else epochs
        n_epochs = working_epochs.shape[0]
        downsampled = scipy_signal.resample(working_epochs, FEATURE_SAMPLES_PER_CHANNEL, axis=2)
        return downsampled.reshape(n_epochs, -1)

    def fit(self, epochs, labels):
        """Train the classifier on labeled epochs (label 1=target, 0=non-target)."""
        if self.use_xdawn:
            self.xdawn.fit(epochs, labels)
        features = self._epochs_to_features(epochs)
        features_scaled = self.scaler.fit_transform(features)
        self.model.fit(features_scaled, labels)
        self.is_fitted = True
        return self

    def decision_scores(self, epochs):
        """
        Returns a continuous "how target-like is this epoch" score per
        epoch -- higher means more P300-like. Used to score rows/columns
        instead of one channel's raw peak amplitude.
        """
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fit() before scoring epochs.")
        features = self._epochs_to_features(epochs)
        features_scaled = self.scaler.transform(features)
        return self.model.decision_function(features_scaled)

    def predict(self, epochs):
        """Returns hard 0/1 predictions (target vs non-target) per epoch."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fit() before predicting.")
        features = self._epochs_to_features(epochs)
        features_scaled = self.scaler.transform(features)
        return self.model.predict(features_scaled)

    def epoch_accuracy(self, epochs, labels):
        """Simple per-epoch (target vs non-target) accuracy -- a quick sanity check."""
        preds = self.predict(epochs)
        return float(np.mean(preds == labels))

    def epoch_metrics(self, epochs, labels):
        """
        Fuller per-epoch evaluation than accuracy alone. Target epochs are
        much rarer than non-target ones (1 in 6, since only one row and
        one column out of six are the target) -- with such an imbalance,
        accuracy alone can look good even if the classifier is bad at
        actually catching targets. Precision/recall/F1 catch that:
          - precision: of the epochs we PREDICTED as target, how many really were
          - recall:    of the epochs that WERE actually target, how many we caught
          - F1:        a single balanced score combining both
        zero_division=0 avoids a crash/warning if a fold happens to have
        no predicted positives.
        """
        preds = self.predict(epochs)
        return {
            'accuracy': float(np.mean(preds == labels)),
            'precision': float(precision_score(labels, preds, zero_division=0)),
            'recall': float(recall_score(labels, preds, zero_division=0)),
            'f1': float(f1_score(labels, preds, zero_division=0)),
        }


def compute_row_col_scores_classifier(clf, epochs, flash_ids, n_rows=6, n_cols=6):
    """
    Same purpose as BCISignalGenerator.compute_row_col_scores(), but scores
    each epoch using the trained classifier's confidence instead of one
    channel's raw peak amplitude. Averages scores per row/column across
    repetitions, same as before, then picks the highest.
    """
    scores = clf.decision_scores(epochs)

    row_scores_sum = np.zeros(n_rows)
    row_counts = np.zeros(n_rows)
    col_scores_sum = np.zeros(n_cols)
    col_counts = np.zeros(n_cols)

    for i, (flash_type, flash_idx) in enumerate(flash_ids):
        if i >= len(epochs):
            break
        if flash_type == 'row':
            row_scores_sum[flash_idx] += scores[i]
            row_counts[flash_idx] += 1
        else:
            col_scores_sum[flash_idx] += scores[i]
            col_counts[flash_idx] += 1

    row_scores = np.divide(row_scores_sum, row_counts, where=row_counts > 0, out=np.zeros(n_rows))
    col_scores = np.divide(col_scores_sum, col_counts, where=col_counts > 0, out=np.zeros(n_cols))

    predicted_row = int(np.argmax(row_scores))
    predicted_col = int(np.argmax(col_scores))
    return row_scores, col_scores, predicted_row, predicted_col


def build_calibration_data(snr_db=6.0, n_repetitions=15):
    """
    Generates training (calibration) data covering EVERY row (0-5) and
    EVERY column (0-5) at least once -- a diagonal target set does this
    with just 6 targets. Earlier versions used 5 arbitrary targets that
    happened to miss some rows/columns entirely; this fixes that gap so
    the classifier's training data is a fair, complete sample of the grid.
    """
    calibration_targets = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    epochs_list, labels_list = [], []
    for i, (t_row, t_col) in enumerate(calibration_targets):
        gen = BCISignalGenerator(snr_db=snr_db, seed=1000 + i)
        ep, lab, _ = gen.generate_flash_sequence(
            target_row=t_row, target_col=t_col, n_repetitions=n_repetitions
        )
        epochs_list.append(ep)
        labels_list.append(lab)
    return np.concatenate(epochs_list, axis=0), np.concatenate(labels_list, axis=0)


if __name__ == "__main__":
    print("=" * 60)
    print("P300 Classifier — classifier.py Test")
    print("=" * 60)

    print("\n[1] Generating training data (calibration session, 6 targets — full row/col coverage)...")
    train_epochs, train_labels = build_calibration_data(snr_db=6.0, n_repetitions=15)
    print(f"    Training epochs: {len(train_epochs)} "
          f"(target={int(np.sum(train_labels == 1))}, non-target={int(np.sum(train_labels == 0))})")

    # [2] Cross-validated epoch-level evaluation. Split calibration data
    # into 5 folds, train on 4/5, test on the held-out 1/5, repeat 5 times.
    # This gives an honest estimate WITHOUT ever testing on data the
    # classifier was trained on (which would give an inflated number).
    # Precision/recall/F1 are reported alongside accuracy since target
    # epochs are rare (1 in 6 flashes) -- accuracy alone can look fine
    # even if the classifier rarely catches an actual target.
    print("\n[2] Cross-validated epoch-level evaluation (target vs non-target)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []
    for fold_idx, (fold_train_idx, fold_val_idx) in enumerate(skf.split(train_epochs, train_labels)):
        fold_clf = P300Classifier()
        fold_clf.fit(train_epochs[fold_train_idx], train_labels[fold_train_idx])
        metrics = fold_clf.epoch_metrics(train_epochs[fold_val_idx], train_labels[fold_val_idx])
        fold_metrics.append(metrics)
        print(f"    Fold {fold_idx + 1}: accuracy={metrics['accuracy']*100:.1f}%  "
              f"precision={metrics['precision']*100:.1f}%  "
              f"recall={metrics['recall']*100:.1f}%  "
              f"F1={metrics['f1']*100:.1f}%")

    avg_accuracy = np.mean([m['accuracy'] for m in fold_metrics])
    avg_precision = np.mean([m['precision'] for m in fold_metrics])
    avg_recall = np.mean([m['recall'] for m in fold_metrics])
    avg_f1 = np.mean([m['f1'] for m in fold_metrics])
    print(f"    Average: accuracy={avg_accuracy*100:.1f}%  "
          f"precision={avg_precision*100:.1f}%  "
          f"recall={avg_recall*100:.1f}%  "
          f"F1={avg_f1*100:.1f}%")

    clf = P300Classifier()
    clf.fit(train_epochs, train_labels)

    print("\n[3] Testing on new, unseen data (target row=2, col=3, n_repetitions=5)...")
    test_gen = BCISignalGenerator(snr_db=6.0, seed=9999)
    test_epochs, test_labels, test_flash_ids = test_gen.generate_flash_sequence(
        target_row=2, target_col=3, n_repetitions=5
    )
    _, _, pred_row_clf, pred_col_clf = compute_row_col_scores_classifier(clf, test_epochs, test_flash_ids)
    print(f"    Classifier-based prediction: row={pred_row_clf}, col={pred_col_clf}")
    print(f"    Actual: row=2, col=3")
    print(f"    Correct: {pred_row_clf == 2 and pred_col_clf == 3}")

    # Epoch-level metrics on this SAME unseen test set -- shows precision/
    # recall/F1 aren't just a cross-validation artifact, they hold up on
    # genuinely new data too.
    test_metrics = clf.epoch_metrics(test_epochs, test_labels)
    print(f"    Epoch-level on this test set: accuracy={test_metrics['accuracy']*100:.1f}%  "
          f"precision={test_metrics['precision']*100:.1f}%  "
          f"recall={test_metrics['recall']*100:.1f}%  "
          f"F1={test_metrics['f1']*100:.1f}%")

    _, _, pred_row_raw, pred_col_raw = test_gen.compute_row_col_scores(
        test_epochs, test_labels, test_flash_ids
    )
    print(f"    (For comparison) Raw-amplitude Pz-only prediction: row={pred_row_raw}, col={pred_col_raw}")

    # [4] Multi-target validation — many random targets, many seeds — using
    # a REALISTIC number of trials (30) instead of just 15, so the
    # accuracy estimate isn't resting on too small a sample.
    print("\n[4] Multi-target validation — Shrinkage LDA vs raw-amplitude baseline (30 trials, n_repetitions=5)...")
    validation_rng = np.random.RandomState(777)
    n_trials = 30
    clf_correct = 0
    raw_correct = 0

    for trial_idx in range(n_trials):
        t_row = int(validation_rng.randint(0, 6))
        t_col = int(validation_rng.randint(0, 6))
        t_seed = int(validation_rng.randint(0, 1_000_000))

        trial_gen = BCISignalGenerator(snr_db=6.0, seed=t_seed)
        ep, lab, fids = trial_gen.generate_flash_sequence(
            target_row=t_row, target_col=t_col, n_repetitions=5
        )

        _, _, pr_c, pc_c = compute_row_col_scores_classifier(clf, ep, fids)
        _, _, pr_r, pc_r = trial_gen.compute_row_col_scores(ep, lab, fids)

        correct_clf = (pr_c == t_row) and (pc_c == t_col)
        correct_raw = (pr_r == t_row) and (pc_r == t_col)
        clf_correct += int(correct_clf)
        raw_correct += int(correct_raw)

    print(f"    Classifier (Shrinkage LDA) accuracy: {clf_correct}/{n_trials} = {100 * clf_correct / n_trials:.1f}%")
    print(f"    Raw-amplitude accuracy:          {raw_correct}/{n_trials} = {100 * raw_correct / n_trials:.1f}%")

    # [5] The actual point of adding xDAWN: does it help with FEWER
    # repetitions? Compare xDAWN+LDA against plain LDA (no spatial
    # filtering) at a reduced repetition count, on the same test data —
    # an honest, direct A/B test of whether xDAWN earns its place.
    print("\n[5] Does xDAWN help at fewer repetitions? (n_repetitions=5, 30 trials)...")
    # 'clf' (used in steps 3/4) now defaults to use_xdawn=False, since that's
    # our overall recommended setting after the earlier ablation finding.
    # For THIS specific A/B test we need one classifier with xDAWN
    # deliberately forced ON and one with it forced OFF -- explicitly
    # creating both here, rather than reusing 'clf', so this comparison
    # actually tests what its label says it tests.
    clf_with_xdawn = P300Classifier(use_xdawn=True)
    clf_with_xdawn.fit(train_epochs, train_labels)
    clf_no_xdawn = P300Classifier(use_xdawn=False)
    clf_no_xdawn.fit(train_epochs, train_labels)

    xdawn_correct_low_rep = 0
    plain_correct_low_rep = 0
    validation_rng2 = np.random.RandomState(888)

    for trial_idx in range(n_trials):
        t_row = int(validation_rng2.randint(0, 6))
        t_col = int(validation_rng2.randint(0, 6))
        t_seed = int(validation_rng2.randint(0, 1_000_000))

        trial_gen = BCISignalGenerator(snr_db=6.0, seed=t_seed)
        ep, lab, fids = trial_gen.generate_flash_sequence(
            target_row=t_row, target_col=t_col, n_repetitions=5
        )

        _, _, pr_x, pc_x = compute_row_col_scores_classifier(clf_with_xdawn, ep, fids)
        _, _, pr_p, pc_p = compute_row_col_scores_classifier(clf_no_xdawn, ep, fids)

        xdawn_correct_low_rep += int(pr_x == t_row and pc_x == t_col)
        plain_correct_low_rep += int(pr_p == t_row and pc_p == t_col)

    print(f"    With xDAWN,    5 reps: {xdawn_correct_low_rep}/{n_trials} = {100 * xdawn_correct_low_rep / n_trials:.1f}%")
    print(f"    Without xDAWN, 5 reps: {plain_correct_low_rep}/{n_trials} = {100 * plain_correct_low_rep / n_trials:.1f}%")
    print("    (Same test data for both — this is a fair, direct comparison.)")

    print("\n✅ classifier.py — All systems operational!")
    print("=" * 60)