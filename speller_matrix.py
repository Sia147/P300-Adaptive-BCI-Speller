"""
speller_matrix.py — the on-screen character grid for the P300 speller.

This file has three jobs:
  1. Know which character sits at which (row, col) position on the grid.
  2. Talk to brain_signal.py to simulate flashing that grid.
  3. Decide WHEN to stop flashing for a letter (adaptive repetitions) --
     using classifier.py's trained model to check confidence after each
     repetition, instead of always doing a fixed number of repetitions.

This implementation is inspired by the classic P300 speller proposed by
Farwell & Donchin (1988).

"""

import numpy as np
from brain_signal import BCISignalGenerator
from classifier import P300Classifier, compute_row_col_scores_classifier, build_calibration_data


# Timing values from the classic row/column speller paradigm. These describe
# how the STIMULUS (the flashing grid) behaves, not the brain's response to
# it -- so they live here, not in brain_signal.py. Used below to compute
# how long a real user would take per letter, for the ITR calculation.
FLASH_DURATION_MS = 100     # how long one row/column stays highlighted
ISI_MS = 75                 # gap between one flash and the next


def compute_itr(accuracy, n_choices, avg_repetitions, n_flashes_per_repetition,
                 flash_duration_ms=FLASH_DURATION_MS, isi_ms=ISI_MS):
    """
    Information Transfer Rate (ITR) -- the standard speed+accuracy combined
    metric for BCI spellers (Wolpaw et al., 1998, 2002), measured in bits
    per minute. It answers: "how fast is this speller actually typing
    USEFUL information", combining both how many repetitions it took AND
    how often it was right -- a fast-but-wrong speller and a slow-but-right
    one can end up with similar ITR, which is the point of using one
    combined number instead of accuracy and speed separately.

    accuracy: fraction correct (0 to 1), e.g. 0.9 for 90%
    n_choices: how many possible characters the grid has (e.g. 42)
    avg_repetitions: average repetitions used per selected character
    n_flashes_per_repetition: how many flashes happen in ONE repetition
        (rows + columns, e.g. 6+7=13 for our grid)
    """
    # Clamp accuracy away from exactly 0 or 1 -- the bits-per-selection
    # formula below involves log(accuracy) and log(1-accuracy), which are
    # undefined at exactly 0 or 1. This has almost no effect on the result
    # since we're only nudging it by a tiny amount.
    p = min(max(accuracy, 1e-6), 1 - 1e-6)
    n = n_choices

    # Wolpaw's bits-per-selection formula: how many bits of information
    # one correct/incorrect selection actually conveys, given there were
    # N possible choices and the selection was right with probability p.
    bits_per_selection = (
        np.log2(n) + p * np.log2(p) + (1 - p) * np.log2((1 - p) / (n - 1))
    )
    bits_per_selection = max(bits_per_selection, 0.0)  # never negative

    time_per_flash_s = (flash_duration_ms + isi_ms) / 1000.0
    time_per_selection_s = avg_repetitions * n_flashes_per_repetition * time_per_flash_s

    itr_bits_per_min = bits_per_selection * (60.0 / time_per_selection_s) if time_per_selection_s > 0 else 0.0

    return {
        'bits_per_selection': float(bits_per_selection),
        'time_per_selection_s': float(time_per_selection_s),
        'itr_bits_per_min': float(itr_bits_per_min),
    }

# Standard 6x6 letter/digit grid.
DEFAULT_GRID = [
    ['A', 'B', 'C', 'D', 'E', 'F'],
    ['G', 'H', 'I', 'J', 'K', 'L'],
    ['M', 'N', 'O', 'P', 'Q', 'R'],
    ['S', 'T', 'U', 'V', 'W', 'X'],
    ['Y', 'Z', '1', '2', '3', '4'],
    ['5', '6', '7', '8', '9', '_']
]

# ---- Adaptive repetition settings ----
# Instead of always flashing the grid a fixed number of times per letter,
# we check the classifier's confidence after each repetition (once we've
# done at least MIN_REPETITIONS) and stop as soon as it's confident enough.
# This is the standard "dynamic stopping" idea used in real P300 speller
# research to type faster without sacrificing much accuracy.
MIN_REPETITIONS = 3        # always do at least this many, even if confident sooner
MAX_REPETITIONS = 15       # hard ceiling -- never exceed this, even if never confident
TARGET_REPETITIONS = 5     # the "typical case" we're aiming for on average
CONFIDENCE_THRESHOLD = 0.80  # stop early once this confident (95%)


def _softmax(scores):
    """
    Turns a list of raw scores into probabilities that add up to 1 --
    used to turn "row 2 has the highest score" into "row 2 has a 92%
    chance of being the target row", which is what we actually compare
    against the confidence threshold.
    """
    shifted = scores - np.max(scores)  # for numerical stability
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


class SpellerMatrix:
    """
    Holds the character grid and converts between a character and its
    (row, col) position -- in both directions.
    """

    def __init__(self, grid=None):
        self.grid = grid if grid is not None else DEFAULT_GRID
        self.n_rows = len(self.grid)
        self.n_cols = len(self.grid[0])
        self._validate_grid()

        # Reverse lookup (character -> position) built once here, so we
        # don't have to search the whole grid every time we pick a target.
        self._char_to_pos = {}
        for r in range(self.n_rows):
            for c in range(self.n_cols):
                self._char_to_pos[self.grid[r][c]] = (r, c)

    def _validate_grid(self):
        # Every row must be the same width, and no character can appear
        # twice -- if it did, we wouldn't know which position it "really"
        # means when converting a predicted (row, col) back to a letter.
        row_lengths = {len(row) for row in self.grid}
        if len(row_lengths) != 1:
            raise ValueError("All rows in the grid must have the same number of columns.")

        seen = set()
        for row in self.grid:
            for ch in row:
                if ch in seen:
                    raise ValueError(f"Character '{ch}' appears more than once in the grid.")
                seen.add(ch)

    def get_character(self, row, col):
        """Given a (row, col), return the character sitting there."""
        if not (0 <= row < self.n_rows and 0 <= col < self.n_cols):
            raise IndexError(f"Position ({row},{col}) is outside the {self.n_rows}x{self.n_cols} grid.")
        return self.grid[row][col]

    def get_position(self, character):
        """Given a character, return its (row, col) -- used to set a target."""
        character = character.upper()
        if character not in self._char_to_pos:
            raise ValueError(f"Character '{character}' is not in this speller grid.")
        return self._char_to_pos[character]

    def display(self):
        """Plain text preview of the grid layout -- just for reading, not a real UI."""
        return '\n'.join(' '.join(f'{ch:>2}' for ch in row) for row in self.grid)


class SpellerSession:
    """
    Connects SpellerMatrix (the grid), BCISignalGenerator (the brain
    signal simulator), and optionally a trained P300Classifier, so we can
    simulate spelling real characters and words -- either with a fixed
    number of repetitions, or adaptively (stopping early once confident).
    """

    def __init__(self, matrix=None, snr_db=6.0, n_repetitions=15, seed=42, classifier=None):
        self.matrix = matrix if matrix is not None else SpellerMatrix()
        self.snr_db = snr_db
        self.n_repetitions = n_repetitions
        self.base_seed = seed
        self.classifier = classifier  # only required for the _adaptive methods

    def spell_character(self, target_char, seed=None):
        """
        Simulates the full flash sequence for ONE target character, always
        using a FIXED number of repetitions (self.n_repetitions), and the
        simple raw-amplitude (Pz-only) scoring from brain_signal.py.
        Kept as the simple baseline method -- see spell_character_adaptive
        for the faster, classifier-driven version.
        """
        target_row, target_col = self.matrix.get_position(target_char)
        trial_seed = seed if seed is not None else self.base_seed

        gen = BCISignalGenerator(snr_db=self.snr_db, seed=trial_seed)
        epochs, labels, flash_ids = gen.generate_flash_sequence(
            target_row=target_row, target_col=target_col,
            n_rows=self.matrix.n_rows, n_cols=self.matrix.n_cols,
            n_repetitions=self.n_repetitions
        )
        row_scores, col_scores, pred_row, pred_col = gen.compute_row_col_scores(epochs, labels, flash_ids,
        n_rows=self.matrix.n_rows,n_cols=self.matrix.n_cols)
        print("\n--- Debug ---")
        print(f"Target Character: {target_char}")
        print(f"Target Position : ({target_row}, {target_col})")
        print(f"Row Scores      : {row_scores}")
        print(f"Column Scores   : {col_scores}")
        print(f"Predicted Pos   : ({pred_row}, {pred_col})")

        try:
            predicted_char = self.matrix.get_character(pred_row, pred_col)
        except IndexError:
            predicted_char = None

        return {
            'target_char': target_char.upper(),
            'predicted_char': predicted_char,
            'target_row': target_row, 'target_col': target_col,
            'predicted_row': pred_row, 'predicted_col': pred_col,
            'correct': predicted_char == target_char.upper(),
            'repetitions_used': self.n_repetitions,
        }
    def spell_character_classifier(self, target_char, seed=None):
        
        """Simulates spelling ONE target character using a FIXED number of
    repetitions, but predicts the target row/column using the trained
    P300Classifier instead of the raw Pz-amplitude baseline."""

        if self.classifier is None:
            raise RuntimeError(
            "spell_character_classifier needs a trained classifier -- "
            "pass one via SpellerSession(classifier=...).")
        target_row, target_col = self.matrix.get_position(target_char)
        trial_seed = seed if seed is not None else self.base_seed
        gen = BCISignalGenerator(snr_db=self.snr_db, seed=trial_seed)
        epochs, labels, flash_ids = gen.generate_flash_sequence(
        target_row=target_row,
        target_col=target_col,
        n_rows=self.matrix.n_rows,
        n_cols=self.matrix.n_cols,
        n_repetitions=self.n_repetitions)
        
        row_scores, col_scores, pred_row, pred_col = compute_row_col_scores_classifier(
        self.classifier,
        epochs,
        flash_ids,
        n_rows=self.matrix.n_rows,
        n_cols=self.matrix.n_cols)
        try:
            predicted_char = self.matrix.get_character(pred_row, pred_col)
        except IndexError:
            predicted_char = None
            
        return {
        'target_char': target_char.upper(),
        'predicted_char': predicted_char,
        'target_row': target_row,
        'target_col': target_col,
        'predicted_row': pred_row,
        'predicted_col': pred_col,
        'correct': predicted_char == target_char.upper(),
        'repetitions_used': self.n_repetitions,}

    def spell_character_adaptive(self, target_char, seed=None):
        """
        Simulates flashing the grid ONE repetition at a time, checking the
        classifier's confidence after each one (once past MIN_REPETITIONS).
        Stops as soon as confidence crosses CONFIDENCE_THRESHOLD, or after
        MAX_REPETITIONS if it never gets there -- in which case we still
        return the best guess we have so far, rather than failing.
        """
        if self.classifier is None:
            raise RuntimeError(
                "spell_character_adaptive needs a trained classifier -- "
                "pass one via SpellerSession(classifier=...)."
            )

        target_row, target_col = self.matrix.get_position(target_char)
        trial_seed = seed if seed is not None else self.base_seed

        # One generator, reused across the loop below, so each repetition
        # draws genuinely new random EEG -- not the same data replayed.
        gen = BCISignalGenerator(snr_db=self.snr_db, seed=trial_seed)

        accumulated_epochs = []
        accumulated_flash_ids = []
        pred_row, pred_col, confidence = 0, 0, 0.0
        reps_used = 0

        for rep in range(1, MAX_REPETITIONS + 1):
            # Flash just ONE repetition (all rows + all columns, once).
            ep, lab, fids = gen.generate_flash_sequence(
                target_row=target_row, target_col=target_col,
                n_rows=self.matrix.n_rows, n_cols=self.matrix.n_cols,
                n_repetitions=1, start_repetition_index=rep - 1
            )
            accumulated_epochs.append(ep)
            accumulated_flash_ids.extend(fids)
            reps_used = rep

            all_epochs_so_far = np.concatenate(accumulated_epochs, axis=0)
            row_scores, col_scores, pred_row, pred_col = compute_row_col_scores_classifier(
                self.classifier, all_epochs_so_far, accumulated_flash_ids,
                n_rows=self.matrix.n_rows, n_cols=self.matrix.n_cols
            )

            # Turn scores into probabilities, and use the LOWER of the two
            # (row confidence, col confidence) as the overall confidence --
            # we need to be sure about BOTH to be sure about the letter.
            row_confidence = float(np.max(_softmax(row_scores)))
            col_confidence = float(np.max(_softmax(col_scores)))
            confidence = min(row_confidence, col_confidence)

            if rep >= MIN_REPETITIONS and confidence >= CONFIDENCE_THRESHOLD:
                break
            # If we reach MAX_REPETITIONS without crossing the threshold,
            # the loop just ends naturally -- we return the best guess we
            # have (pred_row, pred_col from the last repetition) instead
            # of leaving the user stuck with no answer at all.

        try:
            predicted_char = self.matrix.get_character(pred_row, pred_col)
        except IndexError:
            predicted_char = None

        return {
            'target_char': target_char.upper(),
            'predicted_char': predicted_char,
            'target_row': target_row, 'target_col': target_col,
            'predicted_row': pred_row, 'predicted_col': pred_col,
            'correct': predicted_char == target_char.upper(),
            'repetitions_used': reps_used,
            'confidence': confidence,
        }

    def spell_phrase(self, phrase, verbose=True):
        """
        Simulates spelling a whole phrase with FIXED repetitions per letter
        (the simple baseline -- see spell_phrase_adaptive for the faster
        version). Each character gets its own random seed, so every letter
        has genuinely independent EEG noise.
        """
        phrase = phrase.upper()
        rng = np.random.RandomState(self.base_seed)
        results = []

        for char in phrase:
            char_seed = int(rng.randint(0, 1_000_000))
            result = self.spell_character(char, seed=char_seed)
            results.append(result)
            if verbose:
                mark = "✅" if result['correct'] else "❌"
                print(f"    target='{result['target_char']}'  "
                      f"predicted='{result['predicted_char']}'  {mark}")

        n_correct = sum(r['correct'] for r in results)
        accuracy = 100.0 * n_correct / len(results) if results else 0.0
        spelled_output = ''.join(r['predicted_char'] or '_' for r in results)

        n_flashes_per_rep = self.matrix.n_rows + self.matrix.n_cols
        itr = compute_itr(
            accuracy=accuracy / 100.0,
            n_choices=self.matrix.n_rows * self.matrix.n_cols,
            avg_repetitions=self.n_repetitions,
            n_flashes_per_repetition=n_flashes_per_rep,
        )

        return {
            'results': results,
            'accuracy': accuracy,
            'n_correct': n_correct,
            'n_total': len(results),
            'spelled_output': spelled_output,
            'itr': itr,
        }
    
    def spell_phrase_classifier(self, phrase, verbose=True):
        
        """Simulates spelling a whole phrase with a FIXED number of repetitions
    per character, using the trained P300Classifier for row/column
    prediction instead of the raw Pz-amplitude baseline."""

        if self.classifier is None:
            raise RuntimeError("spell_phrase_classifier needs a trained classifier --"
            "pass one via SpellerSession(classifier=...).")
        
        phrase = phrase.upper()
        rng = np.random.RandomState(self.base_seed)
        results = []
        
        for char in phrase:
            char_seed = int(rng.randint(0, 1_000_000))
            result = self.spell_character_classifier(char, seed=char_seed)
            results.append(result)
            
            if verbose:
                mark = "✅" if result["correct"] else "❌"
                print(f"    target='{result['target_char']}'  "
                f"predicted='{result['predicted_char']}'  {mark}")
            
        n_correct = sum(r["correct"] for r in results)
        accuracy = 100.0 * n_correct / len(results) if results else 0.0
        spelled_output = "".join(r["predicted_char"] or "_" for r in results)
        n_flashes_per_rep = self.matrix.n_rows + self.matrix.n_cols
        itr = compute_itr(
        accuracy=accuracy / 100.0,
        n_choices=self.matrix.n_rows * self.matrix.n_cols,
        avg_repetitions=self.n_repetitions,
        n_flashes_per_repetition=n_flashes_per_rep,)
        
        return {
        "results": results,
        "accuracy": accuracy,
        "n_correct": n_correct,
        "n_total": len(results),
        "spelled_output": spelled_output,
        "itr": itr,}

    def spell_phrase_adaptive(self, phrase, verbose=True):
        """
        Same as spell_phrase(), but each character uses adaptive
        repetitions instead of a fixed count -- easy letters finish fast,
        hard ones take longer, and the average is reported at the end.
        """
        phrase = phrase.upper()
        rng = np.random.RandomState(self.base_seed)
        results = []

        for char in phrase:
            char_seed = int(rng.randint(0, 1_000_000))
            result = self.spell_character_adaptive(char, seed=char_seed)
            results.append(result)
            if verbose:
                mark = "✅" if result['correct'] else "❌"
                print(f"    target='{result['target_char']}'  "
                      f"predicted='{result['predicted_char']}'  {mark}  "
                      f"(reps={result['repetitions_used']}, "
                      f"confidence={result['confidence']*100:.1f}%)")

        n_correct = sum(r['correct'] for r in results)
        accuracy = 100.0 * n_correct / len(results) if results else 0.0
        spelled_output = ''.join(r['predicted_char'] or '_' for r in results)
        avg_repetitions = float(np.mean([r['repetitions_used'] for r in results])) if results else 0.0

        n_flashes_per_rep = self.matrix.n_rows + self.matrix.n_cols
        itr = compute_itr(
            accuracy=accuracy / 100.0,
            n_choices=self.matrix.n_rows * self.matrix.n_cols,
            avg_repetitions=avg_repetitions,
            n_flashes_per_repetition=n_flashes_per_rep,
        )

        return {
            'results': results,
            'accuracy': accuracy,
            'n_correct': n_correct,
            'n_total': len(results),
            'spelled_output': spelled_output,
            'avg_repetitions': avg_repetitions,
            'itr': itr,
        }


if __name__ == "__main__":
    print("=" * 60)
    print("Speller Matrix — speller_matrix.py Test")
    print("=" * 60)

    matrix = SpellerMatrix()
    print("\n[1] Character grid layout:")
    print(matrix.display())

    print("\n[2] Encode/decode sanity check...")
    row, col = matrix.get_position('P')
    back = matrix.get_character(row, col)
    print(f"    'P' -> position ({row},{col}) -> back to character '{back}'")
    assert back == 'P', "Encode/decode mismatch!"
    print("    Encode/decode consistent ✅")

    print("\n[3] Spelling a single character ('H'), fixed 15 repetitions using Raw Method...")
    session = SpellerSession(matrix=matrix, snr_db=6.0, n_repetitions=15, seed=42)
    single_result = session.spell_character('H')
    mark = "✅" if single_result['correct'] else "❌"
    print(f"    target='{single_result['target_char']}'  "
          f"predicted='{single_result['predicted_char']}'  {mark}")
    
    print("\n[4] Training classifier for classifier-based spelling...")
    cal_epochs, cal_labels = build_calibration_data(snr_db=6.0, n_repetitions=15)
    trained_clf = P300Classifier()
    trained_clf.fit(cal_epochs, cal_labels)
    print(f"    Trained on {len(cal_epochs)} calibration epochs.")

    print("\n[5] Spelling a single character ('H'), fixed 15 repetitions using Classifier...")
    classifier_session = SpellerSession(
    matrix=matrix,
    snr_db=6.0,
    n_repetitions=15,
    seed=42,
    classifier=trained_clf)
    single_result = classifier_session.spell_character_classifier("H")
    mark = "✅" if single_result["correct"] else "❌"
    print(f"    target='{single_result['target_char']}'  "
    f"predicted='{single_result['predicted_char']}'  {mark}")
    
    print("\n[6] Spelling a name (\"SHREYA\"), fixed 15 repetitions using Raw Method...")
    phrase_result = session.spell_phrase("SHREYA")
    print(f"\n    Spelled output: '{phrase_result['spelled_output']}'")
    print(f"    Accuracy: {phrase_result['n_correct']}/{phrase_result['n_total']} "
          f"= {phrase_result['accuracy']:.1f}%")
    print(f"    ITR: {phrase_result['itr']['itr_bits_per_min']:.2f} bits/min "
          f"({phrase_result['itr']['time_per_selection_s']:.1f}s per letter)")
    
    print("\n[7] Spelling a name (\"SHREYA\"), fixed 15 repetitions using Classifier...")
    classifier_session = SpellerSession(
    matrix=matrix,
    snr_db=6.0,
    n_repetitions=15,
    seed=42,
    classifier=trained_clf)
    classifier_phrase_result = classifier_session.spell_phrase_classifier("SHREYA")
    print(f"\n    Spelled output: '{classifier_phrase_result['spelled_output']}'")
    print(f"    Accuracy: {classifier_phrase_result['n_correct']}/{classifier_phrase_result['n_total']} "
      f"= {classifier_phrase_result['accuracy']:.1f}%")
    print(f"    ITR: {classifier_phrase_result['itr']['itr_bits_per_min']:.2f} bits/min "
      f"({classifier_phrase_result['itr']['time_per_selection_s']:.1f}s per letter)")

    # Train a classifier (a one-time "calibration session") so we can
    # demonstrate adaptive-repetition spelling. This uses the same
    # training setup as classifier.py's own demo, reused here since both
    # files need it.
    print("\n[8] Training classifier for adaptive spelling (calibration session)...")
    cal_epochs, cal_labels = build_calibration_data(snr_db=6.0, n_repetitions=15)
    trained_clf = P300Classifier()  # xDAWN off by default -- see classifier.py's ablation finding
    trained_clf.fit(cal_epochs, cal_labels)
    print(f"    Trained on {len(cal_epochs)} calibration epochs.")

    # Adaptive-repetition spelling -- the actual point of this feature:
    # type the same phrase, but let each letter stop as soon as the
    # classifier is confident, instead of always doing a fixed count.
    print("\n[9] Spelling \"HELLO\" with ADAPTIVE repetitions "
          f"(min={MIN_REPETITIONS}, max={MAX_REPETITIONS}, threshold={CONFIDENCE_THRESHOLD*100:.0f}%)...")
    adaptive_session = SpellerSession(matrix=matrix, snr_db=6.0, seed=123, classifier=trained_clf)
    adaptive_result = adaptive_session.spell_phrase_adaptive("HELLO")
    print(f"\n    Spelled output: '{adaptive_result['spelled_output']}'")
    print(f"    Accuracy: {adaptive_result['n_correct']}/{adaptive_result['n_total']} "
          f"= {adaptive_result['accuracy']:.1f}%")
    print(f"    Average repetitions used per letter: {adaptive_result['avg_repetitions']:.1f} "
          f"(vs a fixed 15 for the non-adaptive method)")
    print(f"    ITR: {adaptive_result['itr']['itr_bits_per_min']:.2f} bits/min "
          f"({adaptive_result['itr']['time_per_selection_s']:.1f}s per letter)")
    print(f"    (Compare to [4]'s ITR -- this is the actual speed benefit of adaptive stopping,")
    print(f"     measured in one standard combined speed+accuracy number.)")

    print("\n✅ speller_matrix.py — All systems operational!")
    print("=" * 60)