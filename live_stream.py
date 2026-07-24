"""
live_stream.py

Pure Orchestration Layer for the Real-Time Simulated Online P300 BCI.
Maintains architectural symmetry with the offline benchmarking suite by strictly 
using verified public APIs, preventing any leak of feature engineering or 
inference logic.
"""

import time
import numpy as np
from typing import Dict, Any, Generator, Tuple

# Strictly importing public interfaces
from brain_signal import BCISignalGenerator
from classifier import P300Classifier, build_calibration_data
from speller_matrix import SpellerMatrix
from speller_matrix import _softmax

class OnlineBCIEngine:
    """
    Orchestrates live data ingestion, public model inference, and adaptive
    stopping logic without replicating internal algorithms.
    """
    def __init__(
        self,
        matrix: SpellerMatrix,
        classifier_model: P300Classifier,
        target_phrase: str,
        snr_db: float = 6.0,
        max_repetitions: int = 15,
        confidence_threshold: float = 0.85,
        adaptive_stopping: bool = True,
        flash_interval_s: float = 0.125,

        min_adaptive_reps: int = 3,
        seed: int = 2026
    ):
        self.matrix = matrix
        self.clf =  classifier_model
        self.target_phrase = target_phrase
        self.snr_db = snr_db
        self.max_reps = max_repetitions
        self.threshold = confidence_threshold
        self.adaptive_stopping = adaptive_stopping
        self.flash_interval_s = flash_interval_s
        self.min_adaptive_reps = min_adaptive_reps
        self.rng = np.random.RandomState(seed)
        
        # Abstract Data Ingestion Interface (Future-Proof for LSL/BrainFlow Inlet)
        self.signal_source = BCISignalGenerator(snr_db=self.snr_db, seed=seed)
        # Train classifier once
        epochs, labels = build_calibration_data(
        snr_db=self.snr_db,
        n_repetitions=15)
        self.clf.fit(epochs, labels)

        self.eeg_buffer = np.zeros((8, 500))
        self.event_markers = []
        
    def _acquire_epoch(self, is_target: bool) -> np.ndarray:
        """
        True real-time data acquisition abstraction.
        
        Fetches exactly one single discrete EEG epoch corresponding to a single flash event.
        This design isolates the ingestion layer from calibration structures.
        
        To switch to physical hardware later (e.g., OpenBCI, Muse, or LSL), replace the 
        internal simulation call below with a raw hardware frame pointer buffer array read:
            >>> return self.lsl_inlet.pull_chunk()
        """
        # Call the dedicated public simulation interface to generate exactly one isolated epoch array.
        # This replaces the training routine shortcut and removes unnecessary overhead.
        epoch,_,_ = self.signal_source.generate_single_epoch(is_target=is_target)
        return epoch # Returns shape: (channels, samples)

    def spell_character_online(self, target_char: str) -> Generator[Dict[str, Any], None, Tuple[str, int]]:
        """
        Sequentially executes P300 speller cycles. Orchestrates data flow 
        between signal ingestion, public classifier mapping, and stopping criteria.
        """
        target_row, target_col = self.matrix.get_position(target_char)
        
        n_rows, n_cols = self.matrix.n_rows, self.matrix.n_cols
        stimuli_per_rep = n_rows + n_cols
        
        # Master score buffers for accumulated decision functions
        row_scores = np.zeros(n_rows)
        col_scores = np.zeros(n_cols)
        
        flash_count = 0
        chosen_char = ""
        completed_reps = 0
        # Reset visualization buffers for new character
        self.eeg_buffer.fill(0)
        self.event_markers.clear()
        
        for rep in range(1, self.max_reps + 1):
            completed_reps = rep
            # Randomized flash sequence layout schedule for the current repetition block
            flash_sequence = self.rng.permutation(stimuli_per_rep)
            
            for step, flash_id in enumerate(flash_sequence):
                flash_count += 1
                is_row = flash_id < n_rows
                line_idx = flash_id if is_row else flash_id - n_rows
                
                # Verify target status against matrix properties
                is_target = (is_row and line_idx == target_row) or (not is_row and line_idx == target_col)
                
                # 1. Acquire Epoch via Abstracted Data Source Inlet
                epoch = self._acquire_epoch(is_target=is_target)
                
                # Update Rolling EEG Buffer
                window = 8
                self.eeg_buffer[:, :-window] = self.eeg_buffer[:, window:]
                self.eeg_buffer[:, -window:] = epoch[:, :window]
                
                # Shift old event markers
                updated_markers = []
                for pos, label in self.event_markers:
                    pos -= window
                    if pos >= 0:
                        updated_markers.append((pos, label))
                self.event_markers = updated_markers
                
                # Add current flash marker
                self.event_markers.append((
                    self.eeg_buffer.shape[1] - window,
                    "T" if is_target else "NT"
                ))
                
                # 2. Extract Decision Score using Classifier API
                epoch_batch = np.expand_dims(epoch, axis=0) # Shape: (1, channels, samples)
                decision_score = float(self.clf.decision_scores(epoch_batch)[0])
                
                # 3. Accumulate scores across projections
                if is_row:
                    row_scores[line_idx] += decision_score
                else:
                    col_scores[line_idx] += decision_score
                
                # 4. Compute probabilities
                prob_rows = _softmax(row_scores)
                prob_cols = _softmax(col_scores)

                max_row = int(np.argmax(prob_rows))
                max_col = int(np.argmax(prob_cols))
                
                current_prediction = self.matrix.get_character(max_row, max_col)
                current_confidence = min(float(prob_rows[max_row]), float(prob_cols[max_col]))
                
                # Enforce configured pacing interval
                time.sleep(self.flash_interval_s)
                
                # Yield live state payload directly back to UI layout
                yield {
                    "current_repetition": rep,
                    "current_flash_in_rep": step + 1,
                    "total_flashes": flash_count,
                    "target_character": target_char,  # Added for seamless UI tracking
                    "active_flash": {
                        "type": "row" if is_row else "col",
                        "index": line_idx
                    },
                    "row_scores": row_scores.copy(),
                    "col_scores": col_scores.copy(),
                    "current_prediction": current_prediction,
                    "confidence": current_confidence,
                    "live_signal": self.eeg_buffer.copy(),
                    "event_markers": self.event_markers.copy()
                }
                
                # 5. Evaluate Adaptive Stopping boundary threshold criteria
                if self.adaptive_stopping and current_confidence >= self.threshold and rep >= self.min_adaptive_reps:
                    chosen_char = current_prediction
                    break
            
            if chosen_char:
                break
                
        if not chosen_char:
            chosen_char = self.matrix.get_character(np.argmax(row_scores), np.argmax(col_scores))
            
        return chosen_char, completed_reps

    def run_session(self):
        print("Run Session Started")
        for ch in self.target_phrase:
            generator = self.spell_character_online(ch)
            while True:
                try:
                    packet = next(generator)
                    yield packet
                except StopIteration as stop:
                    predicted_char, reps_used = stop.value
                    yield {
                        "event": "character_decoded",
                        "decoded_character": predicted_char,
                        "target_character": ch,
                        "repetitions_used": reps_used
                    }
                    break

if __name__ == "__main__":
    from speller_matrix import SpellerMatrix
    from classifier import P300Classifier
    
    matrix = SpellerMatrix()
    clf = P300Classifier()
    engine = OnlineBCIEngine(matrix=matrix, classifier_model=clf, target_phrase="BCI")
    print("Engine initialized successfully.")