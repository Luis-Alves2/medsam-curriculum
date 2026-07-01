import logging
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

logger = logging.getLogger(__name__)


class CurriculumManager:
    """
    Manages difficulty scores and weighted sampling for DCL training.
    Args:
        filenames, lambda_var, pred_window, score_min_weight
    """

    def __init__(
        self,
        filenames: List[str],
        lambda_var: float = 0.5,
        pred_window: int = 3,
        score_min_weight: float = 0.1,
        ema_alpha: float = 1.0,
    ):
        self.filenames = filenames
        self.lambda_var = lambda_var
        self.pred_window = pred_window
        self.score_min_weight = score_min_weight

        n = len(filenames)
        self.filename_to_idx: Dict[str, int] = {f: i for i, f in enumerate(filenames)}

        self.scores: np.ndarray = np.ones(n, dtype=np.float32)
        
        self.loss_weights: np.ndarray = np.ones(n, dtype=np.float32)

        self.pred_history: List[deque] = [
            deque(maxlen=pred_window) for _ in range(n)
        ]
        self.loss_history: List[deque] = [
            deque(maxlen=pred_window) for _ in range(n)
        ]

        self._epoch_buffer: Dict[str, Tuple[np.ndarray, float]] = {}

        # How many times rerank() has been called (for logging)
        self._rerank_count: int = 0
        
        self.ema_alpha: float = ema_alpha

    def collect(
        self,
        filenames: List[str],
        preds: torch.Tensor,
        losses: torch.Tensor,
    ) -> None:
        """
        Accumulate per-sample predictions and losses for the current epoch.

        Args:
            filenames:, preds, losses
        """
        if not hasattr(self, '_debug_printed'):
            print(f"[DCL DEBUG] collect() called with filenames: {filenames[:2]}")
            print(f"[DCL DEBUG] known filenames sample: {self.filenames[:2]}")
            self._debug_printed = True
            
        if not hasattr(self, '_debug_printed2'):
            print(f"[DCL DEBUG] _epoch_buffer size after collect: {len(self._epoch_buffer)}")
            self._debug_printed2 = True
        
        
        preds_np = preds.detach().cpu().squeeze(1).numpy()   # (B, H, W)
        losses_np = losses.detach().cpu().numpy()             # (B,)

        for fname, pred, loss in zip(filenames, preds_np, losses_np):
            #print(f"[DCL DEBUG] storing fname='{fname}', type={type(fname)}, loss={loss:.4f}")
            self._epoch_buffer[fname] = (pred.astype(np.float32), float(loss))

    def commit_epoch(self) -> None:
    
        print(f"[DCL DEBUG] commit_epoch: buffer has {len(self._epoch_buffer)} entries")
        
        for fname, (pred, loss) in self._epoch_buffer.items():
            idx = self.filename_to_idx.get(fname)
            if idx is not None:
                self.pred_history[idx].append(pred)
                self.loss_history[idx].append(loss)

        self._epoch_buffer.clear()

    def rerank(self) -> None:

        print(f"[DCL DEBUG] rerank: checking _epoch_buffer size: {len(self._epoch_buffer)}")
        filled = sum(1 for h in self.pred_history if len(h) > 0)
        print(f"[DCL DEBUG] rerank: pred_history filled slots: {filled}/{len(self.filenames)}")
        
        
        n = len(self.filenames)
        dice_losses = np.zeros(n, dtype=np.float32)
        temp_vars   = np.zeros(n, dtype=np.float32)

        #for fname, (_, loss) in self._epoch_buffer.items():
        #    idx = self.filename_to_idx.get(fname)
        #    if idx is None:
        
        for idx in range(n):
            if len(self.loss_history[idx]) == 0:
                continue
            dice_losses[idx] = float(np.mean(list(self.loss_history[idx])))

            history = self.pred_history[idx]
            if len(history) >= 2:
                stack = np.stack(list(history), axis=0)   # (T, H, W)
                temp_vars[idx] = float(np.mean(np.var(stack, axis=0)))

        dice_norm = _safe_normalise(dice_losses)
        var_norm  = _safe_normalise(temp_vars)

        raw_scores = dice_norm + self.lambda_var * var_norm

        no_data_mask = (dice_losses == 0) & (temp_vars == 0)
        if no_data_mask.any() and not no_data_mask.all():
            raw_scores[no_data_mask] = raw_scores[~no_data_mask].mean()

        #self.scores = raw_scores.astype(np.float32)
        
        # EMA blend: alpha=1.0 means no smoothing (pure current score)
        self.scores = (self.ema_alpha * raw_scores + 
                      (1.0 - self.ema_alpha) * self.scores).astype(np.float32)

        mean_score = self.scores.mean()
        if mean_score > 1e-8:
            self.loss_weights = (self.scores / mean_score).astype(np.float32)
        else:
            self.loss_weights = np.ones(n, dtype=np.float32)

        self._rerank_count += 1
        logger.info(
            f"[DCL] Rerank #{self._rerank_count}: "
            f"score mean={self.scores.mean():.4f}, "
            f"max={self.scores.max():.4f}, "
            f"min={self.scores.min():.4f}, "
            f"top-25% threshold={np.percentile(self.scores, 75):.4f}"
        )

    def get_sampler(self, dataset: Dataset) -> WeightedRandomSampler:

        n = len(dataset)
        assert n == len(self.filenames), (
            f"Dataset length {n} does not match "
            f"CurriculumManager filenames count {len(self.filenames)}"
        )

        mean_score = self.scores.mean()
        min_weight = self.score_min_weight * mean_score
        weights = np.maximum(self.scores, min_weight)

        weights_tensor = torch.from_numpy(weights).double()

        return WeightedRandomSampler(
            weights=weights_tensor,
            num_samples=n,
            replacement=True,
        )

    def get_loss_weight(self, filename: str) -> float:

        idx = self.filename_to_idx.get(filename)
        if idx is None:
            return 1.0
        return float(self.loss_weights[idx])

    def get_hard_quartile_indices(self) -> np.ndarray:

        threshold = np.percentile(self.scores, 75)
        return np.where(self.scores >= threshold)[0]

    def get_score_summary(self) -> Dict[str, float]:

        return {
            "mean":   float(self.scores.mean()),
            "std":    float(self.scores.std()),
            "max":    float(self.scores.max()),
            "min":    float(self.scores.min()),
            "p75":    float(np.percentile(self.scores, 75)),
            "p25":    float(np.percentile(self.scores, 25)),
        }

    def state_dict(self) -> dict:

        return {
            "filenames":    self.filenames,
            "lambda_var":   self.lambda_var,
            "pred_window":  self.pred_window,
            "score_min_weight": self.score_min_weight,
            "scores":       self.scores,
            "loss_weights": self.loss_weights,
            "pred_history": [list(dq) for dq in self.pred_history],
            "rerank_count": self._rerank_count,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "CurriculumManager":

        cm = cls(
            filenames=state["filenames"],
            lambda_var=state["lambda_var"],
            pred_window=state["pred_window"],
            score_min_weight=state["score_min_weight"],
        )
        cm.scores       = state["scores"]
        cm.loss_weights = state["loss_weights"]
        cm._rerank_count = state["rerank_count"]
        for i, hist_list in enumerate(state["pred_history"]):
            for pred in hist_list:
                cm.pred_history[i].append(pred)
        return cm


def _safe_normalise(arr: np.ndarray) -> np.ndarray:

    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)
