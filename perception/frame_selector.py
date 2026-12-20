"""Smart frame selection combining multiple lightweight change signals.

Avoids wasting expensive AI perception on identical frames, cursor flicker,
or minor noise while guaranteeing periodic refresh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from capture.frame_buffer import ScreenFrame


@dataclass
class FrameComparison:
    """Quantitative comparison between two consecutive or reference frames."""

    pixel_diff: float           # Normalized mean absolute difference in [0, 1]
    mse: float                  # Normalized mean squared error in [0, 1]
    ssim_proxy: float           # Simplified global SSIM in [-1, 1] (1 = identical)
    dhash_distance: int         # Hamming distance between 64-bit difference hashes
    changed_ratio: float        # Fraction of thumbnail pixels changing by > noise floor
    window_changed: bool        # Foreground window title changed
    semantic_changed: bool      # External accessibility/DOM change hint
    elapsed_since_last: float   # Seconds since last selected frame
    periodic_refresh: bool      # Forced refresh due to max staleness timer
    selected: bool
    reasons: list[str] = field(default_factory=list)


def compute_dhash(thumbnail: bytes, width: int, height: int) -> int:
    """Compute a 64-bit perceptual difference hash (8x8 comparisons)."""
    if not thumbnail or width < 2 or height < 1:
        return 0
    # Sample a 9x8 grid from the grayscale thumbnail.
    h = 0
    bit = 0
    for gy in range(8):
        sy = min(height - 1, int(gy * height / 8))
        row_off = sy * width
        for gx in range(8):
            x0 = min(width - 1, int(gx * width / 9))
            x1 = min(width - 1, int((gx + 1) * width / 9))
            if thumbnail[row_off + x0] > thumbnail[row_off + x1]:
                h |= 1 << bit
            bit += 1
    return h


def hamming_distance(a: int, b: int) -> int:
    """Count differing bits between two integer hashes."""
    return (a ^ b).bit_count()


def compare_thumbnails(
    prev: bytes,
    curr: bytes,
    width: int,
    height: int,
    noise_floor: int = 8,
) -> tuple[float, float, float, float, int]:
    """Return (mad_norm, mse_norm, ssim_proxy, changed_ratio, dhash_dist).

    Uses vectorized NumPy when available, with exact stdlib fallback.
    """
    n = min(len(prev), len(curr))
    if n == 0:
        return 0.0, 0.0, 1.0, 0.0, 0

    try:
        import numpy as np  # type: ignore[import-not-found]

        x = np.frombuffer(prev, dtype=np.uint8, count=n).astype(np.float64)
        y = np.frombuffer(curr, dtype=np.uint8, count=n).astype(np.float64)
        diff = np.abs(x - y)
        mad_norm = float(diff.mean() / 255.0)
        mse_norm = float(np.mean(diff * diff) / (255.0 * 255.0))
        changed_ratio = float(np.mean(diff > noise_floor))

        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        mx = float(x.mean())
        my = float(y.mean())
        vx = max(0.0, float(np.mean((x - mx) ** 2)))
        vy = max(0.0, float(np.mean((y - my) ** 2)))
        cov = float(np.mean((x - mx) * (y - my)))
        denom = (mx * mx + my * my + c1) * (vx + vy + c2)
        ssim = ((2.0 * mx * my + c1) * (2.0 * cov + c2)) / denom if denom > 0 else 1.0
        ssim = max(-1.0, min(1.0, ssim))
    except Exception:
        abs_sum = 0
        sq_sum = 0
        changed_pixels = 0
        sum_x = 0
        sum_y = 0
        sum_x2 = 0
        sum_y2 = 0
        sum_xy = 0

        for i in range(n):
            xi = prev[i]
            yi = curr[i]
            d = abs(xi - yi)
            abs_sum += d
            sq_sum += d * d
            if d > noise_floor:
                changed_pixels += 1
            sum_x += xi
            sum_y += yi
            sum_x2 += xi * xi
            sum_y2 += yi * yi
            sum_xy += xi * yi

        mad_norm = (abs_sum / n) / 255.0
        mse_norm = (sq_sum / n) / (255.0 * 255.0)
        changed_ratio = changed_pixels / n

        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2
        mx = sum_x / n
        my = sum_y / n
        vx = max(0.0, (sum_x2 / n) - mx * mx)
        vy = max(0.0, (sum_y2 / n) - my * my)
        cov = (sum_xy / n) - mx * my
        denom = (mx * mx + my * my + c1) * (vx + vy + c2)
        ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / denom if denom > 0 else 1.0
        ssim = max(-1.0, min(1.0, ssim))

    dhash_dist = hamming_distance(
        compute_dhash(prev, width, height),
        compute_dhash(curr, width, height),
    )
    return mad_norm, mse_norm, ssim, changed_ratio, dhash_dist


class SmartFrameSelector:
    """Decides whether a frame warrants downstream perception/AI processing."""

    def __init__(
        self,
        pixel_diff_threshold: float = 0.03,
        changed_ratio_threshold: float = 0.02,
        dhash_threshold: int = 4,
        ssim_threshold: float = 0.96,
        periodic_refresh_s: float = 2.0,
        noise_floor: int = 8,
    ) -> None:
        self.pixel_diff_threshold = pixel_diff_threshold
        self.changed_ratio_threshold = changed_ratio_threshold
        self.dhash_threshold = dhash_threshold
        self.ssim_threshold = ssim_threshold
        self.periodic_refresh_s = periodic_refresh_s
        self.noise_floor = noise_floor

        self._last_selected: ScreenFrame | None = None
        self.total_evaluated = 0
        self.total_selected = 0

    def evaluate(
        self,
        frame: ScreenFrame,
        semantic_changed: bool = False,
    ) -> FrameComparison:
        """Compare frame against last selected reference and decide selection."""
        self.total_evaluated += 1

        if self._last_selected is None:
            self._last_selected = frame
            self.total_selected += 1
            return FrameComparison(
                pixel_diff=1.0,
                mse=1.0,
                ssim_proxy=0.0,
                dhash_distance=64,
                changed_ratio=1.0,
                window_changed=True,
                semantic_changed=semantic_changed,
                elapsed_since_last=math.inf,
                periodic_refresh=False,
                selected=True,
                reasons=["initial_frame"],
            )

        prev = self._last_selected
        elapsed = max(0.0, frame.timestamp - prev.timestamp)
        window_changed = bool(frame.active_window != prev.active_window)

        if frame.thumbnail is not None and prev.thumbnail is not None:
            mad, mse, ssim, changed_ratio, dhash_dist = compare_thumbnails(
                prev.thumbnail,
                frame.thumbnail,
                frame.thumb_width,
                frame.thumb_height,
                noise_floor=self.noise_floor,
            )
        else:
            mad, mse, ssim, changed_ratio, dhash_dist = 0.0, 0.0, 1.0, 0.0, 0

        periodic = elapsed >= self.periodic_refresh_s
        reasons: list[str] = []

        if window_changed:
            reasons.append("active_window_changed")
        if semantic_changed:
            reasons.append("semantic_state_changed")
        if mad >= self.pixel_diff_threshold and changed_ratio >= self.changed_ratio_threshold:
            reasons.append("pixel_diff")
        if ssim < self.ssim_threshold and changed_ratio >= self.changed_ratio_threshold:
            reasons.append("ssim_drop")
        if dhash_dist >= self.dhash_threshold and changed_ratio >= self.changed_ratio_threshold:
            reasons.append("dhash_change")
        if periodic and not reasons:
            reasons.append("periodic_refresh")

        selected = bool(reasons)
        if selected:
            self._last_selected = frame
            self.total_selected += 1

        return FrameComparison(
            pixel_diff=mad,
            mse=mse,
            ssim_proxy=ssim,
            dhash_distance=dhash_dist,
            changed_ratio=changed_ratio,
            window_changed=window_changed,
            semantic_changed=semantic_changed,
            elapsed_since_last=elapsed,
            periodic_refresh=periodic,
            selected=selected,
            reasons=reasons,
        )

    @property
    def selection_rate(self) -> float:
        if self.total_evaluated == 0:
            return 0.0
        return self.total_selected / self.total_evaluated

    def reset(self) -> None:
        self._last_selected = None
        self.total_evaluated = 0
        self.total_selected = 0
