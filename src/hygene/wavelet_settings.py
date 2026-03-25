"""Settings for wavelet analysis of GENE turbulence simulations."""

from pydantic import BaseModel, ConfigDict


class WaveletSettings(BaseModel):
    """User-facing settings for wavelet analysis of GENE nrg data.

    Attributes:
        scale_range: (min_period, max_period) in a/c_s to override automatic
            scale selection. If None, derived from sampling interval and
            total duration.
    """

    scale_range: tuple[float, float] | None = None
