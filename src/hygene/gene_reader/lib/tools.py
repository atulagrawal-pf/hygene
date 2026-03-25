"""Utility functions for GENE diagnostics.

Transpiled from IDL tools.pro. Contains formatting, time averaging, IDL text markup
conversion, and other shared utilities.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, overload

import numpy as np

if TYPE_CHECKING:
    from hygene.gene_reader.core.state import DiagState


@overload
def rm0es(value: str, prec: int | None = ..., int_digits: int = ...) -> str: ...


@overload
def rm0es(value: int, prec: int | None = ..., int_digits: int = ...) -> str: ...


@overload
def rm0es(value: float, prec: int | None = ..., int_digits: int = ...) -> str: ...


@overload
def rm0es(
    value: np.integer[Any] | np.floating[Any],
    prec: int | None = ...,
    int_digits: int = ...,
) -> str: ...


@overload
def rm0es(
    value: list[Any] | np.ndarray,
    prec: int | None = ...,
    int_digits: int = ...,
) -> list[str]: ...


@overload
def rm0es(
    value: Any, prec: int | None = ..., int_digits: int = ...
) -> str | list[str]: ...


def rm0es(value: Any, prec: int | None = None, int_digits: int = 0) -> str | list[str]:
    """Format a number as a string with trailing zeros removed.

    Transpiled from IDL rm0es function.

    Parameters
    ----------
    value : number or string to format
    prec : number of decimal places for mantissa (None = auto)
    int_digits : minimum integer digits (zero-padded)

    Returns
    -------
    Formatted string
    """
    if isinstance(value, (list, np.ndarray)):
        return [rm0es(v, prec=prec, int_digits=int_digits) for v in value]

    # Convert to string, forcing scientific notation for large/small values
    # Python's str() drops exponent for values roughly in range 1e-4 to 1e+15
    if isinstance(value, (int, float, np.integer, np.floating)):
        fval = float(value)
        if fval != 0 and (abs(fval) >= 1e6 or abs(fval) < 1e-4):
            # Force scientific notation with enough precision to preserve digits
            s = f"{fval:.10e}"
        else:
            # IDL STRING() defaults to 8 significant digits for doubles
            s = f"{fval:.8g}"
    else:
        s = str(value)
    s = s.strip()

    # Check if integer (no decimal point or exponent)
    if "." not in s and "e" not in s.lower():
        result = s
        if int_digits:
            while len(result) < int_digits:
                result = "0" + result
        return result

    # Handle exponent (extract before precision formatting)
    exponent = ""
    if "e" in s.lower():
        parts = re.split(r"[eE]", s, maxsplit=1)
        s = parts[0]
        exponent = "e" + parts[1]

    # Apply precision to mantissa using string formatting to avoid
    # floating-point representation errors
    if prec is not None:
        fval = float(s)
        # Use f-string formatting for proper rounding
        s = f"{fval:.{prec}f}"

    # Remove trailing zeros after decimal point
    if "." in s:
        s = s.rstrip("0").rstrip(".")

    # Apply int_digits padding
    if int_digits:
        int_part = s.split(".")[0] if "." in s else s
        sign = ""
        if int_part.startswith("-"):
            sign = "-"
            int_part = int_part[1:]
        while len(int_part) < int_digits:
            int_part = "0" + int_part
        if "." in s:
            s = sign + int_part + "." + s.split(".")[1]
        else:
            s = sign + int_part

    return s + exponent


def append_th(n: int) -> str:
    """Append ordinal suffix (st, nd, rd, th) to a number."""
    n = abs(int(n))
    if n in (11, 12, 13):
        return f"{n}th"
    last_digit = n % 10
    if last_digit == 1:
        return f"{n}st"
    elif last_digit == 2:
        return f"{n}nd"
    elif last_digit == 3:
        return f"{n}rd"
    return f"{n}th"


# IDL text markup to matplotlib mathtext conversion
_IDL_TO_MATHTEXT = [
    (r"!U", r"^{"),  # superscript start
    (r"!D", r"_{"),  # subscript start
    (r"!I", r"_{"),  # subscript start (italic)
    (r"!N", r"}"),  # return to normal (close sub/superscript)
    (r"!12", r""),  # font change (ignore)
    (r"!6", r""),  # font change (ignore)
    (r"!9#", r"\parallel"),
    (r"!9x", r"\perp"),
    (r"!9!", r"|"),
    (r"!7C", r"\Gamma"),
    (r"!7q", r"\rho"),
    (r"!7l", r"\mu"),
    (r"!7v", r"\chi"),
    (r"!7U", r"\phi"),
    (r"!7", r""),  # Greek font (fallback)
    (r"!9", r""),  # Symbol font (fallback)
]


def idl_to_mathtext(text: str) -> str:
    """Convert IDL text markup to matplotlib mathtext.

    IDL uses markup like !U (superscript), !D (subscript),
    !7 (Greek font), !9 (Symbol font). This converts to
    matplotlib's mathtext notation.

    Parameters
    ----------
    text : IDL-formatted string

    Returns
    -------
    matplotlib mathtext string (wrapped in $ if needed)
    """
    if not any(marker in text for marker, _ in _IDL_TO_MATHTEXT):
        return text

    result = text
    for old, new in _IDL_TO_MATHTEXT:
        result = result.replace(old, new)

    # Wrap in $ for mathtext if we made conversions
    if result != text:
        result = f"${result}$"

    return result


def rm_idl_fmt(text: str) -> str:
    """Remove IDL format markup and LaTeX markup from a string.

    Converts both IDL markup and LaTeX markup to plain text. Transpiled from IDL
    rm_idl_fmt, extended to handle LaTeX.
    """
    result = text

    # LaTeX replacements (for Python-generated strings)
    latex_replacements = [
        (r"$_\mathrm{ref}$", "_ref"),  # L$_\mathrm{ref}$ -> L_ref
        (r"$_\mathrm{", "_"),
        (r"}$", ""),
        (r"$_{", "_"),
        (r"$^{", "^"),
        (r"$", ""),
        (r"\mathrm{", ""),
        (r"}", ""),
        (r"{", ""),
        (r"\parallel", "par"),
        (r"\perp", "perp"),
        (r"\Gamma", "Gamma"),
        (r"\rho", "rho"),
        (r"\mu", "mu"),
        (r"\chi", "Chi"),
        (r"\phi", "phi"),
    ]
    for old, new in latex_replacements:
        result = result.replace(old, new)

    # IDL replacements (for backward compatibility)
    idl_replacements = [
        (r"!D", "_"),
        (r"!I", "_"),
        (r"!9#", "par"),
        (r"!9x", "perp"),
        (r"!9!", "|"),
        (r"!7C", "Gamma"),
        (r"!7q", "rho"),
        (r"!7l", "mu"),
        (r"!7v", "Chi"),
        (r"!7U", "phi"),
        (r"!U", "^"),
        (r"!N", ""),
        (r"!12", ""),
        (r"!6", ""),
    ]
    for old, new in idl_replacements:
        result = result.replace(old, new)

    return result


def int_tabulated(x: np.ndarray, y: np.ndarray) -> float:
    """Numerical integration matching IDL INT_TABULATED.

    IDL algorithm:
    1. Sort data by x
    2. Round up (N-1) segments to next multiple of 4
    3. Cubic spline interpolation onto equally-spaced grid
    4. 5-point Newton-Cotes (Boole's rule) on equally-spaced data
    """
    from scipy.interpolate import CubicSpline

    n = len(x)
    if n < 2:
        return 0.0

    # Step 1: Sort by x
    sort_idx = np.argsort(x)
    xs = np.asarray(x[sort_idx], dtype=float)
    ys = np.asarray(y[sort_idx], dtype=float)

    xmin, xmax = xs[0], xs[-1]

    if n < 3:
        return 0.5 * (xmax - xmin) * (ys[0] + ys[-1])

    # Step 2: Round segments up to multiple of 4 (matching IDL exactly)
    xsegments = max(n - 1, 4)
    while xsegments % 4 != 0:
        xsegments += 1

    h = (xmax - xmin) / float(xsegments)

    # Step 3: Equally-spaced grid + cubic spline interpolation
    xgrid = h * np.arange(xsegments + 1) + xmin
    cs = CubicSpline(xs, ys, bc_type="natural")
    z = cs(xgrid)

    # Step 4: Boole's rule on equally-spaced grid
    result = 0.0
    for i in range(0, xsegments, 4):
        result += (2.0 * h / 45.0) * (
            7.0 * z[i]
            + 32.0 * z[i + 1]
            + 12.0 * z[i + 2]
            + 32.0 * z[i + 3]
            + 7.0 * z[i + 4]
        )

    return float(result)


class TimeAverage:
    """Accumulator for time-averaged quantities.

    Matches IDL's time_avg function algorithm exactly.

    IDL algorithm:
    - First step: store value, time (as -time initially)
    - Second step: multiply first value by dt, adjust time_first
    - Subsequent steps: add value * dt
    - Average: sum / total_time

    This is a forward Euler (left rectangle) integration scheme.

    Usage:
        avg = TimeAverage()
        for t, value in time_series:
            avg.add(t, value)
        result = avg.get_average()
    """

    def __init__(self):
        self._value_sum: np.ndarray | None = None
        self._time_sav: float = 0.0
        self._time_first: float = 0.0
        self._is_first: bool = True
        self._step_count: int = 0
        # Also store raw data for time-resolved mode
        self._times: list[float] = []
        self._values: list[np.ndarray] = []

    def add(self, time: float, value: np.ndarray | float) -> None:
        """Add a time step to the accumulator.

        Mirrors IDL time_avg function logic exactly.
        """
        value = np.asarray(value)
        self._times.append(time)
        self._values.append(value.copy())
        self._step_count += 1

        if self._is_first:
            # First step: just store value and time
            self._value_sum = value.copy()
            self._time_sav = -time  # Negative to mark first step
            self._time_first = time
            self._is_first = False
        elif self._time_sav <= 0.0:
            # Second step: use dt from first to second step
            self._time_sav = -self._time_sav  # Make positive
            dt = time - self._time_sav
            assert self._value_sum is not None
            self._value_sum = self._value_sum * dt
            self._time_first = (
                self._time_first - dt
            )  # Adjust to account for first interval

            # Now add current step
            dt_new = time - self._time_sav
            self._value_sum = self._value_sum + value * dt_new
            self._time_sav = time
        else:
            # Subsequent steps
            dt = time - self._time_sav
            assert self._value_sum is not None
            self._value_sum = self._value_sum + value * dt
            self._time_sav = time

    def get_average(self) -> np.ndarray:
        """Compute the time-weighted average (matching IDL time_avg with /avg)."""
        if self._value_sum is None:
            return np.array(0.0)

        if self._step_count == 1 or self._time_sav <= 0.0:
            # Only one step
            return self._value_sum

        total_time = self._time_sav - self._time_first
        if total_time == 0:
            return self._value_sum

        return self._value_sum / total_time

    def get_rms(self) -> np.ndarray:
        """Compute the time-weighted root-mean-square."""
        if len(self._times) < 2:
            if self._values:
                return np.abs(self._values[0])
            return np.array(0.0)

        times = np.array(self._times)
        total_time = times[-1] - times[0]

        if total_time == 0:
            return np.sqrt(np.mean([v**2 for v in self._values], axis=0))

        # Use IDL-style forward Euler for RMS
        result = np.zeros_like(self._values[0], dtype=float)
        for i in range(1, len(times)):
            dt = times[i] - times[i - 1]
            result += self._values[i] ** 2 * dt

        return np.sqrt(result / total_time)

    def get_time_series(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the stored time series."""
        return np.array(self._times), np.array(self._values)

    @property
    def n_steps(self) -> int:
        return self._step_count


def interpolate_to_equidistant(
    times: np.ndarray,
    data: np.ndarray,
    factor: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate time-resolved data to an equidistant time grid.

    Parameters
    ----------
    times : original time array
    data : original data array (first axis is time)
    factor : interpolation factor (multiply number of points)

    Returns
    -------
    (new_times, new_data)
    """
    n = len(times)
    n_new = factor * n
    new_times = np.linspace(times[0], times[-1], n_new)

    if data.ndim == 1:
        new_data = np.interp(new_times, times, data)
    else:
        # Flatten non-time dimensions, interpolate, reshape
        shape = data.shape
        flat = data.reshape(n, -1)
        new_flat = np.zeros((n_new, flat.shape[1]))
        for i in range(flat.shape[1]):
            new_flat[:, i] = np.interp(new_times, times, flat[:, i])
        new_data = new_flat.reshape((n_new,) + shape[1:])

    return new_times, new_data


# ---------------------------------------------------------------------------
# Variable label generation
# ---------------------------------------------------------------------------


@overload
def get_var_string(
    state: DiagState,
    var_index: int,
    *,
    fancy: bool = ...,
    units: bool = ...,
    ounit: bool = ...,
    time: bool = ...,
    normstr: bool = ...,
    rhostr: bool = ...,
    sp: int | None = ...,
) -> str: ...


@overload
def get_var_string(
    state: DiagState,
    var_index: list[int] | np.ndarray,
    *,
    fancy: bool = ...,
    units: bool = ...,
    ounit: bool = ...,
    time: bool = ...,
    normstr: bool = ...,
    rhostr: bool = ...,
    sp: int | None = ...,
) -> list[str]: ...


@overload
def get_var_string(
    state: DiagState,
    var_index: int | list[int] | np.ndarray,
    *,
    fancy: bool = ...,
    units: bool = ...,
    ounit: bool = ...,
    time: bool = ...,
    normstr: bool = ...,
    rhostr: bool = ...,
    sp: int | None = ...,
) -> str | list[str]: ...


def get_var_string(
    state: DiagState,
    var_index: int | list[int] | np.ndarray,
    *,
    fancy: bool = False,
    units: bool = False,
    ounit: bool = False,
    time: bool = False,
    normstr: bool = False,
    rhostr: bool = False,
    sp: int | None = None,
) -> str | list[str]:
    """Map variable index/indices to label string(s).

    Transpiled from IDL get_var_string (tools.pro lines 673-875).

    Parameters
    ----------
    state : DiagState
    var_index : variable index or list of indices
    fancy : return matplotlib mathtext labels
    units : return fancy label with unit expression
    ounit : return only the unit string
    time : return time axis label (var_index=0) or growth rate (var_index=-1)
    normstr : return the reference length string
    rhostr : return the reference gyroradius string
    sp : species index for species-specific labels

    Returns
    -------
    Label string, or list of strings if var_index is array-like.
    """
    par = state.par
    series = state.series
    eps_r = np.finfo(np.float64).eps

    # Detect reference species
    Tref_is_Te = False
    Tref_is_Ti = False
    mref_is_me = False
    mref_is_mi = False
    for isp in range(par.n_spec):
        if isp >= len(state.species):
            break
        s = state.species[isp]
        temp_prod = s.temp * series.Tref
        mass_prod = s.mass * series.mref
        is_electron = abs(s.charge + 1.0) < eps_r
        is_ion = abs(s.charge - 1.0) < eps_r and s.dens == 1.0
        temp_match = 0.9999 < temp_prod < 1.0001
        mass_match = 0.9999 < mass_prod < 1.0001
        if is_electron and temp_match:
            Tref_is_Te = True
        if is_ion and temp_match:
            Tref_is_Ti = True
        if is_electron and mass_match:
            mref_is_me = True
        if is_ion and mass_match:
            mref_is_mi = True

    ref_str = "ref" if series.Tref == 1.0 and series.mref == 1 else ""
    Lref_str = series.Lref_str

    # Reference strings (IDL markup)
    if Tref_is_Te:
        T_ref_str = "!6T!De0!N"
    elif Tref_is_Ti:
        T_ref_str = "!6T!Di0!N"
    else:
        T_ref_str = ""

    if Tref_is_Te and mref_is_me:
        v_ref_str = "!6v!Dte!N"
        rho_ref_str = "!7q!6!De!N"
    elif Tref_is_Te and mref_is_mi:
        v_ref_str = "!6c!Ds!N"
        rho_ref_str = "!7q!6!Ds!N"
    elif Tref_is_Ti and mref_is_mi:
        v_ref_str = "!6v!Dti!N"
        rho_ref_str = "!7q!6!Di!N"
    else:
        v_ref_str = "!6v!Dt," + ref_str + "!N"
        rho_ref_str = "!7q!6!D" + ref_str + "!N"

    if rhostr:
        return idl_to_mathtext(rho_ref_str)
    if normstr:
        return idl_to_mathtext(Lref_str)

    # Time labels -- displayed in GENE code units (a/c_s)
    if time:
        vi = var_index if isinstance(var_index, int) else var_index[0]
        if vi == -1:
            if ounit:
                return r"$c_s/a$"
            if units:
                return r"$\gamma \; [c_s/a]$"
            if fancy:
                return r"$\gamma$"
            return "gamma"
        else:
            if ounit:
                return r"$a/c_s$"
            if units:
                return r"$t \; [a/c_s]$"
            return "t"

    # Species suffix
    sp_str = ""
    if sp is not None and sp < par.n_spec and sp < len(state.species):
        name = state.species[sp].name
        if name == "electrons":
            sp_str = "e"
        elif name == "ions":
            sp_str = "i"
        else:
            sp_str = name

    nf = par.n_fields

    # Plain labels
    v = [""] * 200
    v[0] = "phi"
    v[1] = "Apar"
    v[2] = "Bpar"
    if nf < 200:
        v[nf] = "n"
        v[nf + 1] = "Tpar"
        v[nf + 2] = "Tperp"
        v[nf + 3] = "qpar"
        v[nf + 4] = "qperp"
        v[nf + 5] = "upar"
        if par.n_moms > 6:
            v[nf + 6] = "N00"
            v[nf + 7] = "N20"
            v[nf + 8] = "N02"

    # Fancy labels (IDL markup)
    vf = [""] * 200
    vf[0] = "!7U!6"
    vf[1] = "!6A!D!9#!N!6"
    vf[2] = "!6B!D!9#!N!6"
    if nf < 200:
        vf[nf] = "!6n"
        vf[nf + 1] = "!6T!D!9#!6!N"
        vf[nf + 2] = "!6T!D!9x!6!N"
        vf[nf + 3] = "!6q!D!9#!6!N"
        vf[nf + 4] = "!6q!D!9x!6!N"
        vf[nf + 5] = "!6u!D!9#!6!N"
        if par.n_moms > 6:
            vf[nf + 6] = "!6N!D00!N"
            vf[nf + 7] = "!6N!D20!N"
            vf[nf + 8] = "!6N!D02!N"

    # Species suffixes
    if sp_str:
        for k in range(6):
            if nf + k < 200:
                v[nf + k] += "_" + sp_str
                vf[nf + k] += "!D" + sp_str + "!N"

    # Trapped/passing decomposition labels
    n_moms_base = 9 if par.n_fields > 2 else 6
    n_blocks = par.n_moms // n_moms_base if n_moms_base > 0 else 1

    for j in range(1, n_blocks - 1):
        for k in range(n_moms_base):
            idx = nf + j * n_moms_base + k
            if idx < 200:
                v[idx] = v[nf + k] + ",trap" + rm0es(n_blocks - 2 - j)
                vf[idx] = vf[nf + k] + "!D,t" + rm0es(n_blocks - 2 - j) + "!N"

    if par.n_moms > n_moms_base and n_blocks > 1:
        flr_off = nf + (n_blocks - 1) * n_moms_base
        for k in range(n_moms_base):
            if flr_off + k < 200:
                v[flr_off + k] = v[nf + k] + ",flr"
                vf[flr_off + k] = vf[nf + k] + "!D,flr!N"
        for k in range(n_moms_base):
            if nf + k < 200:
                v[nf + k] += ",pass"
                vf[nf + k] += "!D,p!N"

    # Derived variables
    v[100] = "T_tot"
    v[101] = "p_j"
    v[102] = "d^2/dx^2 " + v[0]
    v[103] = "-d/dx " + v[100]
    v[104] = "-d/dx " + v[nf] if nf < 200 else "-d/dx n"
    v[199] = "sum q_j n_j"

    vf[100] = "!6T!Dtot!N"
    vf[101] = "p!Dj1!N"
    vf[102] = "d^2/dx^2 " + vf[0]
    vf[103] = "-d/dx " + vf[100]
    vf[104] = "-d/dx " + (vf[nf] if nf < 200 else "!6n")
    vf[199] = "!7R!6!Dj!Nq!Dj!Nn!Dj!N"

    # Unit labels
    vu = [""] * 200
    vu[0] = T_ref_str + rho_ref_str + "/(e" + Lref_str + ")"
    vu[1] = "B!D" + ref_str + "!N" + rho_ref_str + "!U2!N/" + Lref_str
    vu[2] = "B!D" + ref_str + "!N" + rho_ref_str + "/" + Lref_str
    if nf < 200:
        vu[nf] = "n!Dj0!N" + rho_ref_str + "/" + Lref_str
        vu[nf + 1] = "T!Dj0!N" + rho_ref_str + "/" + Lref_str
        vu[nf + 2] = "T!Dj0!N" + rho_ref_str + "/" + Lref_str
        vu[nf + 3] = "p!Dj0!N" + v_ref_str + rho_ref_str + "/" + Lref_str
        vu[nf + 4] = "p!Dj0!N" + v_ref_str + rho_ref_str + "/" + Lref_str
        vu[nf + 5] = v_ref_str + rho_ref_str + "/" + Lref_str
        if par.n_moms > 6:
            bref = "B!D" + ref_str + "!N"
            vu[nf + 6] = "(p!Dj0!N/" + bref + ") (" + rho_ref_str + "/" + Lref_str + ")"
            vu[nf + 7] = (
                "(p!Dj0!N"
                + v_ref_str
                + "!U2!N/"
                + bref
                + ") ("
                + rho_ref_str
                + "/"
                + Lref_str
                + ")"
            )
            vu[nf + 8] = (
                "(p!Dj0!N"
                + v_ref_str
                + "!U2!N/"
                + bref
                + ") ("
                + rho_ref_str
                + "/"
                + Lref_str
                + ")"
            )
        for j in range(1, n_blocks):
            for k in range(n_moms_base):
                idx = nf + j * n_moms_base + k
                if idx < 200:
                    vu[idx] = vu[nf + k]

    vu[100] = vu[nf + 1] if nf + 1 < 200 else ""
    vu[101] = "p!Dref!N" + rho_ref_str + "/" + Lref_str
    vu[102] = "T!Dref0!N/(e" + rho_ref_str + Lref_str + ")"
    vu[103] = "T!Dj0!N/" + Lref_str
    vu[104] = "n!Dj0!N/" + Lref_str
    vu[199] = "n!Dref!N e"

    # Return requested format
    def _label(idx: int) -> str:
        if idx < 0 or idx >= 200:
            return f"var{idx}"
        if ounit:
            return idl_to_mathtext(vu[idx])
        if units:
            return idl_to_mathtext(vf[idx] + " / (" + vu[idx] + ")")
        if fancy:
            return idl_to_mathtext(vf[idx])
        return v[idx]

    if isinstance(var_index, (list, np.ndarray)):
        return [_label(int(i)) for i in var_index]
    return _label(int(var_index))
