"""Central state management for GENE diagnostics.

Replaces the IDL COMMON global_vars block with explicit dataclasses passed to all
functions.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SpeciesInfo:
    """Per-species parameters from the GENE parameter file."""

    name: str = ""
    passive: bool = False
    omn: float = 0.0
    omt: float = 0.0
    mass: float = 0.0
    charge: float = 0.0
    temp: float = 0.0
    dens: float = 0.0
    # Profile data (populated by read_profiles)
    prof_temp: np.ndarray | None = None
    prof_dens: np.ndarray | None = None
    prof_omt: np.ndarray | None = None
    prof_omn: np.ndarray | None = None
    prof_x: np.ndarray | None = None


@dataclass
class GeneParameters:
    """All parameters from the GENE parameter file.

    Mirrors the IDL `par` structure from global_vars.pro.
    """

    # Species
    n_spec: int = 0

    # Parallelization
    n_procs_y: int = 1
    n_procs_z: int = 1
    n_procs_v: int = 1
    n_procs_w: int = 1

    # Simulation type
    nonlinear: bool = False
    x_local: bool = True
    y_local: bool = True
    lilo: bool = False
    comp_type: str = "IV"
    ntimesteps: int = 0
    write_h5: bool = False
    chpt_h5: bool = False

    # Time step output intervals (per run)
    istep_field: np.ndarray | None = None
    istep_mom: np.ndarray | None = None
    istep_nrg: np.ndarray | None = None
    istep_energy: np.ndarray | None = None
    istep_energy3d: np.ndarray | None = None

    # Nonlinear transfer
    istep_nlt: np.ndarray | None = None
    num_nlt_modes: int = 0
    kx_nlt_ind: np.ndarray | None = None
    ky_nlt_ind: np.ndarray | None = None
    nlt_old: bool = False
    num_nlt_pod_modes: int = 0
    nlt_pod: bool = False
    nlp_gdt: int = 0
    nlp_kxind: int = 0
    nlp_kyind: int = 0

    # Triplets
    n_triplets: int = 0
    n_pod_triplets: int = 0
    kx_triplets: np.ndarray | None = None
    ky_triplets: np.ndarray | None = None

    # Eigenvalue
    n_ev: int = 0
    which_ev: str = ""

    # Grid dimensions
    nkx0: int = 0
    nx0: int = 0
    nky0: int = 0
    n0_global: int = 0
    ny0: int = 0
    nz0: int = 0
    nv0: int = 0
    nw0: int = 0
    kx0_ind: int = 0
    ky0_ind: int = 0

    # Grid parameters
    dt_max: float = 0.0
    kx_center: float = 0.0
    kx: np.ndarray | None = None
    ky: np.ndarray | None = None
    adapt_lx: bool = False
    arakawa_cons_bc: bool = False
    arakawa_zv: bool = False
    lxarr: np.ndarray | None = None
    z: np.ndarray | None = None

    # Box
    lx: float = 0.0
    kymin: float = 0.0
    ly: float = 0.0
    lv: float = 0.0
    lw: float = 0.0
    mu_grid_type: str = "gau_lag"
    n_conn: int = 0
    n_pol: int = 1
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0

    # Physics
    beta: float = 0.0
    debye: float = 0.0
    collision_op: str = ""
    coll: float = 0.0
    shifted_metric: bool = False
    ExBrate: float = 0.0
    Omega_tor: float = 0.0
    ExB_stime: float = 100000.0
    pfsrate: float = 0.0

    # Geometry
    ehat: float = 0.0
    q0: float = 0.0
    shat: float = 0.0
    curv: float = 0.0
    major_R: float = 0.0
    major_Z: float = 0.0
    minor_r: float = 0.0
    parscale: float = 0.0
    edge_opt: float = 0.0
    amhd: float = 0.0
    trpeps: float = 0.0
    kappa: float = 1.0
    s_kappa: float = 0.0
    delta: float = 0.0
    s_delta: float = 0.0
    zeta: float = 0.0
    s_zeta: float = 0.0
    drR: float = 0.0
    drZ: float = 0.0
    mag_prof: bool = False

    # Hyperdiffusion
    hyp_x: float = 0.0
    hyp_y: float = 0.0
    hyp_z: float = 0.0
    hyp_v: float = 0.0
    hyp_perp: float = 0.0

    # Diagnostics
    delzonal: bool = False
    n_fields: int = 0
    n_moms: int = 0
    n_energies: int = 6
    n_srcmoms: int = 0
    nrgcols: int = 8

    # Geometry file
    magn_geometry: str = ""
    geomfile: str = ""
    sign_Ip_CW: int = 1
    sign_Bt_CW: int = 1
    sign_Omega_CW: int = 0
    diag_trap_levels: int = 0

    # Reference values (experimental)
    Tref: float = 1.0  # eV (converted from keV in file)
    mref: float = 1.0  # kg
    nref: float = 1.0  # m^-3 (converted from 1e19/m^3 in file)
    Lref: float = 1.0  # m
    Qref: float = 1.6022e-19  # C
    Bref: float = 1.0  # T
    omegatorref: float = 0.0  # 1/s

    # Derived reference values
    cref: float = 1.0  # m/s
    rhoref: float = 1.0  # m

    # Nonlocal x
    rhostar: float = 0.0
    x0: float = 0.5
    rad_bc_type: int = 0
    reset_limit: float = 0.0

    # Precision / version
    prec_single: np.ndarray | None = None
    gene_version: int = 11
    in_data: str = "kxky"
    norm08: bool = False
    norm_flux_projection: int = 1
    svn_rev: str = ""
    git_branch: str = ""
    git_master: str = ""


@dataclass
class GeometryData:
    """Geometry data (metric coefficients, B-field, Jacobian).

    For flux-tube (x_local and y_local): 1D arrays of length nz0.
    For global x: 2D arrays of shape (nx0, nz0).
    """

    q: float | np.ndarray = 0.0
    gxx: np.ndarray | None = None
    gxy: np.ndarray | None = None
    gxz: np.ndarray | None = None
    gyy: np.ndarray | None = None
    gyz: np.ndarray | None = None
    gzz: np.ndarray | None = None
    Bfield: np.ndarray | None = None
    dBdx: np.ndarray | None = None
    dBdy: np.ndarray | None = None
    dBdz: np.ndarray | None = None
    jacobian: np.ndarray | None = None
    jac_norm: np.ndarray | None = None
    C_y: float | np.ndarray = 1.0
    C_xy: float | np.ndarray = 1.0
    R: np.ndarray | None = None
    Z: np.ndarray | None = None
    phi: np.ndarray | None = None
    c1: np.ndarray | None = None
    c2: np.ndarray | None = None


@dataclass
class MomData:
    """Field/moment data in different representations."""

    kxky: np.ndarray | None = None
    kxsy: np.ndarray | None = None
    sxky: np.ndarray | None = None
    sxsy: np.ndarray | None = None


@dataclass
class SeriesState:
    """State for the current data series (run sequence)."""

    n_runs: int = 0
    run_labels: str = ""
    par_updated: bool = False
    filename_fmt: list[Any] | None = None

    # Request flags for data loading
    request_mom: np.ndarray | None = None
    doppler_corr_mom: float = 0.0
    request_nrg: bool = False
    request_energy: np.ndarray | None = None
    request_srcmom: np.ndarray | None = None
    request_eterms: bool = False

    # Renormalized reference values
    Tref: float = 1.0
    Tref_str: str = r"T$_\mathrm{ref}$"
    mref: float = 1.0
    mref_str: str = r"m$_\mathrm{ref}$"
    nref: float = 1.0
    Lref: float = 1.0
    Lref_str: str = r"L$_\mathrm{ref}$"
    Qref: float = 1.0
    Bref: float = 1.0

    # Renormalized lengths
    kx: np.ndarray | None = None
    ky: np.ndarray | None = None
    lxarr: np.ndarray | None = None
    lx: float = 0.0
    kymin: float = 0.0
    ly: float = 0.0
    dy: float = 0.0
    dx: float = 0.0

    # Geometry
    geom: GeometryData | None = None

    # Endianness
    swap_endian: bool = False

    # Step counters
    step_count: int = 0
    h5_nst_field: int = 0
    h5_nst_mom: int = 0
    h5_nst_vsp: int = 0
    h5_count_field: int = 0
    h5_count_mom: int = 0
    h5_count_vsp: int = 0

    # Recent output files (for "Recent PS" button)
    recent_ps: list[str] = field(default_factory=list)
    recent_h5: list[str] = field(default_factory=list)


@dataclass
class DiagConfig:
    """Configuration from diag.cfg."""

    ps_viewer: str = "gv"
    vm_lowcase: bool = False
    short_gui: bool = False
    speedup_gui: bool = False
    always_refresh: bool = False
    scanlog_repair: bool = True
    info_str: int = 2
    charsize: float = 1.0
    charthick: float = 1.0
    linethick: float = 1.0
    bg_color: str = "gray"
    fg_color: str = "black"
    kpar_filter: int = -1


@dataclass
class FileParInfo:
    """Parameter file location info."""

    exist: bool = False
    path: list[str] = field(default_factory=list)


@dataclass
class DiagState:
    """Complete diagnostic state, replacing the IDL COMMON block.

    This is the central state object passed to all diagnostic functions.
    """

    cfg: DiagConfig = field(default_factory=DiagConfig)
    series: SeriesState = field(default_factory=SeriesState)
    par: GeneParameters = field(default_factory=GeneParameters)
    species: list[SpeciesInfo] = field(default_factory=list)
    file_par: FileParInfo = field(default_factory=FileParInfo)

    # Data arrays
    nrg: np.ndarray | dict | None = None
    mom: MomData = field(default_factory=MomData)
    mom_struct: Any = None  # MomStruct reference set during mom_loop
    mom_time: float = 0.0
    energy: MomData = field(default_factory=MomData)
    energy_time: float = 0.0
    srcmom: np.ndarray | list | None = None
    srcmom_time: float = 0.0
    vsp: np.ndarray | None = None
    vsp_time: float = 0.0
    chpt: np.ndarray | None = None
    chpt_time: float = 0.0
    chpt_prec_single: bool = False
    eterms: np.ndarray | None = None
    eterms_time: np.ndarray | None = None
    nltterms: np.ndarray | None = None
    nltterms_time: np.ndarray | None = None
    nlt2d: np.ndarray | None = None
    nlt_time: float = 0.0
    triplet_time: np.ndarray | None = None
    triplet_data: Any = None
    scanlog: Any = None

    # Flags
    add_norm: bool = True
    show_global: bool = True
    cl_mode: bool = False

    # GUI output state
    data_path: str = ""
    out_path: str = ""
    start_t: float = 0.0
    end_t: float = 0.0
    spec_select: list[int] | None = None
    n_spec_sel: int = 0
    sortmeth: int = 0
    sparsefac: int = 1
    only_last: bool = False
    res_steps: int = 0
    out_format: list[bool] = field(default_factory=lambda: [False, False, False, False])

    # Temporary energy fields storage for plugins during energy loop
    _energy_fields: Any = None

    # Error accumulation (populated by call_diags)
    plugin_errors: list = field(default_factory=list)

    # Progress callback: (step_count, total_steps_or_0, message) -> None
    progress_callback: Any = None

    # Abort flag: set from GUI or CLI signal handler to stop loops early
    abort_requested: threading.Event = field(default_factory=threading.Event)
