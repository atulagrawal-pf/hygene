"""GENE parameter file reading and processing.

Transpiled from IDL data_struct.pro: read_par procedure. Maps parsed parameter file
sections to the GeneParameters and SpeciesInfo structures, computes derived quantities,
and sets defaults.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from hygene.gene_reader.core.state import (
    DiagState,
    GeneParameters,
    SpeciesInfo,
)
from hygene.gene_reader.io.parameter_parser import get_param, parse_parameter_file


def _get_int(sections, key, default=0, section=None):
    val = get_param(sections, key, default, section)
    if isinstance(val, bool):
        return int(val)
    return int(val) if val is not None else default


def _get_float(sections, key, default=0.0, section=None):
    val = get_param(sections, key, default, section)
    return float(val) if val is not None else default


def _get_str(sections, key, default="", section=None):
    val = get_param(sections, key, default, section)
    if isinstance(val, str):
        return val
    return str(val) if val is not None else default


def _get_bool(sections, key, default=False, section=None):
    val = get_param(sections, key, default, section)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def read_species(sections: dict) -> list[SpeciesInfo]:
    """Read species information from parsed parameter sections."""
    species_list = []
    sp_idx = 1
    while f"species{sp_idx}" in sections:
        sec = sections[f"species{sp_idx}"]
        sp = SpeciesInfo(
            name=str(sec.get("name", "")),
            passive=bool(sec.get("passive", 0)),
            omn=float(sec.get("omn", 0.0)),
            omt=float(sec.get("omt", 0.0)),
            mass=float(sec.get("mass", 0.0)),
            charge=float(sec.get("charge", 0.0)),
            temp=float(sec.get("temp", 0.0)),
            dens=float(sec.get("dens", sec.get("n0", 0.0))),
        )
        species_list.append(sp)
        sp_idx += 1
    return species_list


def read_par(state: DiagState, par_files: list[str] | list[str | Path]) -> None:
    """Read GENE parameter file(s) and populate state.par and state.species.

    Transpiled from IDL read_par in data_struct.pro.

    Parameters
    ----------
    state : DiagState
        The diagnostic state to populate.
    par_files : list of paths
        Parameter file paths (one per run in the series).
    """
    par = state.par
    n_runs = len(par_files)

    # Reset parameters to defaults
    _reset_par_defaults(par)

    # Per-run arrays
    istep_field = np.full(n_runs, -1, dtype=int)
    istep_mom = np.zeros(n_runs, dtype=int)
    istep_nrg = np.zeros(n_runs, dtype=int)
    istep_energy = np.zeros(n_runs, dtype=int)
    istep_energy3d = np.zeros(n_runs, dtype=int)
    istep_nlt = np.zeros(n_runs, dtype=int)
    prec_single = np.zeros(n_runs, dtype=int)
    kx_nlt_ind = np.zeros(60, dtype=int)
    ky_nlt_ind = np.zeros(60, dtype=int)
    kx_triplets = np.zeros(60, dtype=int)
    ky_triplets = np.zeros(60, dtype=int)

    endianness = -1
    nexc = 0

    for run in range(n_runs):
        filepath = Path(par_files[run])
        if not filepath.exists():
            raise FileNotFoundError(f"Parameter file not found: {filepath}")

        sections = parse_parameter_file(filepath)

        # Species
        if run == 0:
            state.species = read_species(sections)
            par.n_spec = len(state.species)
            if par.n_spec == 0:
                # Try n_spec from global section
                par.n_spec = _get_int(sections, "n_spec", 0)

        # Detect norm08 from &geometry section presence
        if "geometry" in sections:
            par.norm08 = True

        # --- Integer parameters ---
        sec = None  # search all sections
        par.ntimesteps = _get_int(sections, "ntimesteps", par.ntimesteps, sec)
        par.write_h5 = _get_bool(sections, "write_h5", par.write_h5, sec)
        par.chpt_h5 = _get_bool(sections, "chpt_h5", par.chpt_h5, sec)

        istep_field[run] = _get_int(sections, "istep_field", istep_field[run], sec)
        istep_mom[run] = _get_int(sections, "istep_mom", istep_mom[run], sec)
        istep_nrg[run] = _get_int(sections, "istep_nrg", istep_nrg[run], sec)
        istep_energy[run] = _get_int(sections, "istep_energy", istep_energy[run], sec)
        istep_energy3d[run] = _get_int(
            sections, "istep_energy3d", istep_energy3d[run], sec
        )
        istep_nlt[run] = _get_int(sections, "istep_nlt", istep_nlt[run], sec)

        # Backward compat: istep_kin sets both field and mom
        istep_kin = _get_int(sections, "istep_kin", -999, sec)
        if istep_kin != -999:
            istep_field[run] = istep_kin
            istep_mom[run] = istep_kin

        par.num_nlt_modes = _get_int(sections, "num_nlt_modes", par.num_nlt_modes, sec)
        par.num_nlt_pod_modes = _get_int(
            sections, "num_nlt_pod_modes", par.num_nlt_pod_modes, sec
        )
        par.nlt_pod = _get_bool(sections, "nlt_pod", par.nlt_pod, sec)
        par.nlp_gdt = _get_int(sections, "nlp_gdt", par.nlp_gdt, sec)
        par.nlp_kxind = _get_int(sections, "nlp_kxind", par.nlp_kxind, sec)
        par.nlp_kyind = _get_int(sections, "nlp_kyind", par.nlp_kyind, sec)
        par.nlt_old = _get_bool(sections, "nlt_old", par.nlt_old, sec)

        # NLT indices (space-separated arrays)
        kx_nlt_val = get_param(sections, "kx_nlt_ind", None, sec)
        if kx_nlt_val is not None:
            if isinstance(kx_nlt_val, list):
                kx_nlt_ind[: len(kx_nlt_val)] = kx_nlt_val
            else:
                kx_nlt_ind[0] = int(kx_nlt_val)
        ky_nlt_val = get_param(sections, "ky_nlt_ind", None, sec)
        if ky_nlt_val is not None:
            if isinstance(ky_nlt_val, list):
                ky_nlt_ind[: len(ky_nlt_val)] = ky_nlt_val
            else:
                ky_nlt_ind[0] = int(ky_nlt_val)

        par.n_triplets = _get_int(sections, "n_triplets", par.n_triplets, sec)
        par.n_pod_triplets = _get_int(
            sections, "n_pod_triplets", par.n_pod_triplets, sec
        )

        par.n_ev = _get_int(sections, "n_ev", par.n_ev, sec)
        par.nkx0 = _get_int(sections, "nx0", par.nkx0, sec)
        par.nky0 = _get_int(sections, "nky0", par.nky0, sec)
        par.n0_global = _get_int(sections, "n0_global", par.n0_global, sec)
        par.nz0 = _get_int(sections, "nz0", par.nz0, sec)
        par.nv0 = _get_int(sections, "nv0", par.nv0, sec)
        par.nw0 = _get_int(sections, "nw0", par.nw0, sec)

        par.n_procs_y = _get_int(sections, "n_procs_y", par.n_procs_y, sec)
        par.n_procs_z = _get_int(sections, "n_procs_z", par.n_procs_z, sec)
        par.n_procs_v = _get_int(sections, "n_procs_v", par.n_procs_v, sec)
        par.n_procs_w = _get_int(sections, "n_procs_w", par.n_procs_w, sec)

        par.ky0_ind = _get_int(sections, "ky0_ind", par.ky0_ind, sec)
        par.kx0_ind = _get_int(sections, "kx0_ind", par.kx0_ind, sec)
        par.n_fields = _get_int(sections, "n_fields", par.n_fields, sec)
        par.n_moms = _get_int(sections, "n_moms", par.n_moms, sec)
        par.n_energies = _get_int(sections, "n_energies", par.n_energies, sec)
        par.n_srcmoms = _get_int(sections, "n_srcmoms", par.n_srcmoms, sec)
        par.nrgcols = _get_int(sections, "nrgcols", par.nrgcols, sec)
        par.n_pol = _get_int(sections, "n_pol", par.n_pol, sec)
        par.nonlinear = _get_bool(sections, "nonlinear", par.nonlinear, sec)
        par.arakawa_cons_bc = _get_bool(
            sections, "arakawa_cons_bc", par.arakawa_cons_bc, sec
        )
        par.arakawa_zv = _get_bool(sections, "arakawa_zv", par.arakawa_zv, sec)
        par.delzonal = _get_bool(sections, "delzonal", par.delzonal, sec)
        par.x_local = _get_bool(sections, "x_local", par.x_local, sec)
        par.y_local = _get_bool(sections, "y_local", par.y_local, sec)
        par.lilo = _get_bool(sections, "lilo", par.lilo, sec)
        par.mag_prof = _get_bool(sections, "mag_prof", par.mag_prof, sec)
        par.rad_bc_type = _get_int(sections, "rad_bc_type", par.rad_bc_type, sec)
        par.diag_trap_levels = _get_int(
            sections, "diag_trap_levels", par.diag_trap_levels, sec
        )
        par.shifted_metric = _get_bool(
            sections, "shifted_metric", par.shifted_metric, sec
        )
        par.norm_flux_projection = _get_int(sections, "norm_flux_projection", -1, sec)
        par.sign_Ip_CW = _get_int(sections, "sign_ip_cw", par.sign_Ip_CW, sec)
        par.sign_Bt_CW = _get_int(sections, "sign_bt_cw", par.sign_Bt_CW, sec)
        par.sign_Omega_CW = _get_int(sections, "sign_omega_cw", par.sign_Omega_CW, sec)

        # --- Float parameters ---
        par.dt_max = _get_float(sections, "dt_max", par.dt_max, sec)
        par.kx_center = _get_float(sections, "kx_center", par.kx_center, sec)
        par.lx = _get_float(sections, "lx", par.lx, sec)
        par.kymin = _get_float(sections, "kymin", par.kymin, sec)
        par.lv = _get_float(sections, "lv", par.lv, sec)
        # lz is an alias for lv in some versions
        lz_val = _get_float(sections, "lz", -999.0, sec)
        if lz_val != -999.0:
            par.lv = lz_val
        par.lw = _get_float(sections, "lw", par.lw, sec)
        par.beta = _get_float(sections, "beta", par.beta, sec)
        par.debye = _get_float(sections, "debye", par.debye, sec)
        debye2 = _get_float(sections, "debye2", -999.0, sec)
        if debye2 != -999.0:
            par.debye = math.sqrt(debye2)
        par.coll = _get_float(sections, "coll", par.coll, sec)
        par.ExBrate = _get_float(sections, "exbrate", par.ExBrate, sec)
        par.ExB_stime = _get_float(sections, "exb_stime", par.ExB_stime, sec)
        par.pfsrate = _get_float(sections, "pfsrate", par.pfsrate, sec)
        par.ehat = _get_float(sections, "ehat", par.ehat, sec)
        par.q0 = _get_float(sections, "q0", par.q0, sec)
        par.shat = _get_float(sections, "shat", par.shat, sec)
        par.curv = _get_float(sections, "curv", par.curv, sec)
        par.major_R = _get_float(sections, "major_r", par.major_R, sec)
        par.major_Z = _get_float(sections, "major_z", par.major_Z, sec)
        par.minor_r = _get_float(sections, "minor_r", par.minor_r, sec)
        par.parscale = _get_float(sections, "parscale", par.parscale, sec)
        par.edge_opt = _get_float(sections, "edge_opt", par.edge_opt, sec)
        par.amhd = _get_float(sections, "amhd", par.amhd, sec)
        par.trpeps = _get_float(sections, "trpeps", par.trpeps, sec)
        par.kappa = _get_float(sections, "kappa", par.kappa, sec)
        par.s_kappa = _get_float(sections, "s_kappa", par.s_kappa, sec)
        par.delta = _get_float(sections, "delta", par.delta, sec)
        par.s_delta = _get_float(sections, "s_delta", par.s_delta, sec)
        par.zeta = _get_float(sections, "zeta", par.zeta, sec)
        par.s_zeta = _get_float(sections, "s_zeta", par.s_zeta, sec)
        par.drR = _get_float(sections, "drr", par.drR, sec)
        par.drZ = _get_float(sections, "drz", par.drZ, sec)
        par.hyp_x = _get_float(sections, "hyp_x", par.hyp_x, sec)
        par.hyp_y = _get_float(sections, "hyp_y", par.hyp_y, sec)
        par.hyp_z = _get_float(sections, "hyp_z", par.hyp_z, sec)
        par.hyp_v = _get_float(sections, "hyp_v", par.hyp_v, sec)
        hyp_vp = _get_float(sections, "hyp_vp", -999.0, sec)
        if hyp_vp != -999.0:
            par.hyp_v = hyp_vp
        par.hyp_perp = _get_float(sections, "hyp_perp", par.hyp_perp, sec)
        par.rhostar = _get_float(sections, "rhostar", par.rhostar, sec)
        par.reset_limit = _get_float(sections, "reset_limit", par.reset_limit, sec)
        par.x0 = _get_float(sections, "x0", -1.0, sec)

        # Reference values
        par.Tref = _get_float(sections, "tref", par.Tref, sec)
        par.Lref = _get_float(sections, "lref", par.Lref, sec)
        par.nref = _get_float(sections, "nref", par.nref, sec)
        par.Bref = _get_float(sections, "bref", par.Bref, sec)
        par.Qref = _get_float(sections, "qref", par.Qref, sec)
        mref_val = _get_float(sections, "mref", -999.0, sec)
        if mref_val != -999.0:
            par.mref = mref_val * 1.6726231e-27  # proton masses -> kg
        par.omegatorref = _get_float(sections, "omegatorref", par.omegatorref, sec)
        vtorref = _get_float(sections, "vtorref", -999.0, sec)
        if vtorref != -999.0:
            par.omegatorref = vtorref

        # --- String parameters ---
        par.mu_grid_type = _get_str(sections, "mu_grid_type", par.mu_grid_type, sec)
        par.comp_type = _get_str(sections, "comp_type", par.comp_type, sec)
        par.collision_op = _get_str(sections, "collision_op", par.collision_op, sec)
        par.magn_geometry = _get_str(sections, "magn_geometry", par.magn_geometry, sec)
        par.geomfile = _get_str(sections, "geomfile", par.geomfile, sec)
        par.which_ev = _get_str(sections, "which_ev", par.which_ev, sec)
        par.svn_rev = _get_str(sections, "svn_rev", par.svn_rev, sec)
        par.git_branch = _get_str(sections, "git_branch", par.git_branch, sec)
        par.git_master = _get_str(sections, "git_master", par.git_master, sec)

        prec_str = _get_str(sections, "precision", "", sec)
        if prec_str.upper() == "SINGLE":
            prec_single[run] = 1

        endian_str = _get_str(sections, "endianness", "", sec)
        if endian_str:
            endianness = 1 if endian_str.upper() == "LITTLE" else 0

        nexc = _get_int(sections, "nexc", nexc, sec)

        # TYPE = GLOBAL compatibility
        type_val = _get_str(sections, "type", "", sec)
        if type_val.upper() == "GLOBAL":
            par.x_local = False

        # Backward compat: nkx0 alias
        nkx0_val = _get_int(sections, "nkx0", -1, sec)
        if nkx0_val >= 0:
            par.nkx0 = nkx0_val

        # Old parameter names
        ns0 = _get_int(sections, "ns0", -1, sec)
        if ns0 >= 0:
            par.nz0 = ns0
        nz_old = _get_int(sections, "nz", -1, sec)
        if nz_old >= 0:
            par.nv0 = 2 * nz_old
        nw_old = _get_int(sections, "nw", -1, sec)
        if nw_old >= 0:
            par.nw0 = nw_old
        totalnw = _get_int(sections, "totalnw", -1, sec)
        if totalnw >= 0:
            par.nw0 = totalnw

        if istep_field[run] == -1:
            istep_field[run] = istep_mom[run]
        if istep_energy[run] > 0 and istep_energy3d[run] == 0:
            istep_energy3d[run] = istep_energy[run]

        # For eigenvalue runs, istep values are irrelevant
        if par.comp_type == "EV":
            istep_field[run] = 1
            istep_mom[run] = 1
            istep_nrg[run] = 1
            istep_energy[run] = 1
            istep_energy3d[run] = 1
            istep_nlt[run] = 1

    # Store per-run arrays
    par.istep_field = istep_field
    par.istep_mom = istep_mom
    par.istep_nrg = istep_nrg
    par.istep_energy = istep_energy
    par.istep_energy3d = istep_energy3d
    par.istep_nlt = istep_nlt
    par.kx_nlt_ind = kx_nlt_ind
    par.ky_nlt_ind = ky_nlt_ind
    n_trip = max(3 * par.n_triplets, 1)
    par.kx_triplets = kx_triplets[:n_trip]
    par.ky_triplets = ky_triplets[:n_trip]
    par.prec_single = prec_single

    if par.which_ev in ("none", ""):
        par.n_ev = 0
    if par.n_srcmoms == 0:
        par.n_srcmoms = 3
    if par.x_local:
        par.shifted_metric = False

    if par.collision_op == "none":
        par.coll = 0.0

    if not par.magn_geometry:
        par.magn_geometry = "s_alpha"

    # SVN rev from git
    if par.svn_rev == "" and par.git_branch != "":
        par.svn_rev = "4903"

    # Norm flux projection default
    if par.norm_flux_projection == -1:
        par.norm_flux_projection = 0
        if par.svn_rev not in ("", "exported"):
            try:
                rev = int(par.svn_rev)
                if rev > 0:
                    par.norm_flux_projection = int(3190 <= rev < 3846)
            except ValueError:
                pass

    # --- Compute derived parameters ---
    _compute_derived(par, nexc, endianness, state)


def _reset_par_defaults(par: GeneParameters) -> None:
    """Reset all optional parameters to defaults before parsing."""
    par.arakawa_cons_bc = False
    par.arakawa_zv = False
    par.delzonal = False
    par.n_spec = 0
    par.magn_geometry = ""
    par.n_fields = 0
    par.n_moms = 0
    par.n_energies = 6
    par.n_srcmoms = 0
    par.nrgcols = 8
    par.svn_rev = ""
    par.kx0_ind = 0
    par.ky0_ind = 0
    par.n0_global = 0
    par.write_h5 = False
    par.chpt_h5 = False
    par.num_nlt_modes = 0
    par.nlt_old = False
    par.num_nlt_pod_modes = 0
    par.nlt_pod = False
    par.nlp_gdt = 0
    par.nlp_kxind = 0
    par.nlp_kyind = 0
    par.n_triplets = 0
    par.n_pod_triplets = 0
    par.n_ev = 0
    par.lx = 0.0
    par.kx_center = 0.0
    par.mu_grid_type = "gau_lag"
    par.n_conn = 0
    par.n_pol = 1
    par.ehat = 0.0
    par.curv = 0.0
    par.amhd = 0.0
    par.hyp_x = 0.0
    par.hyp_y = 0.0
    par.hyp_z = 0.0
    par.hyp_v = 0.0
    par.hyp_perp = 0.0
    par.debye = 0.0
    par.coll = 0.0
    par.ExBrate = 0.0
    par.ExB_stime = 100000.0
    par.pfsrate = 0.0
    par.shifted_metric = False
    par.sign_Ip_CW = 1
    par.sign_Bt_CW = 1
    par.sign_Omega_CW = 0
    par.gene_version = 11
    par.in_data = "kxky"
    par.x_local = True
    par.y_local = True
    par.lilo = False
    par.comp_type = "IV"
    par.norm08 = False
    par.norm_flux_projection = -1
    par.q0 = 0.0
    par.major_R = 0.0
    par.major_Z = 0.0
    par.minor_r = 0.0
    par.kappa = 1.0
    par.s_kappa = 0.0
    par.delta = 0.0
    par.s_delta = 0.0
    par.zeta = 0.0
    par.s_zeta = 0.0
    par.drR = 0.0
    par.drZ = 0.0
    par.parscale = 0.0
    par.edge_opt = 0.0
    par.mag_prof = False
    par.diag_trap_levels = 0
    # Default reference values
    par.Bref = 1.0
    par.Lref = 1.65
    par.mref = 3.3445e-27  # m_D
    par.Qref = 1.6022e-19  # e
    par.nref = 3.5  # 1e19/m^3 (will be converted)
    par.Tref = 0.35  # keV (will be converted)
    par.omegatorref = 0.0
    par.rhostar = 0.0
    par.x0 = -1.0
    par.rad_bc_type = 0
    par.reset_limit = 0.0


def _compute_derived(
    par: GeneParameters,
    nexc: int,
    endianness: int,
    state: DiagState,
) -> None:
    """Compute derived parameters after parsing.

    Transpiled from the post-parsing section of IDL read_par.
    """
    # ky0_ind adjustment
    if par.ky0_ind > 0:
        par.nky0 += par.ky0_ind

    # ny0 / nky0 computation
    if par.y_local:
        par.ny0 = 2 * par.nky0
    else:
        par.ny0 = par.nky0
        par.nky0 = par.ny0 // 2
        par.nkx0 = 2 * par.nkx0
    par.nx0 = par.nkx0

    # Box lengths
    if par.kymin > 1e-6:
        par.ly = 2.0 * math.pi / par.kymin
    if par.x_local:
        par.dx = float(par.lx) / par.nx0 if par.nx0 > 0 else 0.0
    else:
        par.dx = float(par.lx) / (par.nx0 - 1) if par.nx0 > 1 else 0.0
    par.dy = float(par.ly) / par.ny0 if par.ny0 > 0 else 0.0
    par.dz = 2.0 * math.pi * par.n_pol / par.nz0 if par.nz0 > 0 else 0.0

    # x0 defaults
    if par.x0 < 0:
        if par.x_local:
            if par.magn_geometry in ("circular", "s_alpha"):
                if par.trpeps >= 0 and par.major_R >= 0 and par.minor_r > 0:
                    par.x0 = par.trpeps * par.major_R / par.minor_r
                else:
                    par.x0 = 0.0
        else:
            if par.magn_geometry == "circular":
                par.x0 = 0.5
    else:
        if par.trpeps <= 0 and par.major_R > 0 and par.minor_r > 0:
            par.trpeps = par.x0 * par.minor_r / par.major_R

    # Grid arrays
    if par.nky0 > 0:
        par.ky = par.kymin * np.arange(par.nky0, dtype=np.float64)
    else:
        par.ky = np.array([0.0])

    par.lxarr = np.zeros(par.nky0, dtype=np.float64)

    if par.nkx0 > 0 and par.nky0 > 0:
        par.kx = np.zeros((par.nkx0, par.nky0), dtype=np.float64)
    else:
        par.kx = np.array([[par.kx_center]])

    if par.nz0 > 0:
        par.z = math.pi * (-par.n_pol + 2.0 * par.n_pol / par.nz0 * np.arange(par.nz0))
        if par.nz0 % 2 != 0:
            par.z += math.pi * par.n_pol / par.nz0
    else:
        par.z = np.array([0.0])

    # lx from nexc if needed
    if par.lx == 0 and par.nky0 - par.ky0_ind == 1:
        if nexc != 0:
            par.lx = abs(nexc) / (par.kymin * abs(par.shat)) if par.shat != 0 else 0
        elif par.shat != 0:
            par.lx = 1.0 / (par.kymin * abs(par.shat))

    par.adapt_lx = par.lx == 0 and nexc == 0
    if par.adapt_lx:
        par.n_conn = 1

    # lxarr and kx computation
    if abs(par.shat) > 1e-3 and par.nky0 > 0:
        if par.adapt_lx:
            par.lxarr[0] = par.lx
            if par.nky0 > 1:
                par.lxarr[1:] = 1.0 / (abs(par.shat) * par.ky[1:])
        else:
            par.lxarr[:] = par.lx
    else:
        par.lxarr[:] = par.lx

    if par.nkx0 > 1:
        for ikx in range(par.nkx0 // 2 + 1):
            par.kx[ikx, :] = par.kx_center
            finite = par.lxarr != 0.0
            if np.any(finite):
                par.kx[ikx, finite] = (
                    2.0 * math.pi / par.lxarr[finite] * ikx + par.kx_center
                )
        for ikx in range(par.nkx0 // 2 + 1, par.nkx0):
            par.kx[ikx, :] = -par.kx[par.nkx0 - ikx, :] + 2.0 * par.kx_center
    elif par.nkx0 == 1:
        if par.kx0_ind > 0:
            finite = par.lxarr != 0.0
            if np.any(finite):
                par.kx[0, finite] = 2.0 * math.pi / par.lxarr[finite] * par.kx0_ind
        else:
            par.kx[:, :] = par.kx_center

    # Geometry relations
    if par.major_R == 0 and par.curv != 0:
        par.major_R = 2.0 / par.curv
    if par.curv == 0 and par.major_R != 0:
        par.curv = 2.0 / par.major_R
    if par.q0 == 0:
        par.q0 = par.curv / 2.0 * math.sqrt(par.ehat) if par.curv != 0 else 0.0
    if par.ehat == 0 and par.q0 != 0 and par.curv != 0:
        par.ehat = (2.0 * par.q0 / par.curv) ** 2

    # Endianness
    import sys

    machine_little = sys.byteorder == "little"
    state.series.swap_endian = False
    if endianness != -1:
        file_little = endianness == 1
        state.series.swap_endian = machine_little != file_little

    # in_data format
    par.in_data = "kxky"
    if par.gene_version == 10 or not par.x_local:
        par.in_data = "sxky"
    if not par.y_local:
        par.in_data = "sykx"

    if not par.x_local and par.minor_r <= 0 and par.trpeps > 0:
        par.minor_r = 2.0 * par.trpeps

    # Unit conversions
    par.Tref = par.Tref * 1e3  # keV -> eV
    par.nref = par.nref * 1e19  # 1e19/m^3 -> m^-3

    # Derived reference values
    par.cref = math.sqrt(par.Tref * par.Qref / par.mref)  # m/s
    par.rhoref = math.sqrt(par.mref * par.Tref / par.Qref) / par.Bref  # m

    state.file_par.exist = True
    state.series.par_updated = True
