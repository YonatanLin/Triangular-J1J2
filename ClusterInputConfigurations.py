import argparse

def parse_bool(value):
    if isinstance(value, bool):
        return value

    normalized = value.strip().lower()
    if normalized in {"true", "t", "1", "yes", "y"}:
        return True
    if normalized in {"false", "f", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def optional_bool(value):
    if value == "None":
        return None
    else:
        return parse_bool(value)


def optional_int(value):
    if value == "None":
        return None
    else:
        return int(value)


def optional_parity(value):
    """ virtual_parity: None, 0, 1 or "both" (Main.VIRTUAL_PARITY_BOTH) """
    if value == "None":
        return None
    if str(value).strip().lower() == "both":
        return "both"
    return int(value)


def optional_float(value):
    if value == "None":
        return None
    else:
        return float(value)


def optional_str(value):
    if value == "None":
        return None
    else:
        return str(value)


dmrg_input_params = [
    ("Lx", int),
    ("Ly", int),
    ("bc", str),
    ("bc_MPS", str),
    ("initial_state", str),
    ("conserve", parse_bool),
    ("J2", float),
    ("geometry", str),
    ("chi_max", int),
    ("max_sweeps", int),
    ("norm_magz", float),
    ("initial_psi_dir", str),
    ("Delz", optional_float),
    ("mixer", optional_bool, None),  # None: DMRG with the mixer (default_dmrg_params)
    ("ramp", optional_bool, None),  # None: the default chi ramp; False (0): start at chi_max right away
    ("remove_sites", optional_str, None),  # None: the full cylinder; edges: one site removed on each open edge
                                           # (the odd sector, see Main.ParseRemovedSites)
    ("J1_e2", float, 1.0),  # the nematicity: the NN coupling around the YC cylinder (e2 bonds), 1 on the other NN
                            # bonds; YC only (not helical, not XC), _J1e2_<J1_e2> in the dir name when not 1
    ("cut_blocks", optional_bool, False)]  # True: an iMPS from file that is several copies of a state is cut to
                                           # one of them first (iMPSBlocks.CutBlocks), _cut at the end of the dir name

dmrg_params_excluded_from_dirname = ["initial_psi_dir"]

# the Kagome DMRG run has the triangular parameters without the triangular geometry, the chi ramp switch (the
# Kagome runs keep the default ramp), the site removal, the nematicity and the cut, in the same order
kagome_dmrg_input_params = [param for param in dmrg_input_params
                            if param[0] not in ("geometry", "ramp", "remove_sites", "J1_e2", "cut_blocks")]

# the adiabatic flux insertion (FluxInsertion.TriangularFluxInsertionJ1J2DMRG), fluxes in units of pi; see
# FluxInsertionJ1J2DMRG for the meaning and defaults of the optional ones
flux_dmrg_input_params = [
    ("Lx", int),
    ("Ly", int),
    ("bc", str),
    ("bc_MPS", str),
    ("geometry", str),
    ("initial_psi_dir", str),  # the converged zero flux DMRG run (its psi_gs.pkl)
    ("init_name", str),  # a short name of the initial state, _init_<init_name> in the run directory name
    ("J2", float),
    ("chi_max", int),
    ("Delz", float, 1.0),
    ("flux_max", float, 2.0),
    ("flux_step", float, 0.1),
    ("max_sweeps", int, 5),
    ("min_sweeps", int, 2),
    ("max_E_err", float, 1.0e-8),
    ("max_S_err", float, 1.0e-5),
    ("svd_min", float, 1.0e-7),
    ("max_sweeps_start", int, 20),
    ("min_fidelity", float, 0.95),
    ("min_start_fidelity", float, 0.999),
    ("max_infidelity_ratio", optional_float, 10.0),  # None: no jump check of the infidelity
    ("max_refinements", int, 3),
    ("n_tm_eigs", int, 10),
    ("save_correlations", parse_bool, True),
    ("initial_psi_fname", optional_str, None),
    ("ramp", str, "flux"),  # flux, or J1_e2: the NN coupling around the YC cylinder ramped up from 1 without flux
    ("J1_e2_max", float, 2.0),  # the J1_e2 ramp: its last value
    ("J1_e2_step", float, 0.05),  # the J1_e2 ramp: its step, _dJ1e2_<step> in the run directory name when not 0.05
    ("max_E_drop", optional_float, 1.0e-7)]  # flux: a step whose energy is lower than the previous flux's by more than
                                             # this is stopped and halved, up to flux 2; None: no energy check

postprocess_input_params = [
    ("results_dir", str),
    ("post_process_type", str)
]

gutzwiller_input_params = [
    ("Lx", int),
    ("Ly", int),
    ("chi_max", int),
    ("flux", float),
    ("geometry", str),
    ("bc_MPS", str),
    ("gs_manifold_index", int),
    ("model_type", optional_str),
    ("norm_magz", float),
    ("monopole_Q", int),
    ("svd_min", optional_float),
    ("jastrow_nn_zz", float, 0.0),
    ("jastrow_chi_max", optional_int, None),
    ("jastrow_nn_xy", float, 0.0),
    ("jastrow_trotter_res", optional_float, None),
    ("z2_bond_sign", int, 1),
    ("virtual_parity", optional_parity, None),  # None: 1 infinite, 0 finite; both: the 0 and 1 sectors of the same
                                                # Slater iMPS, in the _vpar_0 and _vpar_1 dirs (infinite, temfpy)
    ("helical", parse_bool, False),
    ("remove_sites", optional_str, None),  # None: the full cylinder; edges: one spin site (both fermion flavors)
                                           # removed on each open edge, the odd sector (see Main.ParseRemovedSites)
    ("circ_hopping", float, 1.0),  # Dirac pi flux, Z2{pi}A and Z2{pi}B ansatze: hopping around the YC cylinder (e2
                                   # bonds) relative to the other NN bonds
    ("nnn_hopping", float, 0.0),  # Dirac pi flux and Z2{pi}A ansatze: the nematic NNN hopping on the e1 + e2 and
                                  # 2 e2 - e1 bonds (Gutzwiller.MonopoleCondensatePiFluxModel.AddNNNHopping);
                                  # _tnnn_<nnn_hopping> in the dir name when nonzero
    ("gutz_method", str, "temfpy"),  # temfpy: abrikosov_ph of the interleaved Slater MPS (bond dimension chi_max);
                                     # factorized: per spin sector Slater (i)MPS, variational fit to chi_max
                                     # (Gutzwiller.FactorizedGutzwillerProjection / ...Infinite; spin symmetric, no
                                     # pairing, norm_magz = 0)
    ("sector_chi_max", optional_int, None),  # factorized: bond dimension of each sector Slater (i)MPS, None: ceil(sqrt(
                                            # chi_max)) finite, ceil(chi_max / 2) infinite (Main.ResolveSectorChiMax)
    ("iMPS_Lx_factor", int, 50),  # iMPS: the unit cell is cut from finite cylinders of iMPS_Lx_factor and one more
                                 # unit cells (both routes), Main.IMPS_LX_FACTOR_DEFAULT; _Lxfac_<n> in the dir name
                                 # when not 50
    ("fact_max_sweeps", optional_int, None),  # factorized: maximal variational fit sweeps, None: 10 finite, 20
                                              # infinite; _fsweeps_<n> in the dir name when set
    ("z2_nematic_bond", str, "e2"),  # Z2 ansatz: the NN direction (e1, e2 or e2-e1) with the special amplitudes of the
                                    # nematic Z2{0}A state (Main.Z2_NEMATIC_BONDS, e2 around the YC cylinder);
                                    # _nem_<bond> in the dir name when not e2
    ("nnn_pairing", float, 0.0),  # Z2{pi}B ansatz (model_type Z2piB): the NNN singlet pairing Delta^NNN on top of the
                                  # Dirac pi flux hoppings; _dnnn_<nnn_pairing> in the dir name of every Z2piB run
    ("onsite_pairing", float, 0.0),  # Z2{pi}A ansatz (model_type Z2piA): the on-site singlet pairing zeta on top of the
                                     # Dirac pi flux hoppings; _zeta_<onsite_pairing> in the dir name of every Z2piA run
    ("nn_pairing", float, 0.0),  # nematic Z2{pi}B ansatz (model_type Z2piB, Lu's nematic No. 18): the NN singlet pairing
                                 # on the e1 and e2 - e1 bonds, with opposite ratios to the hoppings
                                 # (Gutzwiller.MonopoleCondensatePiFluxModel.AddNNPairing); _dnn_<nn_pairing> in the dir
                                 # name when nonzero
    # the initial guess of the factorized iMPS fit (Main.FactGuessDirTag; factorized iMPS only), each None for its
    # default and in the dir name when not the default:
    ("fact_guess_Lx", optional_int, None),  # least columns of the shorter finite cylinder (rounded up to an even number
                                            # of unit cells, the longer has one more), None: 12; _guessLx_<columns>
    ("fact_guess_sector_chi", optional_int, None),  # its sector Slater bond dimension, None: 32; _guesschi0_<n>
    ("fact_guess_chi", optional_int, None),  # its projected bond dimension, None: 128; _guesschi_<n>
    # (not named chi...: the .sub passes --chi, argparse's abbreviation of --chi_max)
    ("csl_theta", float, 0.0)  # chiral spin liquid ansatz (model_type CSL): the staggered flux theta, in units of pi as
                               # flux, of the [theta, pi - theta] state (Gutzwiller.MonopoleCondensatePiFluxModel),
                               # 0: Dirac; _theta_<csl_theta> in the dir name of every CSL run. The Dirac points see
                               # flux - csl_theta Ly / 3: flux = flux(theta = 0) + csl_theta Ly / 3 stays on them
]

# the Kagome Gutzwiller run has the triangular parameters without the triangular geometry, ansatz choice, site
# removal, hopping anisotropy, projection method, iMPS cylinder length, fit sweeps and fit initial guess, in the same
# order
triangular_only_gutzwiller_params = ("geometry", "model_type", "z2_bond_sign", "helical", "remove_sites",
                                     "circ_hopping", "nnn_hopping", "gutz_method", "sector_chi_max", "iMPS_Lx_factor",
                                     "fact_max_sweeps", "z2_nematic_bond", "nnn_pairing", "onsite_pairing",
                                     "nn_pairing", "fact_guess_Lx", "fact_guess_sector_chi", "fact_guess_chi",
                                     "csl_theta")
kagome_gutzwiller_input_params = [param for param in gutzwiller_input_params
                                  if param[0] not in triangular_only_gutzwiller_params]

afm_dispersion_input_params = [
    ("Ly", int),
    ("chi_max", int),
    ("kx", optional_float),
    ("ky", optional_float),
    ("gs_path", str)
]


dmrg_gutz_comp_input_params = [("Lx", int), ("Ly", int), ("geometry", str), ("bc_MPS", str),
                               ("dmrg_initial_state", str), ("dmrg_conserve", int),
                               ("dmrg_chi_max", optional_int), ("dmrg_max_sweeps", optional_int),
                               ("dmrg_parent_dir", str), ("J2", optional_float, None),
                               ("Delz", optional_float, 1.0), ("gutz_chi_max", int), ("gutz_flux", float),
                               ("gutz_gs_manifold_index", int), ("gutz_mon_Q", int), ("gutz_parent_dir", str),
                               ("model_type", optional_str), ("norm_magz", float), ("parameter_file", str),
                               ("jastrow_nn_zz", float, 0.0), ("jastrow_chi_max", optional_int, None),
                               ("jastrow_nn_xy", float, 0.0), ("jastrow_trotter_res", optional_float, None),
                               ("dmrg_mixer", optional_bool, None), ("virtual_parity", optional_int, None)]


def input_param_name(param):
    return param[0]


def input_param_type(param):
    return param[1]


def input_param_default(param):
    return param[2] if len(param) > 2 else None


def build_parser(input_params):
    parser = argparse.ArgumentParser(
        description="Run TestTriangularLattice with command line parameters."
    )
    for param in input_params:
        has_default = len(param) > 2
        parser.add_argument("--" + input_param_name(param), type=input_param_type(param),
                            required=not has_default, default=input_param_default(param))

    return parser


def RunFromCommandLine(input_params, run):
    """ calls run with the input_params parsed from the command line as keyword arguments """
    args_dict = vars(build_parser(input_params).parse_args())
    run(**{input_param_name(param): args_dict[input_param_name(param)] for param in input_params})


def CreateTriangularCaseDirFromInputFile(main_results_dir, input_file, input_params, excluded_params,
                                         dir_name_generator, condor_cases_filename, memory_MB=None):
    """ memory_MB: a function of the parameters of a run (a dictionary, the values of the input file as strings) giving
        its memory request in MB, written to the cases file before the case directory (None: no such column) """
    with open(input_file, "r") as file:
        input_file_lines = file.readlines()
    params_names = input_file_lines[0].strip().split(" ")
    expected_params = [input_param_name(param_data) for param_data in input_params]
    # params with a default may be left out of the header (e.g. input files from before they were added)
    expected_params_in_header = [input_param_name(param) for param in input_params
                                 if len(param) <= 2 or input_param_name(param) in params_names]
    assert (params_names == expected_params_in_header), \
        f"Bad input header: got {params_names}, expected {expected_params} (params with defaults are optional)"

    input_for_condor = open(condor_cases_filename, 'w')
    for line in input_file_lines[1:]:
        params = line.strip().split(" ")
        n_tokens = len(line.split(" "))
        expected_n_tokens = len(params_names)
        assert(n_tokens == expected_n_tokens), f"line has {n_tokens} tokens, expected {expected_n_tokens} tokens"
        
        parsed_params = dict(zip(params_names, params))
        kwargs = {input_param_name(param): parsed_params.get(input_param_name(param), input_param_default(param))
                  for param in input_params if (input_param_name(param) not in excluded_params)}
        if "bc" in kwargs:
            kwargs["bc"] = kwargs["bc"].split("-")
        
        case_folder = dir_name_generator(main_results_dir, **kwargs)
        # all input params, with the defaults of the ones left out of the header, in the order of the .sub queue
        condor_params = [str(parsed_params.get(input_param_name(param), input_param_default(param)))
                         for param in input_params]
        if memory_MB is not None:
            mem_MB = memory_MB(kwargs)
            condor_params.append(str(mem_MB))
            print(f"{case_folder}: memory request {mem_MB} MB")
        input_for_condor.write(" ".join(condor_params) + " " + case_folder + "\n")
