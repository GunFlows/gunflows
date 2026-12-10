"""GUNDAM likelihood backend (gunflows.likelihood_sampler.base.LikelihoodSamplerProtocol): GUNDAM's engine built through
gundam_interface (GundamRuntime, GundamInterface). The only place in gunflows that imports GUNDAM and ROOT; imported only when a
training or a check uses sampler_target: gunflows.backends.gundam.LikelihoodSampler."""
from gundam_interface import GundamInterface, GundamLoader, GundamRuntime
try:
    GUNDAM = GundamLoader().importGundam()
except ImportError:
    raise ImportError("GUNDAM module not found. Please ensure GUNDAM is properly installed and in your Python path.")
try:
    import ROOT
except ImportError:
    raise ImportError("ROOT module not found. Please ensure ROOT/PyROOT is properly installed and in your Python path.")
import argparse
from gunflows.backends.gundam.pygundam_utils import big_vector_summary
from tqdm import tqdm
import sys
import time
import math
import os
from contextlib import contextmanager, redirect_stdout
import io
import numpy as np

@contextmanager
def pushd(path: str):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)

class LikelihoodSampler:
    def __init__(self, config_file, override_files=None, threads=1, data_is_asimov=False, seed=None, llh_cwd=None, light_mode=False, gpu=False,
                 backend=None):
        """
        Initialize the LikelihoodSampler with the given configuration.
        Parameters:
        - config_file: Path to the configuration file (.yaml) or Fitter output file (.root).
        - override_files: List of paths to override configuration files.
        - threads: Number of threads to use.
        - data_is_asimov: Boolean indicating if the data is Asimov (True) or real data (False).
        - seed: Random seed for reproducibility. If None, uses current time.
        - llh_cwd: Directory to change to before loading the config file. If None, uses current directory.
        - gpu: run GUNDAM's propagation on the GPU (its CUDA backend; needs a CUDA build of GUNDAM with backends).
        - backend: GUNDAM's backend, "CPU", "CUDA" or "MPS"; None (default) keeps the GUNDAM config's choice. gpu=True means "CUDA".
        """
        self.backend = backend or ("CUDA" if gpu else None)
        self.likelihood_interface = None
        self.fitter = None
        self.propagator = None
        self.fitter_root_file = None
        self.data_is_asimov = data_is_asimov  # Set to True if using asimov
        self.config_file = config_file
        self.override_files = override_files if override_files else []
        self.prior_parameter_values = None
        self.postfit_parameter_values = None
        self.prefit_covariance_matrix = None  # Not used for sampling, useful for debugging
        self.postfit_covariance_matrix = None
        self.likelihood_at_bestfit = None

        if llh_cwd is not None:
            with pushd(llh_cwd):
                self._initialize(config_file, override_files, threads, data_is_asimov, seed, light_mode=light_mode)
        else:
            self._initialize(config_file, override_files, threads, data_is_asimov, seed, light_mode=light_mode)


    def _initialize(self, config_file, override_files, threads, data_is_asimov, seed, light_mode):

        if light_mode:
            # use only one data file
            self.override_files.append("override/onlyRun5.yaml")
            print("LIGHT MODE: Using only one data file for faster initialization.", flush=True)
        # GUNDAM's engine from a config file (.yaml, .json) or a fitter output file (.root: its config, and its data histograms
        # unless data_is_asimov), in the current folder (llh_cwd)
        root = config_file.endswith('.root')
        if not root and not data_is_asimov:
            raise ValueError("Data is not set to Asimov, but no root file provided. Please provide a root file with data histograms.")
        self.runtime = GundamRuntime(loader=GundamLoader(), workDir=os.getcwd(), nCpuThreads=int(threads),
                                     configPath=None if root else config_file, outputRootPath=config_file if root else None,
                                     overrideList=list(self.override_files), dataType="Asimov", loadDataHistograms=root and not data_is_asimov,
                                     backend=self.backend)
        print("GUNDAM config:", config_file, "overrides:", self.override_files, flush=True)
        self.gundam = GundamInterface(self.runtime)
        self.gundam.configure()
        GUNDAM.setLightOutputMode(True)
        self.app = GUNDAM.GundamApp("GUNDAM: likelihood sampler")
        self.fitter = self.gundam.engine
        if root:
            self.read_fit_file()



        # Set the seed for reproducibility
        if seed is not None:
            try:
                seed = int(seed)
            except ValueError:
                raise ValueError(f"Invalid seed value: {seed}. Please provide an integer value.")
        else:
            seed = int(time.time() * 1000)  # Use current time in milliseconds
        ROOT.gRandom.SetSeed(seed)
        self._rng = np.random.default_rng(seed)  # post-fit throws (throw_one_from_covariance)
        self._throw_chol = None
        print(f"Random seed set to: {seed}")

        # Initialize the fitter engine (and, from a fit file, its data histograms) and get the likelihood interface
        self.gundam.initialize()
        if root and not data_is_asimov and hasattr(self.fitter, "getBackendsManager"):
            self.fitter.getBackendsManager().updateDataHistograms()   # the fit file's data, loaded after the engine started, to the active backend (no effect on CPU; CUDA not yet tested)
        self.likelihood_interface = self.fitter.getLikelihoodInterface()
        if root and not data_is_asimov:
            print(self.likelihood_interface.getSampleBreakdownTable())

        # Get the model propagator from the likelihood interface
        self.propagator = self.likelihood_interface.getModelPropagator()

        self.likelihood_interface.propagateAndEvalLikelihood()

        # Load the postfit covariance matrix into the propagator
        self.load_postfit_covariance_in_propagator()

        print(f"Number of parameters in the likelihood interface: {self.get_number_of_parameters()}")

        # Open an output file (will be added later)
        # self.app.openOutputFile(self.output_file)
        # self.app.writeAppInfo()

        # Print out parameters at prior
        self.prior_parameter_values = self.get_current_parameter_values()
        print(f"Parameters at prior:{big_vector_summary(self.prior_parameter_values)}")
        print(f"Current parameter values: {big_vector_summary(self.get_current_parameter_values())}")
        NLL_syst = self.compute_syst_likelihood()
        NLL_stat = self.compute_stat_likelihood()
        print(f"At Prior: NLL= {NLL_stat} (stat) + {NLL_syst} (syst) = {NLL_stat + NLL_syst}")
        # Set the current parameter values to the best fit point
        self._load_bestfit_parameter_values_() # this writes self.postfit_parameter_values and sets the current parameter values to the post-fit values
        print(f"Parameters at best fit:{big_vector_summary(self.postfit_parameter_values)}")
        print(f"Current parameter values: {big_vector_summary(self.get_current_parameter_values())}")
        self.likelihood_interface.propagateAndEvalLikelihood()
        # NLL_syst = self.compute_syst_likelihood()
        # NLL_stat = self.compute_stat_likelihood()
        tot, NLL_stat, NLL_syst = self.inject_params_and_compute_likelihood(self.postfit_parameter_values, extend_continue=False)
        print(f"At Best Fit: NLL= {2*NLL_stat} (stat) + {2*NLL_syst} (syst) = {2*(NLL_stat + NLL_syst)}")
        print(f"LH summary: {self.likelihood_interface.getSummary()}")

        print(f"NLL at best fit from fitter file: {self.likelihood_at_bestfit}")
        print(f"NLL at best fit computed:         {2*tot}")
        if self.likelihood_at_bestfit is None:
            raise RuntimeError("Likelihood at best fit not found in the root file.")
        if abs(self.likelihood_at_bestfit - 2*tot ) > 1.e-1:
            if light_mode:
                print("WARNING: Likelihood at best fit does not match the computed likelihood. This is expected in light mode.")
            else:
                raise RuntimeError("Likelihood at best fit does not match the computed likelihood. Something is wrong.")

        for i, par_name in enumerate(self.get_parameter_names()):
            min_, max_ = self.get_parameter_physical_range(par_name)
            min_lim, max_lim = self.get_parameter_limits(par_name)
            print(f" Parameter {par_name}  prior: {self.prior_parameter_values[i]:.3f}  bestfit: {self.postfit_parameter_values[i]:.3f}  limits: [{min_lim:.3f}, {max_lim:.3f}]  physical range: [{min_:.3f}, {max_:.3f}]")


        # The GUNDAM prior values are left as they are: -log L is the fit's own likelihood. (Earlier versions moved the priors to the
        # best fit here, for GUNDAM's thrower; that changed the penalty of the non-eigen-decomposed sets, i.e. the likelihood itself.
        # The post-fit throws are now drawn in numpy around the best fit, see throw_one_from_covariance.)
        if self.postfit_parameter_values is None:
            raise RuntimeError("Post-fit parameter values not loaded.")
        print("LikelihoodSampler initialized successfully.")


        ######################################
        #        INITIALIZATION DONE         #
        ######################################

    def inject_parameter_values(self, values):
        """
        Inject the given vector of parameter values into the propagator.
        Doesn't check if the value is within bounds.
        """
        if self.propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        n = 0
        current = self.get_current_parameter_values()
        for par_set in self.propagator.getParametersManager().getParameterSetsList():
            if par_set.isEnabled():
                for par in par_set.getParameterList():
                    if par.isEnabled():
                        par.setParameterValue(values[n], False)
                        n += 1
        if n != len(values):
            # If the number of values does not match, reset to previous values
            self.inject_parameter_values(current)
            raise ValueError(f"inject_parameter_values: Number of values provided ({len(values)}) does not match the number of parameters ({n}).")

    def get_parameter_physical_range(self,par_name):
        """
        Get the physical range of the parameter with the given name.
        Returns a tuple (min, max) of the parameter limits.
        """
        if self.propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        for par_set in self.propagator.getParametersManager().getParameterSetsList():
            if par_set.isEnabled():
                for par in par_set.getParameterList():
                    if par.isEnabled() and par.getFullTitle() == par_name:
                        return (par.getPhysicalLimits()[0], par.getPhysicalLimits()[1])
        raise ValueError(f"Parameter '{par_name}' not found in the propagator.")

    def get_parameter_limits(self,par_name):
        """
        Get the parameter limits of the parameter with the given name.
        Returns a tuple (min, max) of the parameter limits.
        """
        if self.propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        for par_set in self.propagator.getParametersManager().getParameterSetsList():
            if par_set.isEnabled():
                for par in par_set.getParameterList():
                    if par.isEnabled() and par.getFullTitle() == par_name:
                        return tuple(par.getParameterLimits())
        raise ValueError(f"Parameter '{par_name}' not found in the propagator.")

    def inject_params_and_compute_likelihood(self, values, extend_continue=True, verbose=0):
        """
        Inject the given vector of parameter values into the propagator and compute the likelihood.
        Returns the negative log likelihood.
        """
        if self.propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        current = self.get_current_parameter_values()
        n = 0
        out_of_domain_penalty = 0
        for par_set in self.propagator.getParametersManager().getParameterSetsList():
            if par_set.isEnabled():
                for par in par_set.getParameterList():
                    if par.isEnabled():
                        if par.isInDomain(values[n], False):
                            par.setParameterValue(float(values[n]), False)
                        else:
                            min, max = par.getParameterLimits()
                            if not extend_continue:
                                print(f"ERROR| inject_params_and_compute_likelihood: physical value out of domain for {par.getFullTitle()}: "
                                      f"value={values[n]:.6g} not in [{min:.6g},{max:.6g}]. Returning NLL=-1.", flush=True)
                                self.inject_parameter_values(current)
                                return -1,-1,0  # extend_continue=False: caller must re-throw
                            if values[n] < min:
                                out_of_domain_penalty += math.exp((min - values[n])**2) - 1
                                par.setParameterValue(min, False)
                            elif values[n] > max:
                                out_of_domain_penalty += math.exp((values[n] - max)**2) - 1
                                par.setParameterValue(max, False)
                            if (verbose): print(f"Parameter {par.getName()} has bounds [{min}, {max}]. Injected value: {values[n]:.1f}. Setting value to {par.getParameterValue():.1f} and increasing NLL by {out_of_domain_penalty:.2f}.")
                        # print(f"DEBUG| Parameter {par.getFullTitle()} set to {par.getParameterValue()} (injected value: {values[n]}, domain limits:[{min},{max}]).")
                        n += 1
            else:
                if (verbose): print(f"Parameter set {par_set.getName()} is disabled. Skipping.")
        # Making sure eigendecomposed parameters get the conversion done
        for par_set in self.propagator.getParametersManager().getParameterSetsList():
            if par_set.isEnabled() and par_set.isEnableEigenDecomp():
                par_set.propagateOriginalToEigen()
                for par in par_set.getParameterList():
                    if par.isEnabled():
                        if not par.isInDomain(par.getParameterValue()):   # = Parameter::isValueWithinBounds()
                            print(f"ERROR| inject_params_and_compute_likelihood: parameter {par.getFullTitle()} out of bounds AFTER eigen-decomposition. "
                                  f"physical value={par.getParameterValue():.6g}. Returning NLL=-1.", flush=True)
                            return -1,-1,0

        if n != len(values):
            # If the number of values does not match, reset to previous values
            raise ValueError(f"inject_parameter_values: Number of values provided ({len(values)}) does not match the number of parameters ({n}).")
        if verbose >= 2:
            print(f"DEBUG| Injected: {big_vector_summary(values)}")
            print(f"DEBUG| Current : {big_vector_summary(self.get_current_parameter_values())}")

        # Now compute the likelihood
        self.likelihood_interface.propagateAndEvalLikelihood()
        if verbose >= 2:
            print(f"computing LH at: {big_vector_summary(self.get_current_parameter_values(), 10)}")
        NLL_stat = self.likelihood_interface.getLastStatLikelihood() / 2.
        NLL_syst = self.likelihood_interface.getLastPenaltyLikelihood() / 2.
        NLL_tot = NLL_stat + NLL_syst + out_of_domain_penalty
        if verbose >= 2:
           print(f"DEBUG| NLL: {NLL_stat} (stat) + {NLL_syst} (syst) + {out_of_domain_penalty} (OOD) = {NLL_tot}")
        # print(f"DEBUG| tot NLL: {NLL_tot:.1f}")

        # # HEAVY DEBUGGING INFO
        # if (NLL_tot>700):
        #    print("disclaimer: real NLL is this divided by 2.")
        #    print(self.likelihood_interface.getSummary())

        return NLL_tot, NLL_stat, NLL_syst

    def read_fit_file(self):
        """The fit file's best-fit -log L and pre-fit covariance (its config and data histograms are read by GundamInterface)."""
        self.fitter_root_file = ROOT.TFile(self.config_file, "READ")
        if not self.fitter_root_file.IsOpen():
            raise FileNotFoundError(f"Could not open root file: {self.config_file}")

        # read best-fit NLL from file
        bf_lh_tree = self.fitter_root_file.Get("FitterEngine/postFit/bestFitStats")
        bf_lh_tree.GetEntry(0)
        self.likelihood_at_bestfit = bf_lh_tree.GetLeaf("totalLikelihoodAtBestFit").GetValue()

        # load prefit covariance matrix

        tmatrix_tmp = self.fitter_root_file.Get("FitterEngine/propagator/globalCovarianceMatrix_TMatrixD")
        self.prefit_covariance_matrix = []
        if not tmatrix_tmp:   # only kept for debugging; not every fit file has it
            print("Pre-fit covariance matrix not in the fit file (FitterEngine/propagator/globalCovarianceMatrix_TMatrixD).")
            return
        n_rows = tmatrix_tmp.GetNrows()
        n_cols = tmatrix_tmp.GetNcols()
        for i in range(n_rows):
            row = []
            for j in range(n_cols):
                row.append(tmatrix_tmp[i,j])
            self.prefit_covariance_matrix.append(row)

    def load_postfit_covariance_in_propagator(self):
        """The post-fit covariance of the fit file, as a list of lists in the parameter order of get_parameter_names(). Parameters
        held fixed in the fit are left out of Hesse's matrix: their rows go back at their names, as zeros."""
        if self.fitter_root_file is None:
            raise ValueError("Postfit covariance matrix can only be loaded from a root file.")
        h = self.fitter_root_file.Get("FitterEngine/postFit/Hesse/hessian/postfitCovarianceOriginal_TH2D")
        if not h:
            raise RuntimeError("Postfit covariance matrix not found in the root file [searched in \"FitterEngine/postFit/Hesse/hessian/postfitCovarianceOriginal_TH2D\"].")
        n_rows = h.GetNbinsX()
        labels = [h.GetXaxis().GetBinLabel(i + 1) for i in range(n_rows)]
        postfit_covariance_matrix = [[h.GetBinContent(i + 1, j + 1) for j in range(h.GetNbinsY())] for i in range(n_rows)]
        names = [str(n) for n in self.get_parameter_names()]
        if n_rows < len(names):
            k = [names.index(l) for l in labels]
            full = [[0.0] * len(names) for _ in names]
            for a, i in enumerate(k):
                for b, j in enumerate(k):
                    full[i][j] = postfit_covariance_matrix[a][b]
            postfit_covariance_matrix = full
        self.postfit_covariance_matrix = postfit_covariance_matrix
        print("Post-Fit covariance matrix loaded.")

    def read_fit_result(self, fit_file):
        """Best fit, post-fit covariance and convergence flag of another fit of the same likelihood (a gundamFitter output file,
        e.g. from other starting values), read with this sampler's propagator; this sampler's own fit is left as it was."""
        own = self.fitter_root_file, self.postfit_parameter_values, self.postfit_covariance_matrix
        try:
            self.fitter_root_file = ROOT.TFile(fit_file, "READ")
            stats = self.fitter_root_file.Get("FitterEngine/postFit/bestFitStats"); stats.GetEntry(0)
            converged = bool(stats.GetLeaf("fitConverged").GetValue())
            self._load_bestfit_parameter_values_()
            if converged:   # Hesse is skipped when the minimizer did not converge
                self.load_postfit_covariance_in_propagator()
            return self.postfit_parameter_values, (self.postfit_covariance_matrix if converged else None), converged
        finally:
            self.fitter_root_file.Close()
            self.fitter_root_file, self.postfit_parameter_values, self.postfit_covariance_matrix = own
            self.inject_parameter_values(own[1])

    def get_number_of_parameters(self):
        if self.propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        n = 0
        for par_set in self.propagator.getParametersManager().getParameterSetsList():
            if not par_set.isEnabled():
                continue
            for par in par_set.getParameterList():
                if not par.isEnabled():
                    continue
                n += 1
        return n

    def get_parameter_names(self):
        if self.propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        parameter_names = []
        for par_set in self.propagator.getParametersManager().getParameterSetsList():
            if not par_set.isEnabled():
                continue
            for par in par_set.getParameterList():
                if not par.isEnabled():
                    continue
                parameter_names.append(par.getFullTitle())
        return parameter_names

    def _load_bestfit_parameter_values_(self):
        """
        Load the post-fit parameter values from the root file and set them as the current parameter values.
        """
        if self.propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        if self.fitter_root_file is None:
            print("WARNING: No root file provided. Returning prior as best fit parameter values.")
        self.postfit_parameter_values = self.prior_parameter_values
        par_list_tnamed = self.fitter_root_file.Get("FitterEngine/postFit/parState_TNamed")
        if not par_list_tnamed:
            raise RuntimeError("Post-fit parameter values not found in the root file [searched in \"FitterEngine/postFit/parState_TNamed\"].")
        self.propagator.getParametersManager().injectParameterValues(GUNDAM.JsonType(par_list_tnamed.GetTitle()))
        # Making sure eigendecomposed parameters get the conversion done
        for par_set in self.propagator.getParametersManager().getParameterSetsList():
            if par_set.isEnabled() and par_set.isEnableEigenDecomp():
                par_set.propagateOriginalToEigen()
                for par in par_set.getParameterList():
                    if par.isEnabled():
                        if not par.isInDomain(par.getParameterValue()):   # = Parameter::isValueWithinBounds()
                            print(f"WARNING| Parameter {par.getFullTitle()} is out of bounds after eigendecomposition. Value: {par.getParameterValue()}.")
                            return -1,-1,0
        print("WARNING: Post-Fit parameter values injected as current parameter values!")
        # Now the current parameter values should be updated to the best fit values
        self.postfit_parameter_values = self.get_current_parameter_values()

    def get_current_parameter_values(self):
        if self.propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        values = []
        for par_set in self.propagator.getParametersManager().getParameterSetsList():
            if not par_set.isEnabled():
                continue
            for par in par_set.getParameterList():
                if not par.isEnabled():
                    continue
                values.append(par.getParameterValue())
        return values

    def get_list_of_samples(self, propagator):
        if propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        sample_names = []
        samples = []
        for sample in self.propagator.getSampleSet().getSampleList():
            if not sample.isEnabled():
                continue
            sample_names.append(sample.getName())
            samples.append(sample)
        return sample_names, samples

    def throw_one_from_covariance(self, printout=False, max_tries=100000):
        """One throw x = bestfit + L z from the post-fit covariance (L its Cholesky factor over the free parameters, z ~ N(0, I)),
        redrawn while x is outside the parameters' domain. Returns (x, weights, chi2): weights[i] = z_i^2 (0 for parameters fixed in
        the fit), so sum(weights) = z^T z = (x - bf)^T V^-1 (x - bf); chi2 = -2 log L at x with the fit's own priors (stat + penalty),
        the same conventions as GUNDAM's custom thrower used before (which threw around the priors, hence the old prior reset)."""
        if self._throw_chol is None:
            V = np.asarray(self.postfit_covariance_matrix, dtype=np.float64)
            free = np.flatnonzero(np.diag(V) > 0)
            self._throw_chol = (free, np.linalg.cholesky(V[np.ix_(free, free)]))
        free, L = self._throw_chol
        bf = np.asarray(self.postfit_parameter_values, dtype=np.float64)
        for _ in range(max_tries):
            z = self._rng.standard_normal(len(free))
            x = bf.copy()
            x[free] += L @ z
            with redirect_stdout(io.StringIO()):  # out-of-domain throws print an ERROR line each
                NLL_tot, NLL_stat, NLL_syst = self.inject_params_and_compute_likelihood(x, extend_continue=False)
            if NLL_tot != -1:
                break
        else:
            raise RuntimeError(f"throw_one_from_covariance: no throw inside the domain in {max_tries} tries")
        weights = np.zeros(len(bf))
        weights[free] = z ** 2
        parameter_values = [float(v) for v in x]
        weights = [float(w) for w in weights]
        NLL_stat, NLL_syst = 2 * NLL_stat, 2 * NLL_syst
        NLL_tot = NLL_stat + NLL_syst

        if printout:
            print(f"Statistical NLL: {NLL_stat}, Systematic NLL: {NLL_syst}")
            print(f"--Params : {big_vector_summary(parameter_values)}")
            print(f"--Weights: {big_vector_summary(weights)}")

        return parameter_values, weights, NLL_tot

    def compute_stat_likelihood(self):
        self.likelihood_interface.propagateAndEvalLikelihood()
        return self.likelihood_interface.getLastStatLikelihood()
    def compute_syst_likelihood(self):
        self.likelihood_interface.propagateAndEvalLikelihood()
        return self.likelihood_interface.getLastPenaltyLikelihood()


    def throw_n_from_covariance(self, n, printout=False):
        if self.propagator is None:
            raise RuntimeError("The propagator object is not initialized.")
        if self.likelihood_interface is None:
            raise RuntimeError("The likelihood interface is not initialized.")
        # Add a simple progress bar


        params_list = []
        weights_list = []
        NLL_tot_list = []
        disable_tqdm = False if sys.stdout.isatty() else True  # Use tqdm only if stdout is a terminal
        for i in tqdm(range(n), disable=disable_tqdm):
            params, weights, NLL_tot = self.throw_one_from_covariance(printout)
            params_list.append(params)
            weights_list.append(weights)
            NLL_tot_list.append(NLL_tot)
            if disable_tqdm:
                print(f"Sample {i}/{n}: NLL = {NLL_tot:.2f}, gNLL = {sum(weight for weight in weights):.2f}, Params = {big_vector_summary(params)}")
        return params_list, weights_list, NLL_tot_list

    def generate_dataset_dictionary(self, params_list, baseline_NLL_list, NLL_tot_list):
        """
        Generate a dataset dictionary from the lists of parameters, weights, and NLL values, plus the covariance matrix and the best fit parameter values.
        Dictionary structure:
        {
            "data": parameter values in the real space (params_list) [N,711]
            "log_p": negative-log likelihood (NLL_tot_list) [N,1]
            "log_q": negative-log sampling probability (baseline_NLL_list) [N,1]
            "cov": post-fit covariance matrix (self.postfit_covariance_matrix) [711,711]
            "mean": parameter values at best-fit (self.postfit_parameter_values)  [1,711]
            "par_names": names of the parameters (self.get_parameter_names) [1,711]
            "bestfit_nll": negative-log likelihood at best fit (self.likelihood_at_bestfit) [1,1]
        }
        """
        if self.postfit_covariance_matrix is None:
            raise RuntimeError("Postfit covariance matrix is not set. Please load it first.")
        if self.postfit_parameter_values is None:
            raise RuntimeError("Postfit parameter values are not set. Please load them first.")
        if len(params_list) != len(baseline_NLL_list) or len(params_list) != len(NLL_tot_list):
            raise ValueError("The lengths of params_list, baseline_NLL_list, and NLL_tot_list must be the same.")

        # printout shape of all lists
        print(f"data shape: {len(params_list)} x {len(params_list[0])} ")
        print(f"log_q shape: {len(baseline_NLL_list)} ")
        print(f"log_p shape: {len(NLL_tot_list)} ")
        print(f"cov shape: {len(self.postfit_covariance_matrix)} x {len(self.postfit_covariance_matrix[0])} ")
        print(f"mean shape: {len(self.postfit_parameter_values)} ")
        print(f"par_names shape: {len(self.get_parameter_names())} ")

        dataset_dict = {
            "data": params_list,
            "log_p": NLL_tot_list,
            "log_q": baseline_NLL_list,
            "cov": self.postfit_covariance_matrix,
            "mean": self.postfit_parameter_values,
            "par_names": self.get_parameter_names(),
            "bestfit_nll": self.likelihood_at_bestfit
        }
        return dataset_dict

    def get_gundam_config_yaml(self):
        return self.runtime._buildConfigBuilder(GUNDAM).toString()
