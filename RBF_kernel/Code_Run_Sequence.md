# Project Code Execution Guide (Mercer Optax Pipeline)

This document outlines the correct execution sequence, script dependencies, and structural organization of the computational pipeline.

---

## 1. Primary Computational Pipeline

These core calculation notebooks must be executed in a structured sequence. While Step 3, Step 4, and Step 5 are all structurally dependent on the completion of Step 2, they are independent of each other and can be run in any order (or in parallel) once Step 2 is finished.

Execution Flow & Dependencies:

- Step 1: Model Deviation Kernel Learning -> Step 2: Mean GP Training
- From Step 2, you can run the following branches independently:
  - Step 3: Low-Density Calculation
  - Steps 4 & 4_1: NSM & PNM Properties (updated `_edit` notebooks; can run in parallel)
  - Step 5: Crust-Core Transition Density
- After BOTH updated Steps 4 and 4_1: Step 4_3 (updated `_edit` notebook) generates FIG. 6.

1. 1_Model_Deviation_Kernel_Learning_Mercer_trainable_Lambda_optax.ipynb
   - Role: Optimizes and trains the model deviation kernel architecture (with trainable Lambda hyperparameters) first.
2. 2_Training_GP_Model_Mercer_optax.ipynb
   - Role: Trains the mean Gaussian Process (GP) framework utilizing the optimized kernel from Step 1.
3. 3_Low_Density_Parameters_Calculation_Mercer_optax.ipynb
   - Role: Computes and extracts the low-density physical parameters. (Depends on Step 2; Independent of Steps 4 & 5)
4. Matter Properties Calculation
   - `4_Neutron_Star_Matter_Properties_Calculation_Mercer_optax_edit.ipynb`
     - Role: Evaluates NSM properties sample by sample from joint EOS and derivative samples, then fits GPs to the resulting quantities for the updated FIG. 6. (Depends on Step 2; Independent of Steps 3, 4_1 & 5)
     - Previous version: `4_Neutron_Star_Matter_Properties_Calculation_Mercer_optax.ipynb`. Fitted separate GPs to the sampled beta-equilibrium asymmetry, energy per particle, and partial density derivative of the energy per particle along the equilibrium path. Used these GPs and their derivatives to calculate pressure and sound speed squared with first-order uncertainty propagation, neglecting some cross-derivative covariances.
   - `4_1_Pure_Neutron_Matter_Mercer_optax_edit.ipynb`
     - Role: Evaluates PNM properties sample by sample at fixed isospin asymmetry, then fits GPs to the resulting quantities for the updated FIG. 6. (Depends on Step 2; Independent of Steps 3, 4 & 5)
     - Previous version: `4_1_Pure_Neutron_Matter_Mercer_optax.ipynb`. Obtained the energy per particle and its first and second density derivatives directly from the trained EOS GP at fixed isospin asymmetry equal to one, without sampling and additional GP fitting. Pressure followed from an exact linear transformation of the first density derivative, while the sound-speed ratio used first-order uncertainty propagation.
5. 5_Crust_Core_Transition_Density_L_S_v_K_tau_Calculation_Mercer_optax.ipynb
   - Role: Calculates the final Crust-Core Transition Density regions. (Depends on Step 2; Independent of Steps 3 & 4)

---

## 2. Dependency-Driven Analyses

The following notebooks are structurally dependent on the completion of the baseline Gaussian Process architecture. They can only be executed after 2_Training_GP_Model_Mercer_optax.ipynb has run successfully:

* 4_2_Symmetric_Nuclear_Matter_Mercer_Hadronic_optax.ipynb
  - Investigates hadronic calculations for Symmetric Nuclear Matter (SNM).
* 2D_Correlation_Figure_Mercer_optax.ipynb
  - Generates 2D correlation plots based on the trained GP model outputs.

---

## 3. Manuscript Figure Mapping & Regeneration

This section maps each figure in the manuscript to its corresponding notebook. Use these scripts to reproduce or modify specific figures after their respective parent data calculations are completed.

### Important Requirements & Notes

* FIG. 11 (4_3) Prerequisites: To generate the updated FIG. 11, complete BOTH `4_Neutron_Star_Matter_Properties_Calculation_Mercer_optax_edit.ipynb` (Step 4) AND `4_1_Pure_Neutron_Matter_Mercer_optax_edit.ipynb` (Step 4_1), then run `4_3_Neutron_Star_Matter_Properties_Figure_Mercer_optax_edit.ipynb`.
* Performance Warning: The script for FIG. 9 & FIG. 10 (3_1) requires sampling and plotting a massive grid of data points. Please keep in mind that it may take a significant amount of time to run completely.

* FIG. 1 (../MCP_coeff_2_panel_alt.pdf) - ../MCP_Figure.ipynb
* FIG. 3 (figures/1D_Illustration_3_panel_SNM.pdf) - 1D_illustration_Figure_SNM_Mercer_Lambda_optax.ipynb (Independent 1D illustrative case)
* FIG. 9 (figures/EOS_parameters_without_Explanation_K_tau_95_true_figure.pdf) - 3_1_Low_Density_Parameters_Figure_Mercer_optax.ipynb (Requires Step 3 data)
* FIG. 10 (figures/delta_multi_percentiles_2_panel_two.pdf) - 3_1_Low_Density_Parameters_Figure_Mercer_optax.ipynb (Requires Step 3 data)
* FIG. 11 (figures/NSM_PNM_figure_corr_no_letters_with_interpolations_two_edit.pdf) - `4_3_Neutron_Star_Matter_Properties_Figure_Mercer_optax_edit.ipynb` (Requires outputs from BOTH updated Step 4 and Step 4_1 notebooks)
* FIG. 12 (figures/x_stability_credible_2.0_all_levels_no_limit_standard_continuous_two.pdf) - 5_1_Crust_Core_Transition_Density_L_S_v_K_tau_Calculation_Mercer_optax.ipynb (Requires Step 5 data)
* FIG. 13 (figures/corner_plot_last_changed_no_limit_continuous_95_true_figure.pdf) - 5_1_Crust_Core_Transition_Density_L_S_v_K_tau_Calculation_Mercer_optax.ipynb (Requires Step 5 data)

### Updated FIG. 6 Method: Direct Sampling Followed by GP Fitting

The three `_edit.ipynb` notebooks listed above form the updated FIG. 6 workflow. The calculation notebooks evaluate the observables sample by sample before fitting additional GPs for interpolation, replacing the original first-order uncertainty-propagation route for the derived observables.

* NSM (Step 4): Jointly sample the energy per particle and its first and second partial derivatives with respect to density and isospin asymmetry, including the mixed derivative. Determine beta equilibrium for each sample and obtain the density derivative of its equilibrium asymmetry by implicit differentiation. Evaluate the pressure and sound speed squared sample by sample, and fit GPs to the sampled energy per particle, equilibrium asymmetry, pressure, and sound speed squared.
* PNM (Step 4_1): At fixed isospin asymmetry equal to one, jointly sample the energy per particle and its first and second density derivatives. Evaluate the pressure and sound speed squared sample by sample, and fit GPs to the sampled energy per particle, pressure, and sound speed squared.
* Plotting (Step 4_3): Use the fitted GP predictions from both updated calculation notebooks to plot the energy per particle, proton fraction, pressure, and sound speed squared. Obtain the NSM proton fraction from the equilibrium-asymmetry GP through the exact linear transformation. The plotted means and uncertainty bands are those of the fitted GPs, rather than the raw sample summaries.

Previous plotting version: `4_3_Neutron_Star_Matter_Properties_Figure_Mercer_optax.ipynb`. Plotted the NSM and PNM outputs from the original calculation notebooks, including pressure and sound-speed uncertainties obtained through the propagation procedures described above.

Use the updated NSM and PNM outputs together when regenerating FIG. 6. The versions without `_edit` are not additional prerequisites for the updated figure.

---

## 4. Other Independent Frameworks

The following script operates entirely in isolation from the rest of the pipeline and focuses on the 1D illustrative case for PNM:

* 1D_illustration_Figure_Mercer_Lambda_optax.ipynb
