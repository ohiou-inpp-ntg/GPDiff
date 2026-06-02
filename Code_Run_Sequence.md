# Project Code Execution Guide (Mercer Optax Pipeline)

This document outlines the correct execution sequence, script dependencies, and structural organization of the computational pipeline.

---

## 1. Primary Computational Pipeline

These core calculation notebooks must be executed in a structured sequence. While Step 3, Step 4, and Step 5 are all structurally dependent on the completion of Step 2, they are independent of each other and can be run in any order (or in parallel) once Step 2 is finished.

Execution Flow & Dependencies:
- Step 1: Model Deviation Kernel Learning -> Step 2: Mean GP Training
- From Step 2, you can run the following branches independently:
  |---> Step 3: Low-Density Calculation
  |---> Step 4 & 4_1: NSM & PNM Properties (Can run in parallel)
  |---> Step 5: Crust-Core Transition Density

1. 1_Model_Deviation_Kernel_Learning_Mercer_trainable_Lambda_optax.ipynb
   - Role: Optimizes and trains the model deviation kernel architecture (with trainable Lambda hyperparameters) first.
2. 2_Training_GP_Model_Mercer_optax.ipynb
   - Role: Trains the mean Gaussian Process (GP) framework utilizing the optimized kernel from Step 1.
3. 3_Low_Density_Parameters_Calculation_Mercer_optax.ipynb
   - Role: Computes and extracts the low-density physical parameters. (Depends on Step 2; Independent of Steps 4 & 5)
4. Matter Properties Calculation
   - 4_Neutron_Star_Matter_Properties_Calculation_Mercer_optax.ipynb
     - Role: Evaluates the macroscopic properties of Neutron Star Matter (NSM). (Depends on Step 2; Independent of Steps 3 & 5)
   - 4_1_Pure_Neutron_Matter_Mercer_optax.ipynb
     - Role: Computes the properties of Pure Neutron Matter (PNM). (Depends on Step 2; Independent of Steps 3 & 5)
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

## Important Requirements & Notes:
* FIG. 6 (4_3) Prerequisites: To generate FIG. 6, you must complete the calculations in BOTH 4_Neutron_Star_Matter_Properties_Calculation_Mercer_optax.ipynb (Step 4) AND 4_1_Pure_Neutron_Matter_Mercer_optax.ipynb (Step 4_1).
* Performance Warning: The script for FIG. 4 & FIG. 5 (3_1) requires sampling and plotting a massive grid of data points. Please keep in mind that it may take a significant amount of time to run completely.

* FIG. 1 - MCP_Figure.ipynb
* FIG. 2 - 2_1_Training_GP_Model_Figure_Mercer_optax.ipynb (Requires Step 2 data)
* FIG. 3 - 1D_illustration_Figure_SNM_Mercer_Lambda_optax.ipynb (Independent 1D illustrative case)
* FIG. 4 - 3_1_Low_Density_Parameters_Figure_Mercer_optax.ipynb (Requires Step 3 data)
* FIG. 5 - 3_1_Low_Density_Parameters_Figure_Mercer_optax.ipynb (Requires Step 3 data)
* FIG. 6 - 4_3_Neutron_Star_Matter_Properties_Figure_Mercer_optax.ipynb (Requires BOTH Step 4 and Step 4_1 data)
* FIG. 7 - 5_1_Crust_Core_Transition_Density_L_S_v_K_tau_Calculation_Mercer_optax.ipynb (Requires Step 5 data)
* FIG. 8 - 5_1_Crust_Core_Transition_Density_L_S_v_K_tau_Calculation_Mercer_optax.ipynb (Requires Step 5 data)

---

## 4. Other Independent Frameworks

The following script operates entirely in isolation from the rest of the pipeline and focuses on the 1D illustrative case for PNM:

* 1D_illustration_Figure_Mercer_Lambda_optax.ipynb