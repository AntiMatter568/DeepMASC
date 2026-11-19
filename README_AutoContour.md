# AutoContour

AutoContour automatically determines contour levels and generates masks for cryo-EM maps.

## Standalone Usage

<details>

### Basic Usage

```bash
conda activate DeepMASC
PYTHONNOUSERSITE=1 python contour.py
```

### Alternative: Using Direct Python Path (No Activation Required)

You can also run without activating the environment by using the direct path to the conda environment's Python interpreter:

```bash
# Find your conda/mamba environment path
conda info --envs
# OR if using mamba:
mamba info --envs

# Use the direct Python path (replace <CONDA_PATH> with your actual conda installation path)
<CONDA_PATH>/envs/DeepMASC/bin/python contour.py
```

For example:
```bash
# Common conda paths:
# Miniconda: ~/miniconda3/envs/DeepMASC/bin/python contour.py
# Miniforge: ~/miniforge3/envs/DeepMASC/bin/python contour.py
# System conda: /opt/conda/envs/DeepMASC/bin/python contour.py

~/miniconda3/envs/DeepMASC/bin/python contour.py -i examples/Class3D/job016/run_it025_class001.mrc -o output_mask -g 0
```

### Alternative: Using Module Wrapper (Recommended)

If you have installed the DeepMASC module system (see [module/README.md](module/README.md)), you can use the convenient wrapper commands:

```bash
# Load the module
module load deepmasc

# Run AutoContour using the wrapper
deepmasc-contour -i examples/Class3D/job016/run_it025_class001.mrc -o output_mask -g 0

# No need to activate conda or specify full paths!
```

Benefits:
- No need to activate conda environment
- Clean, short commands
- Works from any directory

For installation instructions, see [module/INSTALL.md](module/INSTALL.md).

### Arguments

**Required Arguments:**
* `-i, --input_map_path`: Input MRC map file to determine the contour
* `-o, --output_folder`: Output folder to store all the files
* `-g, --gpu_id`: GPU ID to use for CryoREAD prediction. Specifies which GPU device should be used for processing.

**Optional Arguments:**
* `-p, --plot_all`: Plot all components (default: False)
* `-n, --num_components`: Number of components for mixture model (default: 2)
* `-r, --refinement_mask`: Generate more fine-grained mask for refinement (default: False)
* `-b, --batch_size`: Batch size for CryoREAD prediction (default: 8)
* `-m, --morph_radius`: Radius for morphological operations (opening, closing) (default: 3)
* `-d, --mask_diameter`: The diameter of the mask in percentage to the shortest dimension of the map (from 0 to 100), set to 0 to disable (default: 95)
* `--gmm_fit {gmm,hist}`: How the mixture model is fitted (default: gmm). `gmm` fits every voxel (the fit described below). `hist` is an optional faster fit: it bins the density into `--hist_bins` bins, fits the same model to the occupied bins weighted by their voxel counts, and labels every voxel on its own values. On 20 test maps its masks differ from the `gmm` masks by at most 0.41% of their voxels; the fitting step is 1.4x to 73x faster
* `--hist_bins`: Number of density bins for `--gmm_fit hist` (default: 1024)
* `-a, --aggressive`: Use more aggressive mask cutoff when using GMM mask (default: False)
* `-c, --cutoff_prob`: The cutoff probability for the mask if using CryoREAD mask (default: 0.3)
* `--include_nucleic`: With `-r`, keep voxels where CryoREAD's sugar, phosphate or base probability exceeds `--cutoff_prob`, so nucleic-acid density in protein–nucleic complexes is masked with the protein. These voxels are added after the opening/closing of the protein mask (an opening would remove the thin sugar–phosphate backbone) and before the density-contour cut. The same run also writes the refinement mask without the nucleic classes (`prot_mask_nonucleic.mrc`, `prot_mask_nonucleic_resampled.mrc`): the protein-only mask, put through the same density-contour cut. With `--piece_rule` it also writes the piece-rule variant of that mask (`prot_mask_piece_nonucleic.mrc`, `prot_mask_piece_nonucleic_resampled.mrc`). No second CryoREAD run is made. The nucleic-on masks are unchanged by this, and a `--protein_only` run removes nucleic-off outputs left by an earlier run. This is the default and gives the paper's DeepMASC postprocessing mask; the flag is still accepted so older command lines run unchanged (default: on)
* `--protein_only`: With `-r`, leave the nucleic classes out: the protein-only mask, which was the default of earlier versions. Ignored (with a warning) without `-r` (default: off)
* `--piece_rule`: With `-r`, also write the piece-rule variant of the refinement mask (`prot_mask_piece.mrc`, `prot_mask_piece_resampled.mrc`) from the same CryoREAD run. The density cut (`--refine_cut density`) drops every voxel at or below the conservative contour; the piece rule instead keeps, whole, every 26-connected piece of the uncut mask that holds at least one voxel above the contour, and drops the other pieces. The primary mask is unchanged by this option. No piece-rule mask is written when `input_segment.mrc` is missing or on another grid (the cut is then skipped too), and a run without the option removes piece-rule outputs left by an earlier run. Cannot be combined with `--aggressive` (the rule is defined at the conservative contour). Ignored (with a warning) without `-r` (default: False)
* `--refine_cut {conservative,density,none}`: With `-r`, how the uncut CryoREAD mask (probability > `--cutoff_prob`, opening, closing, nucleic classes unless `--protein_only`) is cut (default: conservative). `conservative`: the uncut mask is resampled to the input map grid and kept only inside the conservative mask `prot_mask.mrc` (the conservative mask is used also with `--aggressive`). `density`: the uncut mask is kept only where the density exceeds the conservative contour, on the CryoREAD grid; this is the cut of earlier versions and gives their masks voxel for voxel. `none`: no cut. The nucleic-off masks get the same cut. The piece-rule masks (`--piece_rule`) are made from the uncut mask whatever the cut. With `conservative` and `none`, `prot_mask_final.mrc` (CryoREAD grid) holds the uncut mask and `prot_mask_final_resampled.mrc` the cut mask
* `--refine_cut_closing`: With `-r`, close the cut mask with a ball of radius `--refine_cut_closing_radius` (default 3 voxels) or `--refine_cut_closing_radius_a` (in Å) and keep the result inside the uncut mask. The closing runs on the grid of the cut: the CryoREAD grid for `--refine_cut density`, the input map grid for `conservative`; with `none` it does nothing (default: off)
* `--refine_cut_closing_radius`: Radius of `--refine_cut_closing` in voxels of the grid it runs on (default: 3)
* `--refine_cut_closing_radius_a`: Radius of `--refine_cut_closing` in Å, in place of `--refine_cut_closing_radius`; divided by the voxel size of the grid the closing runs on and rounded (default: not set)
* `--prob_opening_radius`: With `-r`, radius of the opening of the CryoREAD probability mask (default: `--morph_radius`)
* `--prob_closing_radius`: With `-r`, radius of the closing after that opening (default: `--morph_radius`)
* `--resume`: Reuse existing GMM/CryoREAD outputs in the output folder; the resampled mask is reused only if `refinement_mask_settings.json` records the same nucleic setting (`--protein_only` or not), `--cutoff_prob`, `--morph_radius`, probability-mask radii and cut options (default: False). The resampled piece-rule mask has its own record, `refinement_mask_piece_settings.json`, and the resampled nucleic-off masks have theirs, `refinement_mask_nonucleic_settings.json` and `refinement_mask_nonucleic_piece_settings.json` (the records of the same masks made with `--protein_only`). A resampled mask is never reused when CryoREAD ran again in the same call.
* `--debug`: Enable debug mode (default: False)

### Examples

**GMM Auto Contouring for Rough Masking:**

Using the provided example data:
```bash
PYTHONNOUSERSITE=1 python contour.py -i examples/Class3D/job016/run_it025_class001.mrc -o output_autocontour_gmm -g 0 -p
```

Using your own data:
```bash
PYTHONNOUSERSITE=1 python contour.py -i /path/to/your/map.mrc -o output_folder -g 0 -p
```

**CryoREAD Auto Refinement Masking:**

Using the provided example data:
```bash
PYTHONNOUSERSITE=1 python contour.py -i examples/Class3D/job016/run_it025_class001.mrc -o output_autocontour_cryoread -g 0 -p -r -b 16
```

Using your own data:
```bash
PYTHONNOUSERSITE=1 python contour.py -i /path/to/your/map.mrc -o output_folder -g 0 -p -r -b 16
```

</details>

## RELION GUI Integration

<details>

### Files

There is one file associated with RELION integration of AutoContour:

- `gtf_relion4_run_autocontour.py` <- **this is the main file to execute**

### RELION GUI Setup Instructions

**Note:** If you have installed the DeepMASC module system (see `module/README.md`), you can use the convenient wrapper command:
- Use `deepmasc-relion-contour` instead of `python /path/to/gtf_relion4_run_autocontour.py`
- No need to activate conda or specify full paths!

#### Traditional Setup (without module system):

1. From RELION GUI, Choose "External", then in "External Executable" box enter:
   - **External Executable**: `python /path/to/gtf_relion4_run_autocontour.py`

2. In the "Input" tab:
   - In "Input 3D reference" box, select the map file you want to generate a mask for.

3. In the "Params" tab, you can set the following parameters:
   - `gpus`: GPU IDs to use for CryoREAD prediction (required), e.g., `0` or `0,1`
   - `plot_all`: Set to `True` to generate component plots (optional, `True` or `False`)
   - `num_components`: Number of components for mixture model (optional, default: 2)
   - `refinement_mask`: Set to `True` to use CryoREAD for fine-grained masking (optional, `True` or `False`)
   - `protein_only`: With `refinement_mask`, `True` leaves the nucleic-acid classes out of the mask (optional, default: False, nucleic acid is masked with the protein)
   - `batch_size`: Batch size for CryoREAD prediction (optional, default: 4)
   - `morph_radius`: Radius for morphological operations (optional, default: 3)
   - `mask_diameter`: Diameter of spherical mask in percentage (optional, default: 95)
   - `aggressive`: Set to `True` for more aggressive masking (optional, `True` or `False`)
   - `cutoff_prob`: Cutoff probability for CryoREAD mask (optional, default: 0.3)
   - `debug`: Set to `True` to enable debug mode (optional, `True` or `False`)
   - `refine_cut`: With `refinement_mask`, how the uncut CryoREAD mask is cut: `conservative`, `density` or `none` (optional, default: conservative; see `--refine_cut` above)
   - `refine_cut_closing`: `True` to close the cut mask with a ball of radius `refine_cut_closing_radius` (default 3 voxels) or `refine_cut_closing_radius_a` (in Å), keeping the result inside the uncut mask (optional, default: False)
   - `refine_cut_closing_radius`: Radius of that closing in voxels of the grid it runs on (optional, default: 3)
   - `refine_cut_closing_radius_a`: Radius of that closing in Å, in place of `refine_cut_closing_radius` (optional)
   - `prob_opening_radius`, `prob_closing_radius`: Radii of the opening and closing of the CryoREAD probability mask (optional, default: `morph_radius`, 3)

   The new parameters are passed to `contour.py` only when set, so an unset parameter takes the `contour.py` default.

4. In the "Running" tab:
   - Set "Number of threads" to 1
   - Adjust your submission to queue settings if using a managed queue system

5. Click the "Run" button to start the job.

6. Once finished, the results will be stored in the output job directory created by RELION, containing all the output files listed in the previous section.

</details>

## Mask Generation Process

<details>

1. (Optional) Apply a spherical mask (diameter controlled by `--mask_diameter`, default: 95% of the map's smallest dimension, set to 0 to disable) to eliminate padding skip artifacts in the corners.
2. Extract all intensity and gradient features from the map where the value is non-zero.
3. Fit a Gaussian mixture model (GMM) to the features of the non-zero voxels from the previous step and classify each voxel into one of a specified number of components (controlled by `--num_components`, default: 2). The GMM is fitted by maximum likelihood (EM run to convergence: full covariance, k-means initialization, best of 3 starts, tolerance 1e-2 divided by the number of voxels, at most 500 iterations, random seed 0). Maps with 5 million or more non-zero voxels are fitted on a downsampled copy and classified at full resolution. A map that is flat inside the spherical mask (for example an empty class from RELION Class3D, all zeros) stops with an error.
4. The component with the lowest mean gradient is labeled noise and excluded from the mask; the conservative contour is the highest density in that component. If a component is left empty or the contour comes out negative, the fit is retried once with one extra component.
5. (Optional) Morphological operations are applied. Closing (fills holes) followed by opening (removes isolated points) using a spherical kernel with radius controlled by `--morph_radius` (default: 3 pixels, set to 0 to disable) to clean the mask.
6. (Optional) If aggressive masking is enabled (`--aggressive`), a second 2-component GMM, fitted the same way, further splits the retained voxels to remove weaker signal regions.
7. The final binary mask is saved as "prot_mask_final.mrc", preserving original voxel dimensions and header metadata. If `--plot_all` is enabled, histograms for each component will be saved.
8. (Optional) When `--refinement_mask` is used, the mask's contour level feeds into CryoREAD's neural network for detailed protein segmentation.

</details>

## List of Output Files

<details>

| File                                | Description                                                                                                                              |
|-------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| prot_mask_final.mrc                 | The final binary mask output. This will be either the GMM-based mask or CryoREAD-refined mask depending on your settings. With `-r` it is on the CryoREAD grid, and with `--refine_cut conservative` (default) or `none` it holds the uncut mask |
| prot_mask_final_resampled.mrc       | The final mask resampled to match the original input map dimensions (resampled via Chimera when using `--refinement_mask`, then cut by the conservative mask with `--refine_cut conservative`; otherwise a symlink to prot_mask_final.mrc). With `-r` this is the refinement mask to use |
| prot_mask.mrc                       | The conservative GMM-based binary mask, the same as prot_mask_final.mrc if `--aggressive` is not used and not using  `--refinement_mask` |
| prot_mask_aggressive.mrc            | The aggressive GMM-based binary mask, the same as prot_mask_final.mrc if `--aggressive` is used and not using  `--refinement_mask`       |
| {input_name}_hist_overall.png       | Overall density distribution histogram showing original and masked data distributions                                                    |
| {input_name}_hist_by_components.png | Component-wise density distribution histogram (generated when using `--plot_all`)                                                          |
| {input_name}_revised_contour.txt    | Text file containing revised contour levels (both conservative and aggressive) and masked percentage                                     |

When using `--refinement_mask`, additional files are generated:
| File                                      | Description                                                                                  |
|-------------------------------------------|----------------------------------------------------------------------------------------------|
| input.mrc                                 | Input map after preprocessing for CryoREAD                                                   |
| mask_protein.mrc                          | Initial protein mask from CryoREAD                                                           |
| 2nd_stage_detection/chain_protein_prob.mrc   | Protein probability map from CryoREAD (used to generate final mask)                                                        |
| 2nd_stage_detection/chain_base_prob.mrc      | Base probability map from CryoREAD                                                           |
| 2nd_stage_detection/chain_phosphate_prob.mrc | Phosphate probability map from CryoREAD                                                      |
| 2nd_stage_detection/chain_sugar_prob.mrc     | Sugar probability map from CryoREAD                                                          |
| CCC_FSC05.txt                             | Cross-Correlation between input map and masked volume and FSC 0.5 cutoff value from CryoREAD |
| prot_mask_piece.mrc                       | Piece-rule variant of the refinement mask on the CryoREAD grid (with `--piece_rule`)          |
| prot_mask_piece_resampled.mrc             | Piece-rule variant resampled to the original input map (with `--piece_rule`)                 |
| prot_mask_nonucleic.mrc                   | Refinement mask without the nucleic classes on the CryoREAD grid (unless `--protein_only`)   |
| prot_mask_nonucleic_resampled.mrc         | Refinement mask without the nucleic classes resampled to the original input map (unless `--protein_only`) |
| prot_mask_piece_nonucleic.mrc             | Piece-rule variant of the mask without the nucleic classes on the CryoREAD grid (with `--piece_rule`, unless `--protein_only`) |
| prot_mask_piece_nonucleic_resampled.mrc   | Piece-rule variant of the mask without the nucleic classes resampled to the original input map (with `--piece_rule`, unless `--protein_only`) |

</details>

