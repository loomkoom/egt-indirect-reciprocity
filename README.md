# Artificial Agents Facilitate Human Cooperation through Indirect Reciprocity

This is a Python port of the Julia and Mathematica code for the [ECAI 2024 paper](https://doi.org/10.3233/FAIA240869) by Alexandre Pires and Fernando P. Santos.
It studies how the fraction of artificial agents (AAs), the benefit of cooperation and different types of error affect cooperation under several social norms.

The port covers the Julia model, studies and plotting scripts, and the [Mathematica notebook for Figures 3 and 4](#simplex-plots-for-figures-3-and-4).

It also includes the code for the authors' [AAMAS 2025 follow-up paper](#follow-up-paper). 

Its code is in `src/followup_paper/`.
Everything else in this README is about the ECAI 2024 paper unless stated otherwise.

## Quick start

Run all commands from the directory containing this README. 

The scripts in `src/` read and write `Plots/` relative to the working directory.

**Python 3.12 is recommended**, as numerical checks ran on that version. 

**Up to 3.14** should be compatible (based on dependencies).

Choose **one** of the following setup options (uv, pip or conda). uv is recommended.

### uv

```sh
uv sync --python 3.12
```

For the commands below, use `uv run python` in place of `python`, for example `uv run python check/check_points.py`.

### pip

With Python 3.12 installed, create a virtual environment.

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash, then install the dependencies.

```sh
python -m pip install -r requirements.txt
```

### Conda

```sh
conda env create -f environment.yml
conda activate indirect-reciprocity
```

### Check the installation

```sh
python check/check_points.py
```

The check compares 480 states against bundled Julia reference values and prints the largest differences. 
A typical run gives about `2e-4` for reputation and `7e-8` for transition probabilities. 
For a longer comparison of 90 cooperation indices, run `python check/check_coop_index.py`. 
Both checks report differences for you to inspect.

To make a figure using the bundled results, run

```sh
python src/main_paper/coop_plots_makie.py
```

This regenerates [the cooperation index plot](Plots/example_coop_study/final_coop_index.pdf) using Matplotlib. 

It replaces the existing PDF and leaves the numerical results untouched.

## Code structure

The code for the ECAI 2024 paper is in `src/main_paper/`. 

The [follow-up paper](#follow-up-paper) has its own code in `src/followup_paper/`. 

The two folders do not use each other's files.

- [reputation_dynamics.py](src/main_paper/reputation_dynamics.py) calculates how reputations evolve for a given mix of strategies.
- [strategy_dynamics.py](src/main_paper/strategy_dynamics.py) calculates fitness, strategy transitions, stationary distributions and the cooperation index.
- [utils.py](src/main_paper/utils.py) handles social norm errors, stationary distribution calculations and file input and output.
- [simplex_study.py](src/main_paper/simplex_study.py) and [simplex_plots.py](src/main_paper/simplex_plots.py) contain the calculations and plots from `ir_dynamics_with_AAs.nb`.
- [check/](check/) contains the comparison scripts, reference CSV files and the Julia script used to generate reference values.

The port uses 64-bit floating-point arithmetic and Matplotlib for all figures. The Julia studies use the stationary distribution solver from egttools. The Mathematica study uses SciPy's Arnoldi solver to select the eigenvector with the largest real part.


## Running the studies

**For the Julia studies, choose a fresh `foldername` at the top of the study script before each run.**

The default folders already contain example results. 

These studies write to `Plots/<foldername>/` and append to any existing `results.txt`. 

The [simplex study](#simplex-plots-for-figures-3-and-4) uses a filename prefix instead.

See [Known issues](#known-issues) before interpreting the plots.

| Command | What it studies | Figures | Approximate runtime |
| --- | --- | --- | --- |
| `python src/main_paper/cooperation_study.py` | Cooperation index as the fraction of AAs varies | Paper 2 and 5 | 6 min |
| `python src/main_paper/simplex_study.py` | Reputation, cooperation, stationary distribution and selection gradients | Paper 3 and 4 | 4–5 s per setting |
| `python src/main_paper/b_study.py` | Cooperation index as the benefit of cooperation (`b`) varies | Supplement 1 | 10 min |
| `python src/main_paper/grad_disc_alld_study.py` | Gradient of selection between always defecting (AllD) and discriminating (Disc) | Supplement 5 and 7 | 4 s |
| `python src/main_paper/error_study.py` | Effects of execution, assignment and assessment errors | Supplement 10–13 | About 1 hour (estimated) |

The study parameters are at the top of each script. 
The cooperation, benefit and error studies use eight worker processes by default. 

Adjust `n_processes` to suit your machine.

- For Figure 2, keep the default dynamic reputations in `src/main_paper/cooperation_study.py`.
- For Figure 5, set `fixedAAreputations = True` 
  - run once with `fixedAARep = "G"` (Good) 
  - run once with `fixedAARep = "B"` (Bad). 
  - Give each run its own folder.

### Simplex plots for Figures 3 and 4

Run `python src/main_paper/simplex_study.py` from the repository root. 
The default is the saved notebook example, Shunning with four Disc agents (`SH_AA4_`). 
Each run writes three PDFs (`rep.pdf`, `coop.pdf`, `dist.pdf`) and the cooperation index (`coop.txt`) to [Plots/FinalSimplexes/](Plots/FinalSimplexes/). 
The script prefixes each filename with `simplexFileName` and replaces existing files with that prefix.

To reproduce the six settings in the paper, edit `socialnorm`, `fractionOfAAs` and `simplexFileName` in the Variables section of `src/main_paper/simplex_study.py`. 

Run the script once per setting. 
The links below open the corresponding stationary distribution plots.

| Social norm | `socialnorm` | Figure 3 · `fractionOfAAs = 0` | Figure 4 · `fractionOfAAs = 1 / 25` |
| --- | --- | --- | --- |
| Image-Score | `(1, 0, 1, 0)` | [`IS_AA0_`](Plots/FinalSimplexes/IS_AA0_dist.pdf) | [`IS_AA4_`](Plots/FinalSimplexes/IS_AA4_dist.pdf) |
| Simple-Standing | `(1, 0, 1, 1)` | [`SS_AA0_`](Plots/FinalSimplexes/SS_AA0_dist.pdf) | [`SS_AA4_`](Plots/FinalSimplexes/SS_AA4_dist.pdf) |
| Stern-Judging | `(1, 0, 0, 1)` | [`SJ_AA0_`](Plots/FinalSimplexes/SJ_AA0_dist.pdf) | [`SJ_AA4_`](Plots/FinalSimplexes/SJ_AA4_dist.pdf) |

The notebook exports individual plots. The authors assembled the stationary distributions and reputation insets into Figures 3 and 4 separately. The Python plots retain the notebook's gray circles for unreachable states. Matplotlib approximates Mathematica's automatic arrow scaling and layout.

With the default Shunning settings, run `python check/check_simplex.py` to compare all 325 reachable points and arrows against the saved notebook graphics. The [reference CSV](check/simplex_SH_AA4.csv) contains point coordinates, values recovered from the three color legends and arrow displacements. The saved cooperation index is 0.115882816. The Python run gave 0.115882483.

### Plotting saved results

The plotting scripts read `parameters.txt` and `results.txt`. 

For example, if you set `foldername = "coop_run_1"` in `src/main_paper/cooperation_study.py`, use the following settings to plot that run.

- In `src/main_paper/coop_plots_makie.py`:
  - set `foldername = "coop_run_1"` 
  - run `python src/main_paper/coop_plots_makie.py` for a single PDF.
- In `src/main_paper/coop_plots.py`
  - set `foldername_1 = "Plots/coop_run_1/"`
  - run `python src/main_paper/coop_plots.py` for a PNG. 
  - To compare three runs, also set `foldername_2` and `foldername_3`
  - uncomment the two fixed-reputation reads and set `results = [disc_baseline, disc_fixed_g, disc_fixed_b]`.

After an error study, set `folder_title` in `src/main_paper/error_plots.py` to the study's `foldername` and run `python src/main_paper/error_plots.py` to generate one PNG per social norm.

### Parameter notebook

A starting example notebook can be found in [notebooks/parameters.ipynb](notebooks/parameters.ipynb).

[notebooks/parameters.ipynb](notebooks/parameters.ipynb) plots the cooperation index for different numbers of AAs, strengths of selection (β) and benefits of cooperation (`b`). 

All parameters are in one cell at the top. A full run takes about one minute with eight processes. 

The notebook needs Jupyter, which is not in the project dependencies. With uv, run

```sh
uv run --with jupyterlab jupyter lab notebooks/parameters.ipynb
```

With pip or Conda, activate the environment, then run

```sh
python -m pip install jupyterlab
jupyter lab notebooks/parameters.ipynb
```

## Known issues

This initial port preserves the following behaviors so the results can be compared with the Julia implementation.
Rows marked **Fixed** have been corrected in the Python code since.

| Priority | Issue | What to do |
| --- | --- | --- |
| High | [The cooperation study](src/main_paper/cooperation_study.py#L96) appends five rows to the five bundled rows on the first default run. Both [coop_plots.py](src/main_paper/coop_plots.py#L61) and [coop_plots_makie.py](src/main_paper/coop_plots_makie.py#L38) then raise `IndexError` because they have only five norm labels. | Use a fresh study folder and point the plotting script at it. To plot the bundled data, skip the study and run the plotting script directly. |
| Medium | [The gradient plot](src/main_paper/grad_disc_alld_study.py#L110) labels the horizontal axis “Fraction of Disc” but plots `nAllD / popsize`, as in Julia. | Read the x-axis as the fraction of AllD. On this edge the fraction of Disc is `1 - x`. |
| Medium | [The error study](src/main_paper/error_study.py#L136) sets `fixedAAreputations` locally. The calculation still reads the global value `False`, as in Julia. The curves labelled “G FRSAs” therefore repeat the dynamic-reputation runs. | **Fixed.** `fixedAAreputations` is now declared `global` in [`plot_error_study()`](src/main_paper/error_study.py#L108), so the “G FRSAs” runs use fixed Good reputations. The corrected plots are in [Plots/example_error_study_fixed/](Plots/example_error_study_fixed/). |
| Medium | While one error is varied, [the error study](src/main_paper/error_study.py#L85) keeps some of the other errors at 0.01, as in Julia. The caption of Supplementary Figure 10 states that they are 0. | **Fixed.** The other two errors are now 0 in each sweep. See the plots above. |
| Medium | With a strength of selection (β) of 3 or more, the [stationary distribution solver](src/main_paper/utils.py#L52) can give wrong results without a warning. Under Stern-Judging with 4 AAs and β = 5 it gives a cooperation index of 0.67 instead of 0.04. | Keep β at 2 or below. The results there agree with a more accurate method (GTH elimination). The studies use 1.0. |
| Low | [Groups without players](src/main_paper/reputation_dynamics.py#L198) count as one Good player after downsampling. | Using zero instead changes the cooperation index by at most about 0.01. |
| Low | The strength of selection is [set to 1.0](src/main_paper/cooperation_study.py#L24) in every study. The paper does not give its value. | Mention the value when you report results. |
| Low | The cost of cooperation is written as 1 in the [fitness functions](src/main_paper/strategy_dynamics.py#L79), as in the paper, and is not a parameter. | Read `b` as the benefit-to-cost ratio. |

### Imitation probability in Julia and Mathematica

When agents can imitate AAs, the authors' Julia code and its [Python port](src/main_paper/strategy_dynamics.py#L167) divide the number of potential role models of a given strategy by `Z − A − 1`.

Equation (12) of the [paper](https://doi.org/10.3233/FAIA240869) and the [Mathematica notebook for Figures 3 and 4](https://github.com/alexandresilvapires/Artificial-Agents-Indirect-Reciprocity/blob/7a8bc6f5da0ddfc624f3fb4b6c9e6bef18c81b18/ir_dynamics_with_AAs.nb) use `Z − 1`. 

Here `Z` is the total population and `A` is the number of artificial agents.

Both denominators equal 99 in Figure 3 (`Z = 100`, `A = 0`). 

In Figure 4 (`A = 4`), the Julia formula gives 95 and the Mathematica formula gives 99. The [simplex study](src/main_paper/simplex_study.py) uses the Mathematica formula. It also follows the notebook in replacing indeterminate reputation counts after downsampling with zero. The Julia port replaces them with one.

### Follow-up paper issues

These come from the authors' code for the [follow-up paper](#follow-up-paper) and are also kept as they are.

| Priority | Issue | What to do |
| --- | --- | --- |
| High | [The error study plot](src/followup_paper/punishment_plotter.py#L509) labels its cooperation panels Iᴴᴴ (human-human) but plots Iᴴᴬ (human-AA). | Read these panels as Iᴴᴬ. The saved results contain both. |
| High | `AA_study` and `b_study` save their results under the same six file names in the same [default folder](src/followup_paper/punishment_stats.py#L57). The second study overwrites the first. | Change `foldername` before running another study. |
| Medium | [The gradient plot](src/followup_paper/punishment_plotter.py#L396) labels the horizontal axis “Fraction of Disc” but plots the fraction of AllD, as in the first paper. | Read the x-axis as the fraction of AllD. |
| Medium | [`run_all_plots`](src/followup_paper/punishment_plotter.py#L682) leaves the last two result sets out of the reputation plots. This is meant for All Good and All Bad, but in `AA_strat_study` it removes AllD and Disc. | Do not use the reputation plots of `AA_strat_study` to compare strategies. |
| Medium | [`intermediate_norms_study`](src/followup_paper/punishment_stats.py#L254) adds the errors twice to the fixed norms when only the human-AA norm varies. Its file names say `HAH=IS`, although that is the norm being varied. | Keep the double errors in mind when comparing with the other studies. |
| Medium | [`plot_grad`](src/followup_paper/punishment_plotter.py#L357) calculates the gradients again, even with `justGenPlots = True`. It uses the current parameters, not those of the saved results. | Keep the parameters the same as in the original run when redrawing `AA_study` or `AA_study_all_combinations`. |
| Medium | [`parameters.txt`](src/followup_paper/punishment_strategy.py#L345) is overwritten each time results are calculated within a study. After `AA_study` it only has the norms of All Bad. | Note the norms, strategies or τ values of the study yourself. The other parameters of `AA_study` are correct. |
| Low | [`strengthOfSelection`](src/followup_paper/punishment_stats.py#L53) is saved in `parameters.txt` but never used. The imitation probability always uses 1.0. | Changing it has no effect. |
| Low | [`coop_index`](src/followup_paper/punishment_strategy.py#L267) and similar functions use `imitAAs = True` by default, while the studies use `False`. | Pass `imitAAs` yourself when calling them directly. |
| Low | Under Shunning with many AA interactions, the reputation solver can end outside 0 to 1. The result is then [clipped](src/followup_paper/punishment_reputation.py#L139). This happened in 5 of 4851 tested states. | Be careful with single states there. |
| Low | Under Shunning with τ = 0.5 and almost no errors, the reputations when everyone is Disc depend on rounding. | This changes the cooperation index by at most about 0.001. |
| Low | [The simplex plots](src/followup_paper/punishment_plotter.py#L705) need results for every τ from 0 to 1 in steps of 0.1. Other values in `valsInteractionAA` stop the plotting with a `ValueError`. | Include these values, or pass `includeSimplex=False` to `run_all_plots`. |

## Numerical agreement with the published results

The table shows the largest absolute differences in cooperation index between the Python results in [Plots/](Plots/) and the [authors' bundled Julia results](https://github.com/alexandresilvapires/Artificial-Agents-Indirect-Reciprocity/tree/7a8bc6f5da0ddfc624f3fb4b6c9e6bef18c81b18/Plots), rounded for readability. 

The Julia comparisons in `check/check_points.py` and `check/check_coop_index.py` use a separate set of reference values generated with a direct solver.

| Study | All other results | Stern-Judging without artificial agents |
| --- | ---: | ---: |
| Cooperation (Figure 2) | 0.0002 | 0.0014 |
| Benefit `b` | 0.001 | **0.061** at `b = 2.25` |
| Errors | 0.0004 | **0.028** |

At `b = 2.25`, the authors' results give a cooperation index of **0.128** and the port gives **0.189**. Under Stern-Judging without AAs, the population rarely switches between low and high cooperation when `b` is between 2 and 3. Small rounding errors can then change how much weight the stationary distribution assigns to each regime. Treat the exact values in this range with caution.

The largest discrepancy in the error study also occurs under Stern-Judging without AAs, when varying the assignment error.

## Follow-up paper

“Artificial Agents Mitigate the Punishment Dilemma of Indirect Reciprocity” (AAMAS 2025), also by Alexandre Pires and Fernando P. Santos, gives every agent its own opinion of the others (private reputations). 

In the first paper everyone shares the same opinion.

```sh
python src/followup_paper/punishment_stats.py
```

The parameters are at the top of [punishment_stats.py](src/followup_paper/punishment_stats.py). 

Choose the study by uncommenting it at the bottom of the file. 

Results and figures are saved in `Plots/<foldername>/`. 

Set `justGenPlots = True` to redo the figures from saved results with the same parameters. 

The default study took about 12 minutes and made 338 PDFs.

| Study | What it varies |
| --- | --- |
| `AA_study` (default) | Fraction of interactions with AAs (τ) for each social norm |
| `b_study` | Benefit of cooperation for a fixed τ |
| `AA_strat_study` | τ for each AA strategy under one social norm |
| `b_AA_study` | Benefit of cooperation and τ together |
| `AA_study_all_combinations` | τ for combinations of human and AA norms |
| `error_study` | Execution and assessment errors |
| `intermediate_norms_study` | Norms between the four main ones |

- [punishment_reputation.py](src/followup_paper/punishment_reputation.py) calculates the reputations and the disagreement for a given mix of strategies.
- [punishment_strategy.py](src/followup_paper/punishment_strategy.py) calculates fitness, strategy transitions and the cooperation index.
- [punishment_plotter.py](src/followup_paper/punishment_plotter.py) makes the figures.
- [punishment_utils.py](src/followup_paper/punishment_utils.py) handles social norms, the stationary distribution and file input and output.

To check the port, run

```sh
python check/punishment_tests.py
python check/check_punishment.py
```

The first script is the port of the authors' tests. 
The second compares 2688 states and 140 averaged results with values from the authors' Julia model, where only the equation and eigenvector solvers were replaced ([punishment_reference.jl](check/punishment_reference.jl)). 
The largest differences are about `1e-16` for the states, `2e-8` for the cooperation index and average reputation, and `1e-6` for the average number of agents per strategy. 
The second script fails if a state differs by more than `1e-9`, an average by more than `1e-5`, or a value is `nan`. 

See [Follow-up paper issues](#follow-up-paper-issues) before interpreting the plots.

## Attribution

The code, notebook reference data and this README are adapted from the [Julia and Mathematica source and documentation by Alexandre Pires and Fernando P. Santos](https://zenodo.org/records/13311651), released under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The follow-up code is ported from the [authors' Julia code for the AAMAS 2025 paper](https://zenodo.org/records/14870999), released under the same license.

## License

This repository is licensed under [CC BY 4.0](LICENSE), the same license as the original code.
