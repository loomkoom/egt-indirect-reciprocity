import os

import punishment_utils as utils
from punishment_plotter import b_study_multiple_plot, b_study_plot, error_study_plot, intermediate_norms_plot, plot_grad, run_all_plots
from punishment_reputation import add_errors_sn
from punishment_strategy import vary_variable

# Space to run statistics.
# Define all the parameters below and in the end of the file choose the desired function to run

# errors
execError = 0.01
assessError = 0.01

# common social norms
snIS = add_errors_sn(utils.snIS_noerrors, execError, assessError)
snSJ = add_errors_sn(utils.snSJ_noerrors, execError, assessError)
snSH = add_errors_sn(utils.snSH_noerrors, execError, assessError)
snSS = add_errors_sn(utils.snSS_noerrors, execError, assessError)
snAG = utils.snAG
snAB = utils.snAB

# each tuple is a possible setup of SNs to be used in the population. Some functions override this depending on what they study
# snH_H_H, snH_AA_H, snH_H_AA, snAA_H_H, snAA_H_AA
snsIS = (snIS, snIS, snIS, snIS, snIS)
snsSJ = (snSJ, snSJ, snSJ, snSJ, snSJ)
snsSH = (snSH, snSH, snSH, snSH, snSH)
snsSS = (snSS, snSS, snSS, snSS, snSS)
snsAG = (snAG, snAG, snAG, snAG, snAG)
snsAB = (snAB, snAB, snAB, snAB, snAB)

# norm studies for AAs
norms = [snsIS, snsSJ, snsSH, snsSS, snsAG, snsAB]
norm_names = ["Image Score", "Stern-Judging", "Shunning", "Simple Standing", "All Good", "All Bad"]

# strategy study for AAs
sn_all_same = (snSH, snSH, snSH, snSH, snSH)
stratsAA = [utils.STRAT_ALLC, utils.STRAT_ALLD, utils.STRAT_DISC]
strat_names = ["ALLC", "ALLD", "DISC"]

valsInteractionAA = [i / 50 for i in range(51)]

# AA strategy
stratAA = utils.STRAT_DISC          # the strategy used by the AA: utils.STRAT_DISC, utils.STRAT_ALLC or utils.STRAT_ALLD

imitAAs = False                     # if True, humans can imitate the AA's strategy

popsize = 100
b = 3.0                             # c = 1 always. Some functions override this, such as b_study

mutChance = 1.0 / popsize
gossipRounds = 0                    # frequency of gossip based on "A mechanistic model of gossip, reputations, and cooperation". All experiments are run with the value of 0
strengthOfSelection = 1.0

justGenPlots = False                # if True, instead of generating data and plotting it, it just accesses the folder to generate the plots

foldername = "test"                 # change folder name for each experiment
plotpath = os.path.join("Plots", foldername)


# Premade functions for studies below

# study behaviour with varying levels of AAs and a fixed b/c
def AA_study(filenames: list):
    for norm_i in range(len(norms)):
        if not justGenPlots:
            vary_variable([norms[norm_i], 0.0, stratAA, popsize, execError, assessError, b, mutChance, gossipRounds, strengthOfSelection, imitAAs], "interactionsAA", 1, valsInteractionAA, filenames[norm_i], foldername)

    plot_grad(stratAA, norms, [0, 0.05, 0.1, 0.15, 0.2], popsize, execError, b, gossipRounds, mutChance, imitAAs, plotpath, filenames)

    run_all_plots(plotpath, filenames, filenames, "Social Norm")


# study how b/c changes cooperation for a fixed level of AAs
def b_study(interactAA: float = 0.0, filenames: list = norm_names):
    bs = [1 + i / 5 for i in range(36)]
    for norm_i in range(len(norms)):
        if not justGenPlots:
            vary_variable([norms[norm_i], interactAA, stratAA, popsize, execError, assessError, b, mutChance, gossipRounds, strengthOfSelection, imitAAs], "b", 6, bs, filenames[norm_i], foldername)

    b_study_plot(plotpath, filenames, "Social Norm")


# study populations containing only a fixed social norm and varying the strategy of the AA
def AA_strat_study(filenames: list):
    for strat_i in range(len(stratsAA)):
        if not justGenPlots:
            vary_variable([sn_all_same, 0.0, stratsAA[strat_i], popsize, execError, assessError, b, mutChance, gossipRounds, strengthOfSelection, imitAAs], "interactionsAA", 1, valsInteractionAA, filenames[strat_i], foldername)

    run_all_plots(plotpath, filenames, filenames, "AA Strategy")


# study populations containing only a fixed social norm and vary b/c and the amount of AAs
def b_AA_study(simplifiedAAjudgement: bool = False):
    norms_to_try = [snIS, snSJ, snSH, snSS]
    norm_tags = ["IS", "SJ", "SH", "SS"]

    bs = [1 + i / 5 for i in range(36)]
    AAs = [i / 10 for i in range(6)]

    totalfilenames = []

    for i in range(len(norms_to_try)):
        sn_all_equal = (norms_to_try[i],) * 5

        if simplifiedAAjudgement:
            sn_all_equal = (norms_to_try[i], snIS, norms_to_try[i], norms_to_try[i], norms_to_try[i])

        f_names = []
        for AA in AAs:
            name = norm_tags[i] + "_" + str(AA)
            if not justGenPlots:
                vary_variable([sn_all_equal, AA, stratAA, popsize, execError, assessError, b, mutChance, gossipRounds, strengthOfSelection, imitAAs], "b", 6, bs, name, foldername)
            f_names.append(name)
        totalfilenames.append(f_names)

    b_study_multiple_plot(plotpath, totalfilenames, "τ", norm_tags, AAs)


# study behaviour with varying levels of AAs for all combinations of second order norms in the paper
# where nH_H_H = snH_H_AA, snAA_H_H = snAA_H_AA
def AA_study_all_combinations(filenames: list, only_equal_norms: bool = False):
    all_norms = [snIS, snSJ, snSH, snSS, snAG, snAB]
    norm_tags = ["IS", "SJ", "SH", "SS", "AG", "AB"]

    for AAstratToUse in range(len(stratsAA)):
        # for each strategy for the AA
        # we test all equal norms, plus all equal norms except H-A being IS
        # plus all social norms except A-H being all other norms
        # and all social norms except A-H being all other and H-A being IS
        # naming convention is _AASTRAT_H-A=NORM_A-H=NORM
        if not only_equal_norms:
            iteration_counter = 0
            total_iterations = len(norms) * 2
            for norm_a_h in range(len(norms)):
                for text_norm_h_a in ["H-H", "IS"]:  # "H-H" = use whatever norm_h_h is, and "IS" = use IS
                    # folders always show the 6 human norms changing

                    # change folder name for each experiment
                    foldername = "_" + strat_names[AAstratToUse] + "_H-A=" + text_norm_h_a + "_A-H=" + norm_tags[norm_a_h]
                    plotpath = os.path.join("Plots", foldername)

                    # counter for info
                    iteration_counter += 1
                    progress_percentage = iteration_counter / total_iterations * 100
                    print(f"Currently on: {foldername} Progress: {progress_percentage}%")

                    norms_to_use = []
                    # snH_H_H, snH_AA_H, snH_H_AA, snAA_H_H, snAA_H_AA
                    for snH_H in all_norms:
                        snH_AA = snH_H if text_norm_h_a == "H-H" else snIS
                        snAA_H = all_norms[norm_a_h]
                        norms_to_use.append((snH_H, snH_AA, snH_H, snAA_H, snAA_H))

                    for norm_i in range(len(norms_to_use)):
                        if not justGenPlots:
                            vary_variable([norms_to_use[norm_i], 0.0, stratsAA[AAstratToUse], popsize, execError, assessError, b, mutChance, gossipRounds, strengthOfSelection, imitAAs], "interactionsAA", 1, valsInteractionAA, filenames[norm_i], foldername)

                    plot_grad(stratsAA[AAstratToUse], norms_to_use, [0, 0.05, 0.1, 0.15, 0.2], popsize, execError, b, gossipRounds, mutChance, imitAAs, plotpath, filenames)
                    run_all_plots(plotpath, filenames, filenames, "Social Norm")

        # combine the all equal norms in the same place
        # change folder name for each experiment
        for useHA_IS in [False, True]:  # run all equal twice, once with sn_H_A = IS
            if useHA_IS and only_equal_norms:
                continue
            add_on = "_H-A=IS" if useHA_IS else ""
            foldername = "_" + strat_names[AAstratToUse] + "_allequal" + add_on
            plotpath = os.path.join("Plots", foldername)

            norms_to_use = []
            # snH_H_H, snH_AA_H, snH_H_AA, snAA_H_H, snAA_H_AA
            for n in all_norms:
                ha_norm = snIS if useHA_IS else n
                norms_to_use.append((n, ha_norm, n, n, n))

            for norm_i in range(len(norms_to_use)):
                if not justGenPlots:
                    vary_variable([norms_to_use[norm_i], 0.0, stratsAA[AAstratToUse], popsize, execError, assessError, b, mutChance, gossipRounds, strengthOfSelection, imitAAs], "interactionsAA", 1, valsInteractionAA, filenames[norm_i], foldername)

            plot_grad(stratsAA[AAstratToUse], norms_to_use, [0, 0.05, 0.1, 0.15, 0.2], popsize, execError, b, gossipRounds, mutChance, imitAAs, plotpath, filenames)
            run_all_plots(plotpath, filenames, filenames, "Social Norm")


# study how errors influence cooperation and disagreement
def error_study(filenames: list = norm_names, HA_IS: bool = False):
    # for each norm, we make two plots: one varying the exec and another the assessment error
    # each plot has a line for a varying level of tau

    error_values = utils.generate_log_spaced_values(0.0, 0.5, 40)
    taus_to_test = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    allnorms = [utils.snIS_noerrors, utils.snSJ_noerrors, utils.snSH_noerrors, utils.snSS_noerrors]
    norm_tags = ["IS", "SJ", "SH", "SS"]

    all_filenames = []  # keep all the final filenames in a structure like [[[IS_exec],[IS_assess]], [[.._exec],[.._assess]]]

    for norm_i in range(len(allnorms)):
        general_filenames = [filenames[norm_i] + "_" + str(tau) for tau in taus_to_test]

        ha_norm = utils.snIS_noerrors if HA_IS else allnorms[norm_i]
        # snH_H_H, snH_AA_H, snH_H_AA, snAA_H_H, snAA_H_AA
        totalnorm = (allnorms[norm_i], ha_norm, allnorms[norm_i], allnorms[norm_i], allnorms[norm_i])

        print("Current norm: " + filenames[norm_i])
        exec_filenames = [filename + "_exec" for filename in general_filenames]
        assess_filenames = [filename + "_assess" for filename in general_filenames]

        for tau_i in range(len(taus_to_test)):
            if not justGenPlots:
                # first test exec errors
                vary_variable([totalnorm, taus_to_test[tau_i], stratAA, popsize, 0.0, 0.0, b, mutChance, gossipRounds, strengthOfSelection, imitAAs], "execError", 4, error_values, exec_filenames[tau_i], foldername, True)

                # then test assessment errors
                vary_variable([totalnorm, taus_to_test[tau_i], stratAA, popsize, 0.0, 0.0, b, mutChance, gossipRounds, strengthOfSelection, imitAAs], "assessError", 5, error_values, assess_filenames[tau_i], foldername, True)

        all_filenames.append([exec_filenames, assess_filenames])

    # make a plot for each norm
    error_study_plot(plotpath, taus_to_test, error_values, all_filenames, norm_tags, "τ")


# study cooperation and disagreement when interpolating between social norms
def intermediate_norms_study():
    # make a list of norms where we interpolate between (1, 0, a1, a2), a1, a2 in [0, 1]
    # a1 changes first, like Iterators.product in julia
    intermediate_norms = [(1.0, 0.0, i / 10, j / 10) for j in range(11) for i in range(11)]
    taus_to_test = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    bcs_to_test = [3.0, 5.0]

    allnorms = [snIS, snSJ, snSH, snSS]
    allnorms_names = ["IS", "SJ", "SH", "SS"]

    simplify_plot = False  # if True, simplifies the plot to remove numbers and expand norm names

    # run once for all-equal, then run 4 times varying only H-A-H
    for tau in taus_to_test:
        for bc in bcs_to_test:
            print(f"----running tau={tau}_bc={bc}")

            # run when all norms are the same
            all_sets_of_norms = [(n, n, n, n, n) for n in intermediate_norms]

            fname = f"intermediatenorms_tau={tau}_bc={bc}"
            if not justGenPlots:
                vary_variable([snsIS, tau, stratAA, popsize, execError, assessError, bc, mutChance, gossipRounds, strengthOfSelection, imitAAs], "sns", 0, all_sets_of_norms, fname, foldername, True)

            intermediate_norms_plot(plotpath, fname, "H-H = A-H = H-A = (1, 0, α¹, α²)", fname, all_sets_of_norms, simplify_plot)
            print("allequal done")

            if tau > 0.0:
                # 4 times using each norm and only varying H-A-H
                for n in range(len(allnorms)):
                    # snH_H_H, snH_AA_H, snH_H_AA, snAA_H_H, snAA_H_AA
                    # allnorms already has the errors and vary_variable adds them again, same as in the julia code
                    all_sets_of_norms = [(allnorms[n], norm, allnorms[n], allnorms[n], allnorms[n]) for norm in intermediate_norms]

                    fname = f"intermediatenorms_tau={tau}_bc={bc}_HAH=IS_OTHERS={allnorms_names[n]}"
                    if not justGenPlots:
                        vary_variable([snsIS, tau, stratAA, popsize, execError, assessError, bc, mutChance, gossipRounds, strengthOfSelection, imitAAs], "sns", 0, all_sets_of_norms, fname, foldername, True)

                    intermediate_norms_plot(plotpath, fname, "H-H = A-H = " + allnorms_names[n] + ", H-A = (1, 0, α¹, α²)", fname, all_sets_of_norms, simplify_plot)
                    print(allnorms_names[n] + " done")


# Leave the desired function uncommented

if __name__ == "__main__":
    # b_study(0.3)
    AA_study(norm_names)
    # AA_strat_study(strat_names)
    # b_AA_study(True)
    # AA_study_all_combinations(norm_names)
    # error_study(norm_names, False)
    # intermediate_norms_study()
