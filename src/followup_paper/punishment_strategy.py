from functools import lru_cache
from math import exp

import numpy as np
from scipy.sparse import lil_matrix

import punishment_utils as utils
from punishment_reputation import add_errors_sn, agreement_and_disagreement, avg_rep


# AA chance of coop based on its strategy
def AA_coop(stratAA: int, reputationToJudge: float) -> float:
    if stratAA == utils.STRAT_ALLC:
        return 1.0
    elif stratAA == utils.STRAT_ALLD:
        return 0.0
    else:  # disc
        return reputationToJudge


# average donations of each strategy

def allc_donates(execError: float) -> float:
    return 1.0 - execError


def alld_donates() -> float:
    return 0.0


def disc_donates_only_human(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    rAllC_H, rAllD_H, rDisc_H, _, _, _, _ = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    r = fAllC * rAllC_H + fAllD * rAllD_H + fDisc * rDisc_H  # disc donates when it interacts with a good human
    return (1.0 - execError) * r


def disc_donates_only_AA(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    _, _, _, _, _, _, rAA_H = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    return (1.0 - execError) * rAA_H  # disc donates when it interacts with a good robot


def disc_donates(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    # disc donates when it interacts with a good human or with a good robot
    return ((1.0 - interactionsAA) * disc_donates_only_human(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds)
            + interactionsAA * disc_donates_only_AA(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds))


def AA_donates(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    _, _, _, rAllC_AA, rAllD_AA, rDisc_AA, _ = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    if stratAA == utils.STRAT_ALLC:
        return allc_donates(execError)
    elif stratAA == utils.STRAT_ALLD:
        return alld_donates()
    else:  # disc
        r = fAllC * rAllC_AA + fAllD * rAllD_AA + fDisc * rDisc_AA

        return (1.0 - execError) * r


# average receivings of each strategy

def human_receives(rep_H: float, rep_AA: float, fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float) -> float:
    # a human receives a donation if there are no errors, and:
    #   it interacts with a human and gets donated to by all AllC + all discs that consider it good
    #   it interacts with an AA and gets donated to depending on the strategy of the AA:
    #       AllC = always, AllD = never, Disc depends on what the AA thinks of it (rep_AA)
    return (1.0 - execError) * ((1.0 - interactionsAA) * (fAllC + fDisc * rep_H) + interactionsAA * AA_coop(stratAA, rep_AA))


def allc_receives(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    rAllC_H, _, _, rAllC_AA, _, _, _ = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    return human_receives(rAllC_H, rAllC_AA, fAllC, fAllD, fDisc, interactionsAA, stratAA, execError)


def alld_receives(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    _, rAllD_H, _, _, rAllD_AA, _, _ = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    return human_receives(rAllD_H, rAllD_AA, fAllC, fAllD, fDisc, interactionsAA, stratAA, execError)


def disc_receives(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    _, _, rDisc_H, _, _, rDisc_AA, _ = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    return human_receives(rDisc_H, rDisc_AA, fAllC, fAllD, fDisc, interactionsAA, stratAA, execError)


def AA_receives(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    _, _, _, _, _, _, rAA_H = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    return (1.0 - execError) * (fAllC + fDisc * rAA_H)


# average fitness functions, where c = 1
# these are slightly different from the original paper due to the lack of payoff received from execution errors

def fit_allc(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, b: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    return b * allc_receives(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds) - 1.0 * allc_donates(execError)


def fit_alld(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, b: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    return b * alld_receives(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds) - 1.0 * alld_donates()


def fit_disc(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, b: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    return (b * disc_receives(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds)
            - 1.0 * disc_donates(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds))


def fit_AA(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, execError: float, b: float, sns: tuple, popsize: int, gossipRounds: int) -> float:
    return (b * AA_receives(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds)
            - 1.0 * AA_donates(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds))


# fermi update function, receives fitness of imitator and role model, and strength of selection and returns prob of imitating
def p_imit(fImitator: float, fRoleModel: float, sos: float = 1.0) -> float:
    return (1 + exp(-sos * (fRoleModel - fImitator))) ** -1


def damp_AA(strategyToAdopt: int, stratAA: int, interactionsAA: float) -> float:
    if strategyToAdopt == stratAA:
        return interactionsAA
    else:
        return 0.0


# calculates all the fitness of the given state
def all_fitness(n_allC: int, n_allD: int, sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, gossipRounds: int) -> tuple:
    fAllC, fAllD, fDisc = n_allC / popsize, n_allD / popsize, (popsize - n_allC - n_allD) / popsize

    f_allc = fit_allc(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, b, sns, popsize, gossipRounds)
    f_alld = fit_alld(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, b, sns, popsize, gossipRounds)
    f_disc = fit_disc(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, b, sns, popsize, gossipRounds)
    f_AA = fit_AA(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, b, sns, popsize, gossipRounds)
    return (f_allc, f_alld, f_disc, f_AA)


@lru_cache(maxsize=None)
def transition_prob(fit_imitator: float, n_imitator: int, fit_newstrat: float, n_newstrat: int, stratImit: int, fitn_AA: float, mutChance: float, popsize: int, interactionsAA: float, stratAA: int, imitAAs: bool) -> float:
    if imitAAs:
        return ((1 - mutChance) * (n_imitator / popsize) * ((1 - interactionsAA) * (n_newstrat / (popsize - 1)) * p_imit(fit_imitator, fit_newstrat)
                                                            + damp_AA(stratImit, stratAA, interactionsAA) * p_imit(fit_imitator, fitn_AA))
                + mutChance * n_imitator / (2 * popsize))
    else:
        return ((1 - mutChance) * (n_imitator / popsize) * (n_newstrat / (popsize - 1)) * p_imit(fit_imitator, fit_newstrat)
                + mutChance * n_imitator / (2 * popsize))


def grad_disc_alld(n_allC: int, n_allD: int, sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, gossipRounds: int, mutChance: float, imitAAs: bool) -> float:
    n_disc = popsize - n_allC - n_allD
    _, f_alld, f_disc, f_AA = all_fitness(n_allC, n_allD, sns, interactionsAA, stratAA, popsize, execError, b, gossipRounds)

    return (transition_prob(f_alld, n_allD, f_disc, n_disc, utils.STRAT_DISC, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
            - transition_prob(f_disc, n_disc, f_alld, n_allD, utils.STRAT_ALLD, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs))


@lru_cache(maxsize=None)
def get_states_strat(popsize: int) -> list:
    return [(nAllC, nAllD, popsize - nAllC - nAllD) for nAllC in range(popsize + 1) for nAllD in range(popsize - nAllC + 1)]


@lru_cache(maxsize=None)
def stationary_dist_strategy(sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool) -> np.ndarray:
    states = get_states_strat(popsize)
    lookup = utils.create_lookup_table(states)

    transition_matrix = lil_matrix((len(states), len(states)))

    for i in range(popsize + 1):
        for j in range(popsize - i + 1):
            k = popsize - j - i
            t1, t2, t3, t4, t5, t6 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

            currentPos = utils.pos_of_state(lookup, (i, j, k))

            f_allc, f_alld, f_disc, f_AA = all_fitness(i, j, sns, interactionsAA, stratAA, popsize, execError, b, gossipRounds)

            if i < popsize and j > 0:
                t1 = transition_prob(f_alld, j, f_allc, i, utils.STRAT_ALLC, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i + 1, j - 1, k))] = t1
            if i < popsize and k > 0:
                t2 = transition_prob(f_disc, k, f_allc, i, utils.STRAT_ALLC, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i + 1, j, k - 1))] = t2
            if i > 0 and j < popsize:
                t3 = transition_prob(f_allc, i, f_alld, j, utils.STRAT_ALLD, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i - 1, j + 1, k))] = t3
            if i > 0 and k < popsize:
                t4 = transition_prob(f_allc, i, f_disc, k, utils.STRAT_DISC, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i - 1, j, k + 1))] = t4
            if k > 0 and j < popsize:
                t5 = transition_prob(f_disc, k, f_alld, j, utils.STRAT_ALLD, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j + 1, k - 1))] = t5
            if j > 0 and k < popsize:
                t6 = transition_prob(f_alld, j, f_disc, k, utils.STRAT_DISC, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j - 1, k + 1))] = t6
            transition_matrix[currentPos, currentPos] = 1 - t1 - t2 - t3 - t4 - t5 - t6

    return utils.get_transition_matrix_statdist(transition_matrix)


def stat_dist_at_point_strat(n_allC: int, n_allD: int, sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool) -> float:
    states = get_states_strat(popsize)

    if (n_allC, n_allD, popsize - n_allC - n_allD) not in states:
        return 0

    stat_dist = stationary_dist_strategy(sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
    pos = utils.find_pos_of_state(states, (n_allC, n_allD, popsize - n_allC - n_allD))

    return stat_dist[pos]


# for a given state, calculates the gradient of selection at that state
def gradient_of_selection_at_state(allC: int, allD: int, disc: int, sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool) -> tuple:
    f_allc, f_alld, f_disc, f_AA = all_fitness(allC, allD, sns, interactionsAA, stratAA, popsize, execError, b, gossipRounds)

    # X_to_Y = prob that an X becomes a Y
    allD_to_allC = transition_prob(f_alld, allD, f_allc, allC, utils.STRAT_ALLC, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
    disc_to_allC = transition_prob(f_disc, disc, f_allc, allC, utils.STRAT_ALLC, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
    allC_to_allD = transition_prob(f_allc, allC, f_alld, allD, utils.STRAT_ALLD, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
    disc_to_allD = transition_prob(f_disc, disc, f_alld, allD, utils.STRAT_ALLD, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
    allC_to_disc = transition_prob(f_allc, allC, f_disc, disc, utils.STRAT_DISC, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)
    allD_to_disc = transition_prob(f_alld, allD, f_disc, disc, utils.STRAT_DISC, f_AA, mutChance, popsize, interactionsAA, stratAA, imitAAs)

    # allC = prob(+AllC) - prob(-AllC)
    grad_allC = (allD_to_allC + disc_to_allC) - (allC_to_allD + allC_to_disc)
    grad_allD = (allC_to_allD + disc_to_allD) - (allD_to_allC + allD_to_disc)
    grad_disc = (allC_to_disc + allD_to_disc) - (disc_to_allC + disc_to_allD)

    return (grad_allC, grad_allD, grad_disc)


# returns the gradient of selection at each state
def gradient_of_selection(sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool) -> list:
    states = get_states_strat(popsize)
    all_grads = []
    for state in states:
        grad = gradient_of_selection_at_state(state[0], state[1], state[2], sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
        all_grads.append(grad)
    return all_grads


# at each state, we return 5 cooperation indexes:
# coop_X_Y is the cooperation between X and Y; coop_H is the cooperation of humans with both humans and AAs; coop_All is the total cooperation index of the system
def coop_at_state(allC: int, allD: int, disc: int, sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool) -> tuple:
    fAllC, fAllD, fDisc = allC / popsize, allD / popsize, disc / popsize

    aaDonates = AA_donates(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds)
    allcDonates = allc_donates(execError)
    alldDonates = alld_donates()
    discDonatesH = disc_donates_only_human(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds)
    discDonatesAA = disc_donates_only_AA(fAllC, fAllD, fDisc, interactionsAA, stratAA, execError, sns, popsize, gossipRounds)

    coop_H_H = allcDonates * fAllC + alldDonates * fAllD + discDonatesH * fDisc
    coop_H_AA = allcDonates * fAllC + alldDonates * fAllD + discDonatesAA * fDisc
    coop_AA_H = aaDonates
    coop_H = coop_H_H * (1 - interactionsAA) + coop_H_AA * interactionsAA
    coop_All = coop_H * (1 - interactionsAA) + coop_AA_H * interactionsAA

    return (coop_H_H, coop_H_AA, coop_AA_H, coop_H, coop_All)


# returns the 5 cooperation indexes averaged by statDist, plus all the cooperation indexes at each state
def coop_index(sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool = True) -> tuple:
    states = get_states_strat(popsize)
    coop_indexes = np.zeros(5)
    all_coop_index = []

    for state in states:
        stationaryDist = stat_dist_at_point_strat(state[0], state[1], sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
        coopIndex = coop_at_state(state[0], state[1], state[2], sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
        all_coop_index.append(coopIndex)
        coop_indexes += stationaryDist * np.array(coopIndex)
    return (coop_indexes, all_coop_index)


# returns the 7 resulting reputations averaged by statDist, plus all the reputations at each state
def avg_reputations(sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool = True) -> tuple:
    states = get_states_strat(popsize)
    avg_r = np.zeros(7)
    all_r = []

    for state in states:
        stationaryDist = stat_dist_at_point_strat(state[0], state[1], sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
        rep = avg_rep(state[0] / popsize, state[1] / popsize, state[2] / popsize, interactionsAA, stratAA, sns, popsize, gossipRounds)
        all_r.append(rep)
        avg_r += stationaryDist * np.array(rep)
    return (avg_r, all_r)


# returns the 4 agreement and disagreements averaged by statDist, plus all the agreement and disagreements at each state
def avg_agreement(sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool) -> tuple:
    states = get_states_strat(popsize)
    avg_ag = np.zeros(4)
    all_ag = []

    for state in states:
        stationaryDist = stat_dist_at_point_strat(state[0], state[1], sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
        ag = agreement_and_disagreement(state[0] / popsize, state[1] / popsize, state[2] / popsize, interactionsAA, stratAA, sns, popsize, gossipRounds)
        all_ag.append(ag)
        avg_ag += stationaryDist * np.array(ag)
    return (avg_ag, all_ag)


# returns the average state of the system
def avg_state(sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool = True) -> tuple:
    states = get_states_strat(popsize)
    avg_s = np.zeros(3)

    for state in states:
        stationaryDist = stat_dist_at_point_strat(state[0], state[1], sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
        avg_s += stationaryDist * np.array(state)
    return tuple(avg_s.tolist())


# returns all possible data from the model: coopIndex, reputations, statDist, avgState, agreement, gradOfSel
def get_all_data(sns: tuple, interactionsAA: float, stratAA: int, popsize: int, execError: float, b: float, mutChance: float, gossipRounds: int, imitAAs: bool = True) -> tuple:
    coop = coop_index(sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
    rep = avg_reputations(sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
    statDist = stationary_dist_strategy(sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
    avgState = avg_state(sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
    agreement = avg_agreement(sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
    grad = gradient_of_selection(sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs)
    return (coop, rep, statDist, avgState, agreement, grad)


# same as Memoization.empty_all_caches!() in julia
def empty_all_caches():
    utils.clear_memoization_list([avg_rep, transition_prob, get_states_strat, stationary_dist_strategy])


# --------------------------
# Run results
# --------------------------

# given a foldername, a list of parameters, and the parameter to vary within a given interval, calculates all data and stores it
def vary_variable(params: list, parameterVaried: str, indexParamToVary: int, rangeOfValues: list, tag: str, foldername: str = "", addErrorToNorm: bool = False):
    folder_path = utils.make_plot_folder(foldername)

    sns, interactionsAA, stratAA, popsize, execError, assessError, b, mutChance, gossipRounds, strengthOfSelection, imitAAs = params

    utils.write_parameters(folder_path, sns, interactionsAA, stratAA, popsize, execError, assessError, b, mutChance, gossipRounds, strengthOfSelection, parameterVaried, rangeOfValues, imitAAs)

    # create a list with all results
    allResults = []

    for value in rangeOfValues:
        # change our parameter according to the range provided
        params[indexParamToVary] = value
        sns, interactionsAA, stratAA, popsize, execError, assessError, b, mutChance, gossipRounds, _, _ = params
        if addErrorToNorm:
            sns = tuple(add_errors_sn(norm, execError, assessError) for norm in sns)

        allResults.append(get_all_data(sns, interactionsAA, stratAA, popsize, execError, b, mutChance, gossipRounds, imitAAs))

        empty_all_caches()

    print("Simulation done! Saving results.")
    utils.write_all_results(folder_path, tag, allResults)

    print("Results saved.")
