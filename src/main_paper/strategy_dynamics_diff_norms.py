from functools import lru_cache

import numpy as np
from scipy.sparse import lil_matrix

import utils

# Copy of strategy_dynamics.py, where the AAs are judged by a different social norm than the humans

# CHANGED: get_average_rep_state and get_average_rep_state_aux now come from reputation_dynamics_two_norms instead of reputation_dynamics
from reputation_dynamics import coop_SG, coop_SB
from reputation_dynamics_diff_norms import get_average_rep_state, get_average_rep_state_aux


# chance that a player of each strategy receives a donation
def all_c_receives(n_allC: int, g_allC: float, n_allD: int, g_allD: float, g_disc: float, errorAssess: float, errorExecut: float, popsize: int) -> float:
    return (g_allC / n_allC) * (
        ((n_allC - 1) / (popsize - 1)) * coop_SG(utils.allC, errorAssess, errorExecut) +
        (n_allD / (popsize - 1)) * coop_SG(utils.allD, errorAssess, errorExecut) +
        ((popsize - n_allC - n_allD) / (popsize - 1)) * coop_SG(utils.disc, errorAssess, errorExecut)
    ) + ((n_allC - g_allC) / n_allC) * (
        ((n_allC - 1) / (popsize - 1)) * coop_SB(utils.allC, errorAssess, errorExecut) +
        (n_allD / (popsize - 1)) * coop_SB(utils.allD, errorAssess, errorExecut) +
        ((popsize - n_allC - n_allD) / (popsize - 1)) * coop_SB(utils.disc, errorAssess, errorExecut)
    )


def all_d_receives(n_allC: int, g_allC: float, n_allD: int, g_allD: float, g_disc: float, errorAssess: float, errorExecut: float, popsize: int) -> float:
    return (g_allD / n_allD) * (
        (n_allC / (popsize - 1)) * coop_SG(utils.allC, errorAssess, errorExecut) +
        ((n_allD - 1) / (popsize - 1)) * coop_SG(utils.allD, errorAssess, errorExecut) +
        ((popsize - n_allC - n_allD) / (popsize - 1)) * coop_SG(utils.disc, errorAssess, errorExecut)
    ) + ((n_allD - g_allD) / n_allD) * (
        (n_allC / (popsize - 1)) * coop_SB(utils.allC, errorAssess, errorExecut) +
        ((n_allD - 1) / (popsize - 1)) * coop_SB(utils.allD, errorAssess, errorExecut) +
        ((popsize - n_allC - n_allD) / (popsize - 1)) * coop_SB(utils.disc, errorAssess, errorExecut)
    )


def disc_receives(n_allC: int, g_allC: float, n_allD: int, g_allD: float, g_disc: float, errorAssess: float, errorExecut: float, popsize: int) -> float:
    return (g_disc / (popsize - n_allC - n_allD)) * (
        (n_allC / (popsize - 1)) * coop_SG(utils.allC, errorAssess, errorExecut) +
        (n_allD / (popsize - 1)) * coop_SG(utils.allD, errorAssess, errorExecut) +
        ((popsize - n_allC - n_allD - 1) / (popsize - 1)) * coop_SG(utils.disc, errorAssess, errorExecut)
    ) + ((popsize - n_allC - n_allD - g_disc) / (popsize - n_allC - n_allD)) * (
        (n_allC / (popsize - 1)) * coop_SB(utils.allC, errorAssess, errorExecut) +
        (n_allD / (popsize - 1)) * coop_SB(utils.allD, errorAssess, errorExecut) +
        ((popsize - n_allC - n_allD - 1) / (popsize - 1)) * coop_SB(utils.disc, errorAssess, errorExecut)
    )


# chance that a player of each strategy donates
def all_c_donates(n_allC: int, g_allC: float, n_allD: int, g_allD: float, g_disc: float, errorAssess: float, errorExecut: float, popsize: int) -> float:
    return (g_allC / n_allC) * (
        (g_allC + g_allD + g_disc - 1) / (popsize - 1) * coop_SG(utils.allC, errorAssess, errorExecut) +
        (popsize - g_allC - g_allD - g_disc) / (popsize - 1) * coop_SB(utils.allC, errorAssess, errorExecut)
    ) + ((n_allC - g_allC) / n_allC) * (
        (g_allC + g_allD + g_disc) / (popsize - 1) * coop_SG(utils.allC, errorAssess, errorExecut) +
        (popsize - g_allC - g_allD - g_disc - 1) / (popsize - 1) * coop_SB(utils.allC, errorAssess, errorExecut)
    )


def all_d_donates(n_allC: int, g_allC: float, n_allD: int, g_allD: float, g_disc: float, errorAssess: float, errorExecut: float, popsize: int) -> float:
    return (g_allD / n_allD) * (
        (g_allC + g_allD + g_disc - 1) / (popsize - 1) * coop_SG(utils.allD, errorAssess, errorExecut) +
        (popsize - g_allC - g_allD - g_disc) / (popsize - 1) * coop_SB(utils.allD, errorAssess, errorExecut)
    ) + ((n_allD - g_allD) / n_allD) * (
        (g_allC + g_allD + g_disc) / (popsize - 1) * coop_SG(utils.allD, errorAssess, errorExecut) +
        (popsize - g_allC - g_allD - g_disc - 1) / (popsize - 1) * coop_SB(utils.allD, errorAssess, errorExecut)
    )


def disc_donates(n_allC: int, g_allC: float, n_allD: int, g_allD: float, g_disc: float, errorAssess: float, errorExecut: float, popsize: int) -> float:
    return (g_disc / (popsize - n_allC - n_allD)) * (
        (g_allC + g_allD + g_disc - 1) / (popsize - 1) * coop_SG(utils.disc, errorAssess, errorExecut) +
        (popsize - g_allC - g_allD - g_disc) / (popsize - 1) * coop_SB(utils.disc, errorAssess, errorExecut)
    ) + ((popsize - n_allC - n_allD - g_disc) / (popsize - n_allC - n_allD)) * (
        (g_allC + g_allD + g_disc) / (popsize - 1) * coop_SG(utils.disc, errorAssess, errorExecut) +
        (popsize - g_allC - g_allD - g_disc - 1) / (popsize - 1) * coop_SB(utils.disc, errorAssess, errorExecut)
    )


# fitness = benefit * chance to receive - cost (always 1) * chance to donate
def fit_all_c(n_allC: int, g_allC: float, n_allD: int, g_allD: float, g_disc: float, errorAssess: float, errorExecut: float, popsize: int, b: float) -> float:
    if n_allC == 0:
        return 0
    return (b * all_c_receives(n_allC, g_allC, n_allD, g_allD, g_disc, errorAssess, errorExecut, popsize) -
            1.0 * all_c_donates(n_allC, g_allC, n_allD, g_allD, g_disc, errorAssess, errorExecut, popsize))


def fit_all_d(n_allC: int, g_allC: float, n_allD: int, g_allD: float, g_disc: float, errorAssess: float, errorExecut: float, popsize: int, b: float) -> float:
    if n_allD == 0:
        return 0
    return (b * all_d_receives(n_allC, g_allC, n_allD, g_allD, g_disc, errorAssess, errorExecut, popsize) -
            1.0 * all_d_donates(n_allC, g_allC, n_allD, g_allD, g_disc, errorAssess, errorExecut, popsize))


def fit_disc(n_allC: int, g_allC: float, n_allD: int, g_allD: float, g_disc: float, errorAssess: float, errorExecut: float, popsize: int, b: float) -> float:
    if popsize - n_allC - n_allD == 0:
        return 0
    return (b * disc_receives(n_allC, g_allC, n_allD, g_allD, g_disc, errorAssess, errorExecut, popsize) -
            1.0 * disc_donates(n_allC, g_allC, n_allD, g_allD, g_disc, errorAssess, errorExecut, popsize))


@lru_cache(maxsize=None)
def avg_fitness_all_c(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, b: float) -> float:
    state = get_average_rep_state(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample)
    result = fit_all_c(n_allC, state[0], n_allD, state[1], state[2], errorAssess, errorExecut, popsize, b)
    return result


@lru_cache(maxsize=None)
def avg_fitness_all_d(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, b: float) -> float:
    state = get_average_rep_state(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample)
    result = fit_all_d(n_allC, state[0], n_allD, state[1], state[2], errorAssess, errorExecut, popsize, b)
    return result


@lru_cache(maxsize=None)
def avg_fitness_disc(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, b: float) -> float:
    state = get_average_rep_state(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample)
    result = fit_disc(n_allC, state[0], n_allD, state[1], state[2], errorAssess, errorExecut, popsize, b)
    return result


# fermi function: chance that A imitates B
def p_imit(fA: float, fB: float, strengthOfSelection: float) -> float:
    return (1 + np.exp(-strengthOfSelection * (fB - fA))) ** -1


# damping factors: chance that a player of this strategy is not an AA (AAs never change strategy)
def damp_factor_all_c(n_allC: int, n_allD: int, nAAs: int, indexOfAA: int, popsize: int) -> float:
    if indexOfAA == 0:
        if n_allC < nAAs:
            return 0
        else:
            if n_allC == 0:
                return 1
            else:
                return (n_allC - nAAs) / n_allC
    else:
        return 1


def damp_factor_all_d(n_allC: int, n_allD: int, nAAs: int, indexOfAA: int, popsize: int) -> float:
    if indexOfAA == 1:
        if n_allD < nAAs:
            return 0
        else:
            if n_allD == 0:
                return 1
            else:
                return (n_allD - nAAs) / n_allD
    else:
        return 1


def damp_factor_disc(n_allC: int, n_allD: int, nAAs: int, indexOfAA: int, popsize: int) -> float:
    if indexOfAA == 2:
        if popsize - n_allC - n_allD < nAAs:
            return 0
        else:
            if popsize - n_allC - n_allD == 0:
                return 1
            else:
                return (popsize - n_allC - n_allD - nAAs) / (popsize - n_allC - n_allD)
    else:
        return 1


# chance to pick a role model with strategy stratToImit
def n_rolemodels(n_allC: int, n_allD: int, nAAs: int, indexOfAA: int, stratToImit: int, popsize: int, canImitateAAs: bool) -> float:
    if not canImitateAAs and stratToImit == indexOfAA:
        if stratToImit == 0:
            return (n_allC - nAAs) / (popsize - 1 - nAAs)
        elif stratToImit == 1:
            return (n_allD - nAAs) / (popsize - 1 - nAAs)
        return (popsize - n_allC - n_allD - nAAs) / (popsize - 1 - nAAs)
    else:
        if stratToImit == 0:
            return n_allC / (popsize - nAAs - 1)
        elif stratToImit == 1:
            return n_allD / (popsize - nAAs - 1)
        return (popsize - n_allC - n_allD) / (popsize - nAAs - 1)


# transition probabilities, t_x_y = a player goes from strategy x to strategy y
def t_all_d_all_c(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_all_d(n_allC, n_allD, nAAs, indexOfAA, popsize) * (
        (1 - mutationChance) * (n_allD / popsize) * n_rolemodels(n_allC, n_allD, nAAs, indexOfAA, 0, popsize, canImitateAAs) *
        p_imit(avg_fitness_all_d(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_all_c(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * n_allD / (2 * popsize)
    )


def t_disc_all_c(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_disc(n_allC, n_allD, nAAs, indexOfAA, popsize) * (
        (1 - mutationChance) * ((popsize - n_allD - n_allC) / popsize) * n_rolemodels(n_allC, n_allD, nAAs, indexOfAA, 0, popsize, canImitateAAs) *
        p_imit(avg_fitness_disc(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_all_c(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * (popsize - n_allD - n_allC) / (2 * popsize)
    )


def t_all_c_all_d(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_all_c(n_allC, n_allD, nAAs, indexOfAA, popsize) * (
        (1 - mutationChance) * (n_allC / popsize) * n_rolemodels(n_allC, n_allD, nAAs, indexOfAA, 1, popsize, canImitateAAs) *
        p_imit(avg_fitness_all_c(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_all_d(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * n_allC / (2 * popsize)
    )


def t_disc_all_d(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_disc(n_allC, n_allD, nAAs, indexOfAA, popsize) * (
        (1 - mutationChance) * ((popsize - n_allD - n_allC) / popsize) * n_rolemodels(n_allC, n_allD, nAAs, indexOfAA, 1, popsize, canImitateAAs) *
        p_imit(avg_fitness_disc(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_all_d(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * (popsize - n_allD - n_allC) / (2 * popsize)
    )


def t_all_c_disc(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_all_c(n_allC, n_allD, nAAs, indexOfAA, popsize) * (
        (1 - mutationChance) * (n_allC / popsize) * n_rolemodels(n_allC, n_allD, nAAs, indexOfAA, 2, popsize, canImitateAAs) *
        p_imit(avg_fitness_all_c(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_disc(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * n_allC / (2 * popsize)
    )


def t_all_d_disc(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_all_d(n_allC, n_allD, nAAs, indexOfAA, popsize) * (
        (1 - mutationChance) * (n_allD / popsize) * n_rolemodels(n_allC, n_allD, nAAs, indexOfAA, 2, popsize, canImitateAAs) *
        p_imit(avg_fitness_all_d(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_disc(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * n_allD / (2 * popsize)
    )


def grad_disc_alld(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return (t_all_d_disc(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS) -
            t_disc_all_d(n_allC, n_allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS))


# states are (n_allC, n_allD, n_disc)
@lru_cache(maxsize=None)
def get_states_strat(nAAs: int, indexOfAA: int, popsize: int) -> list:
    states = [(nAllC, nAllD, popsize - nAllC - nAllD) for nAllC in range(popsize + 1) for nAllD in range(popsize - nAllC + 1)]

    states = [state for state in states if state[indexOfAA] >= nAAs]

    return states


@lru_cache(maxsize=None)
def stationary_dist_strategy(socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> np.ndarray:
    states = get_states_strat(nAAs, indexOfAA, popsize)
    lookup = utils.create_lookup_table(states)

    transition_matrix = lil_matrix((len(states), len(states)))

    for i in range(popsize + 1):
        for j in range(popsize - i + 1):
            k = popsize - j - i
            t1, t2, t3, t4, t5, t6 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

            if indexOfAA == 0 and i < nAAs:
                continue
            if indexOfAA == 1 and j < nAAs:
                continue
            if indexOfAA == 2 and k < nAAs:
                continue

            currentPos = utils.pos_of_state(lookup, (i, j, k))

            # allD -> allC
            if i < popsize and ((indexOfAA == 1 and j > nAAs) or (indexOfAA != 1 and j > 0)):
                t1 = t_all_d_all_c(i, j, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i + 1, j - 1, k))] = t1

            # disc -> allC
            if i < popsize and ((indexOfAA == 2 and k > nAAs) or (indexOfAA != 2 and k > 0)):
                t2 = t_disc_all_c(i, j, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i + 1, j, k - 1))] = t2

            # allC -> allD
            if ((indexOfAA == 0 and i > nAAs) or (indexOfAA != 0 and i > 0)) and j < popsize:
                t3 = t_all_c_all_d(i, j, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i - 1, j + 1, k))] = t3

            # allC -> disc
            if ((indexOfAA == 0 and i > nAAs) or (indexOfAA != 0 and i > 0)) and k < popsize:
                t4 = t_all_c_disc(i, j, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i - 1, j, k + 1))] = t4

            # disc -> allD
            if ((indexOfAA == 2 and k > nAAs) or (indexOfAA != 2 and k > 0)) and j < popsize:
                t5 = t_disc_all_d(i, j, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j + 1, k - 1))] = t5

            # allD -> disc
            if ((indexOfAA == 1 and j > nAAs) or (indexOfAA != 1 and j > 0)) and k < popsize:
                t6 = t_all_d_disc(i, j, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j - 1, k + 1))] = t6

            # stay in the same state
            transition_matrix[currentPos, currentPos] = 1 - t1 - t2 - t3 - t4 - t5 - t6

    result = utils.get_transition_matrix_statdist(transition_matrix)

    return result


def stat_dist_at_point_strat(n_allC: int, n_allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    states = get_states_strat(nAAs, indexOfAA, popsize)

    if (n_allC, n_allD, popsize - n_allC - n_allD) not in states:
        return 0

    stat_dist = stationary_dist_strategy(socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
    pos = utils.find_pos_of_state(states, (n_allC, n_allD, popsize - n_allC - n_allD))
    result = stat_dist[pos]

    return result


# generate all possible states
def make_all_states(popsize: int) -> list:
    return [(nAllC, nAllD, popsize - nAllC - nAllD) for nAllD in range(popsize + 1) for nAllC in range(popsize + 1) if nAllC + nAllD <= popsize]


# cached (not in the julia code), because sum_coop asks for this list again for every state
@lru_cache(maxsize=None)
def all_AA_states_valid(nAAs: int, index_of_AA: int, popsize: int) -> list:
    return [state for state in make_all_states(popsize) if state[index_of_AA] >= nAAs]


# average cooperation of each strategy in a state
def avg_coop_allC(nAllC: int, nAllD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int) -> float:
    if nAllC == 0:
        return 0
    state = get_average_rep_state(nAllC, nAllD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample)
    result = all_c_donates(nAllC, state[0], nAllD, state[1], state[2], errorAssess, errorExecut, popsize)
    return result


def avg_coop_allD(nAllC: int, nAllD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int) -> float:
    if nAllD == 0:
        return 0
    state = get_average_rep_state(nAllC, nAllD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample)
    result = all_d_donates(nAllC, state[0], nAllD, state[1], state[2], errorAssess, errorExecut, popsize)
    return result


def avg_coop_disc(nAllC: int, nAllD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int) -> float:
    if popsize - nAllC - nAllD == 0:
        return 0
    state = get_average_rep_state(nAllC, nAllD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample)
    result = disc_donates(nAllC, state[0], nAllD, state[1], state[2], errorAssess, errorExecut, popsize)
    return result


def sum_coop(allC: int, allD: int, socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    if (allC, allD, popsize - allC - allD) in all_AA_states_valid(nAAs, indexOfAA, popsize):
        stationaryDist = stat_dist_at_point_strat(allC, allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
        res = (stationaryDist * (
            avg_coop_allC(allC, allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample) * allC +
            avg_coop_allD(allC, allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample) * allD +
            avg_coop_disc(allC, allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample) * (popsize - allC - allD)
        )) / popsize
        return res
    else:
        return 0.0


def avg_reputation(socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> np.ndarray:
    states = all_AA_states_valid(nAAs, indexOfAA, popsize)
    avg_rep = np.zeros(3)

    for state in states:
        stationaryDist = stat_dist_at_point_strat(state[0], state[1], socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
        avg_rep_at_state = get_average_rep_state(state[0], state[1], socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample)

        avg_rep += stationaryDist * np.array(avg_rep_at_state)

    return avg_rep


def coop_index(socialnorm: tuple, nAAs: int, indexOfAA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    coopIndex_value = 0.0
    for allC in range(popsize + 1):
        for allD in range(popsize - allC + 1):
            if (indexOfAA == 0 and allC >= nAAs) or (indexOfAA == 1 and allD >= nAAs) or (indexOfAA == 2 and popsize - allC - allD >= nAAs):
                coopIndex_value += sum_coop(allC, allD, socialnorm, nAAs, indexOfAA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
    return float(coopIndex_value)


# same as Memoization.empty_all_caches!() in julia
def empty_all_caches():
    for function in (coop_SG, coop_SB, get_average_rep_state_aux, avg_fitness_all_c, avg_fitness_all_d, avg_fitness_disc,
                     get_states_strat, stationary_dist_strategy, all_AA_states_valid):
        function.cache_clear()


# example usage to get cooperation index:
# errorGeneral = 0.01
# normToTry = utils.make_social_norm_error((1, 0, 1, 0), errorGeneral)
# bToUse = 3.0
# mutChance = 0.01
# sos = 1.0
# print(coop_index(normToTry, 2, 2, errorGeneral, errorGeneral, True, "G", 100, 20, True, bToUse, mutChance, sos))
# empty_all_caches()