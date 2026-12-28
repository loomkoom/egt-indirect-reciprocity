from functools import lru_cache

import numpy as np
from scipy.sparse import lil_matrix

import utils
from strategy_dynamics import avg_fitness_all_c, avg_fitness_all_d, avg_fitness_disc, p_imit, damp_factor_all_c, damp_factor_all_d, damp_factor_disc, avg_coop_allC, avg_coop_allD, avg_coop_disc, empty_all_caches


# Copy of n_rolemodels: Chance to pick a rolemodel with strategy stratImit
def n_rolemodels_mixed(n_allC: int, n_allD: int, nBots: tuple, stratToImit: int, popsize: int, canImitateAAs: bool) -> float:
    n_strat = (n_allC, n_allD, popsize - n_allC - n_allD)[stratToImit]
    if not canImitateAAs :
        return (n_strat - nBots[stratToImit]) / (popsize - 1 - sum(nBots))
    else:
        return n_strat / (popsize - sum(nBots) - 1)


def t_all_d_all_c_mixed(n_allC: int, n_allD: int, socialnorm: tuple, nBots: tuple, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_all_d(n_allC, n_allD, nBots[1], 1, popsize) * (
        (1 - mutationChance) * (n_allD / popsize) * n_rolemodels_mixed(n_allC, n_allD, nBots, 0, popsize, canImitateAAs) *
        p_imit(avg_fitness_all_d(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_all_c(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * n_allD / (2 * popsize)
    )


def t_disc_all_c_mixed(n_allC: int, n_allD: int, socialnorm: tuple,nBots: tuple, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_disc(n_allC, n_allD, nBots[2], 2, popsize) * (
        (1 - mutationChance) * ((popsize - n_allD - n_allC) / popsize) * n_rolemodels_mixed(n_allC, n_allD, nBots, 0, popsize, canImitateAAs) *
        p_imit(avg_fitness_disc(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_all_c(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * (popsize - n_allD - n_allC) / (2 * popsize)
    )


def t_all_c_all_d_mixed(n_allC: int, n_allD: int, socialnorm: tuple, nBots: tuple, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_all_c(n_allC, n_allD, nBots[0], 0, popsize) * (
        (1 - mutationChance) * (n_allC / popsize) * n_rolemodels_mixed(n_allC, n_allD, nBots, 1, popsize, canImitateAAs) *
        p_imit(avg_fitness_all_c(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_all_d(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * n_allC / (2 * popsize)
    )


def t_disc_all_d_mixed(n_allC: int, n_allD: int, socialnorm: tuple, nBots: tuple, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_disc(n_allC, n_allD, nBots[2], 2, popsize) * (
        (1 - mutationChance) * ((popsize - n_allD - n_allC) / popsize) * n_rolemodels_mixed(n_allC, n_allD, nBots, 1, popsize, canImitateAAs) *
        p_imit(avg_fitness_disc(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_all_d(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * (popsize - n_allD - n_allC) / (2 * popsize)
    )


def t_all_c_disc_mixed(n_allC: int, n_allD: int, socialnorm: tuple, nBots: tuple, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_all_c(n_allC, n_allD, nBots[0], 0, popsize) * (
        (1 - mutationChance) * (n_allC / popsize) * n_rolemodels_mixed(n_allC, n_allD, nBots, 2, popsize, canImitateAAs) *
        p_imit(avg_fitness_all_c(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_disc(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * n_allC / (2 * popsize)
    )


def t_all_d_disc_mixed(n_allC: int, n_allD: int, socialnorm: tuple, nBots: tuple, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    return damp_factor_all_d(n_allC, n_allD, nBots[1], 1, popsize) * (
        (1 - mutationChance) * (n_allD / popsize) * n_rolemodels_mixed(n_allC, n_allD, nBots, 2, popsize, canImitateAAs) *
        p_imit(avg_fitness_all_d(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b),
               avg_fitness_disc(n_allC, n_allD, socialnorm, 0, 2, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, b), SoS) +
        mutationChance * n_allD / (2 * popsize)
    )


# states are (n_allC, n_allD, n_disc) with at least the AA of each strategy
@lru_cache(maxsize=None)
def get_states_strat_mixed(nBots: tuple, popsize: int) -> list:
    states = [(nAllC, nAllD, popsize - nAllC - nAllD) for nAllC in range(popsize + 1) for nAllD in range(popsize - nAllC + 1)]

    states = [state for state in states if state[0] >= nBots[0] and state[1] >= nBots[1] and state[2] >= nBots[2]]

    return states


@lru_cache(maxsize=None)
def stationary_dist_strategy_mixed(socialnorm: tuple, nBots:tuple, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> np.ndarray:
    states = get_states_strat_mixed(nBots, popsize)
    lookup = utils.create_lookup_table(states)

    transition_matrix = lil_matrix((len(states), len(states)))

    for i in range(popsize + 1):
        for j in range(popsize - i + 1):
            k = popsize - j - i
            t1, t2, t3, t4, t5, t6 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

            if i < nBots[0] or j < nBots[1] or k < nBots[2]:
                continue

            currentPos = utils.pos_of_state(lookup, (i, j, k))

            # allD -> allC
            if i < popsize and j > nBots[1]:
                t1 = t_all_d_all_c_mixed(i, j, socialnorm, nBots, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i + 1, j - 1, k))] = t1

            # disc -> allC
            if i < popsize and k > nBots[2]:
                t2 = t_disc_all_c_mixed(i, j, socialnorm, nBots, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i + 1, j, k - 1))] = t2

            # allC -> allD
            if i > nBots[0] and j < popsize:
                t3 = t_all_c_all_d_mixed(i, j, socialnorm, nBots, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i - 1, j + 1, k))] = t3

            # allC -> disc
            if i > nBots[0] and k < popsize:
                t4 = t_all_c_disc_mixed(i, j, socialnorm, nBots, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i - 1, j, k + 1))] = t4

            # disc -> allD
            if k > nBots[2] and j < popsize:
                t5 = t_disc_all_d_mixed(i, j, socialnorm, nBots, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j + 1, k - 1))] = t5

            # allD -> disc
            if j > nBots[1] and k < popsize:
                t6 = t_all_d_disc_mixed(i, j, socialnorm, nBots, errorAssess, errorExecut, fixedAAreputations, fixedAARep, popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
                transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j - 1, k + 1))] = t6

            # stay in the same state
            transition_matrix[currentPos, currentPos] = 1 - t1 - t2 - t3 - t4 - t5 - t6

    result = utils.get_transition_matrix_statdist(transition_matrix)

    return result

# copy of coop index and sum coop
def coop_index_mixed(socialnorm: tuple, nBots: tuple, errorAssess: float, errorExecut: float, popsize: int, pop_sample: int, canImitateAAs: bool, b: float, mutationChance: float, SoS: float) -> float:
    states = get_states_strat_mixed(nBots, popsize)
    stat_dist = stationary_dist_strategy_mixed(socialnorm, nBots, errorAssess, errorExecut, False, "G", popsize, pop_sample, canImitateAAs, b, mutationChance, SoS)
    coopIndex_value = 0.0

    for pos in range(len(states)):
        allC, allD, nDisc = states[pos]
        coopIndex_value += stat_dist[pos] * (
            avg_coop_allC(allC, allD, socialnorm, 0,2, errorAssess, errorExecut, False, "G", popsize, pop_sample) * allC +
            avg_coop_allD(allC, allD, socialnorm, 0,2, errorAssess, errorExecut, False, "G", popsize, pop_sample) * allD +
            avg_coop_disc(allC, allD, socialnorm, 0,2, errorAssess, errorExecut, False, "G", popsize, pop_sample) * nDisc 
        ) / popsize

    return float(coopIndex_value)


# empty all caches of strategy dynamics and the caches of this file
def empty_all_caches_mixed():
    empty_all_caches()
    get_states_strat_mixed.cache_clear()
    stationary_dist_strategy_mixed.cache_clear()