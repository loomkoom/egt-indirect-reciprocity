from functools import lru_cache

import numpy as np
from scipy.sparse import lil_matrix

import utils

# Copy of reputation_dynamics.py, where the AAs are judged by a different social norm than the humans

# CHANGED: added the function two_norms, it puts the norm for the humans and the norm for the AAs (4 numbers each,
# like (1, 0, 1, 0) after utils.make_social_norm_error) in one tuple of 8 numbers
def two_norms(human_norm: tuple, aa_norm: tuple) -> tuple:
    return tuple(human_norm) + tuple(aa_norm)


# CHANGED: added the function norm_humans, it takes the norm for the humans (first 4 numbers) out of socialnorm
def norm_humans(socialnorm: tuple) -> tuple:
    return tuple(socialnorm[:4])


# CHANGED: added the function norm_AAs, it takes the norm for the AAs (last 4 numbers) out of socialnorm
def norm_AAs(socialnorm: tuple) -> tuple:
    return tuple(socialnorm[4:])


# chances of cooperation when user of strat S sees a G, considering errors
@lru_cache(maxsize=None)
def coop_SG(strategy: tuple, errorAssess: float, errorExecut: float) -> float:
    strategy_after_error = utils.add_exec_error(strategy, errorExecut)
    return (1 - errorAssess) * strategy_after_error[0] + errorAssess * strategy_after_error[1]


# same when seeing a B
@lru_cache(maxsize=None)
def coop_SB(strategy: tuple, errorAssess: float, errorExecut: float) -> float:
    strategy_after_error = utils.add_exec_error(strategy, errorExecut)
    return errorAssess * strategy_after_error[0] + (1 - errorAssess) * strategy_after_error[1]


# reputation update prob: chance to become G after meeting a G (assign_GG) or a B (assign_GB)
def assign_GG(strategy: tuple, socialnorm: tuple, errorAssess: float, errorExecut: float) -> float:
    return ((1 - errorAssess) * (coop_SG(strategy, errorAssess, errorExecut) * socialnorm[0] + (1 - coop_SG(strategy, errorAssess, errorExecut)) * socialnorm[1]) +
            errorAssess * (coop_SG(strategy, errorAssess, errorExecut) * socialnorm[2] + (1 - coop_SG(strategy, errorAssess, errorExecut)) * socialnorm[3]))


def assign_GB(strategy: tuple, socialnorm: tuple, errorAssess: float, errorExecut: float) -> float:
    return (errorAssess * (coop_SB(strategy, errorAssess, errorExecut) * socialnorm[0] + (1 - coop_SB(strategy, errorAssess, errorExecut)) * socialnorm[1]) +
            (1 - errorAssess) * (coop_SB(strategy, errorAssess, errorExecut) * socialnorm[2] + (1 - coop_SB(strategy, errorAssess, errorExecut)) * socialnorm[3]))


# birth death probabilities
# CHANGED: added the argument g_AA (number of Good AAs) to common_factor_T_plus and common_factor_T_minus, and added it to
# the total number of Good agents in both formulas, cause the AAs now have their own counter
def common_factor_T_plus(strategy: tuple, g_allC: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, populationsize: int, errorAssess: float, errorExecut: float) -> float:
    return (((g_allC + g_allD + g_disc + g_AA) / (populationsize - 1)) * assign_GG(strategy, socialnorm, errorAssess, errorExecut) +
            ((populationsize - g_allC - g_allD - g_disc - g_AA - 1) / (populationsize - 1)) * assign_GB(strategy, socialnorm, errorAssess, errorExecut))


def common_factor_T_minus(strategy: tuple, g_allC: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, populationsize: int, errorAssess: float, errorExecut: float) -> float:
    return (((g_allC + g_allD + g_disc + g_AA - 1) / (populationsize - 1)) * (1 - assign_GG(strategy, socialnorm, errorAssess, errorExecut)) +
            ((populationsize - g_allC - g_allD - g_disc - g_AA) / (populationsize - 1)) * (1 - assign_GB(strategy, socialnorm, errorAssess, errorExecut)))


# damping factors: AAs with a fixed reputation never change it
# CHANGED: the AAs are no longer part of the good counter of their strategy, so the number of humans that can still become
# good is the number of agents of that strategy - the good humans - all the AAs of that strategy
# this function thus now returns the number of AAs when the AAs play strategy pop (also when fixedAAreputations is False)
def damp_factor_plus(pop: int, n_AAs: int, index_of_AA: int, fixedAAreputations: bool, fixedAARep: str) -> int:
    # if fixedAAreputations and index_of_AA == pop:
    #     return 0 if fixedAARep == "G" else n_AAs
    # return 0
    if index_of_AA == pop:
        return n_AAs
    return 0


def damp_factor_minus(pop: int, n_AAs: int, index_of_AA: int, fixedAAreputations: bool, fixedAARep: str) -> int:
    if fixedAAreputations and index_of_AA == pop:
        return 0 if fixedAARep == "B" else n_AAs
    return 0


# CHANGED: t_plus_rep_all_c gets the extra argument g_AA, and uses the norm of the humans (norm_humans) in the common factor
def t_plus_rep_all_c(n_allC: int, g_allC: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, n_AAs: int, index_of_AA: int, populationsize: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str) -> float:
    return (((n_allC - g_allC - damp_factor_plus(0, n_AAs, index_of_AA, fixedAAreputations, fixedAARep)) / populationsize) *
            common_factor_T_plus(utils.allC, g_allC, g_allD, g_disc, g_AA, norm_humans(socialnorm), populationsize, errorAssess, errorExecut))


# CHANGED: t_minus_rep_all_c gets the extra argument g_AA, and uses the norm of the humans (norm_humans) in the common factor
def t_minus_rep_all_c(g_allC: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, n_AAs: int, index_of_AA: int, populationsize: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str) -> float:
    return (((g_allC - damp_factor_minus(0, n_AAs, index_of_AA, fixedAAreputations, fixedAARep)) / populationsize) *
            common_factor_T_minus(utils.allC, g_allC, g_allD, g_disc, g_AA, norm_humans(socialnorm), populationsize, errorAssess, errorExecut))


# CHANGED: t_plus_rep_all_d gets the extra argument g_AA, and uses the norm of the humans (norm_humans) in the common factor
def t_plus_rep_all_d(g_allC: int, n_allD: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, n_AAs: int, index_of_AA: int, populationsize: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str) -> float:
    return (((n_allD - g_allD - damp_factor_plus(1, n_AAs, index_of_AA, fixedAAreputations, fixedAARep)) / populationsize) *
            common_factor_T_plus(utils.allD, g_allC, g_allD, g_disc, g_AA, norm_humans(socialnorm), populationsize, errorAssess, errorExecut))


# CHANGED: t_minus_rep_all_d gets the extra argument g_AA, and uses the norm of the humans (norm_humans) in the common factor
def t_minus_rep_all_d(g_allC: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, n_AAs: int, index_of_AA: int, populationsize: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str) -> float:
    return (((g_allD - damp_factor_minus(1, n_AAs, index_of_AA, fixedAAreputations, fixedAARep)) / populationsize) *
            common_factor_T_minus(utils.allD, g_allC, g_allD, g_disc, g_AA, norm_humans(socialnorm), populationsize, errorAssess, errorExecut))


# CHANGED: t_plus_rep_disc gets the extra argument g_AA, and uses the norm of the humans (norm_humans) in the common factor
def t_plus_rep_disc(n_allC: int, g_allC: int, n_allD: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, n_AAs: int, index_of_AA: int, populationsize: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str) -> float:
    return (((populationsize - n_allC - n_allD - g_disc - damp_factor_plus(2, n_AAs, index_of_AA, fixedAAreputations, fixedAARep)) / populationsize) *
            common_factor_T_plus(utils.disc, g_allC, g_allD, g_disc, g_AA, norm_humans(socialnorm), populationsize, errorAssess, errorExecut))


# CHANGED: t_minus_rep_disc gets the extra argument g_AA, and uses the norm of the humans (norm_humans) in the common factor
def t_minus_rep_disc(g_allC: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, n_AAs: int, index_of_AA: int, populationsize: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str) -> float:
    return (((g_disc - damp_factor_minus(2, n_AAs, index_of_AA, fixedAAreputations, fixedAARep)) / populationsize) *
            common_factor_T_minus(utils.disc, g_allC, g_allD, g_disc, g_AA, norm_humans(socialnorm), populationsize, errorAssess, errorExecut))


# CHANGED: added the function t_plus_rep_aa, the same as the t_plus functions above but for the AAs: the chance that one more AA becomes good
def t_plus_rep_aa(n_AAs: int, g_allC: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, index_of_AA: int, populationsize: int, errorAssess: float, errorExecut: float) -> float:
    return (((n_AAs - g_AA) / populationsize) *
            common_factor_T_plus((utils.allC, utils.allD, utils.disc)[index_of_AA], g_allC, g_allD, g_disc, g_AA, norm_AAs(socialnorm), populationsize, errorAssess, errorExecut))


# CHANGED: added the function t_minus_rep_aa, the same as the t_minus functions above but for the AAs: the chance that one good AA becomes bad
def t_minus_rep_aa(g_allC: int, g_allD: int, g_disc: int, g_AA: int, socialnorm: tuple, index_of_AA: int, populationsize: int, errorAssess: float, errorExecut: float) -> float:
    return ((g_AA / populationsize) *
            common_factor_T_minus((utils.allC, utils.allD, utils.disc)[index_of_AA], g_allC, g_allD, g_disc, g_AA, norm_AAs(socialnorm), populationsize, errorAssess, errorExecut))


def get_pop_number(n_allC: int, n_allD: int, index_of_AA: int, populationsize: int) -> int:
    if index_of_AA == 0:
        return n_allC
    elif index_of_AA == 1:
        return n_allD
    return populationsize - n_allC - n_allD


# CHANGED: get_states now has the arguments n_AAs and index_of_AA, and the states have a fourth number: the good AAs
# the first three numbers now count only the humans, so each of their ranges is shortened by the AAs that play that strategy
# states are (good allC humans, good allD humans, good disc humans, good AAs)
def get_states(n_allC: int, n_allD: int, populationsize: int, n_AAs: int, index_of_AA: int) -> list:
    h_allC = n_allC - (n_AAs if index_of_AA == 0 else 0)
    h_allD = n_allD - (n_AAs if index_of_AA == 1 else 0)
    h_disc = populationsize - n_allC - n_allD - (n_AAs if index_of_AA == 2 else 0)
    return [(i, j, k, m) for i in range(h_allC + 1) for j in range(h_allD + 1) for k in range(h_disc + 1) for m in range(n_AAs + 1)]


def get_filtered_rep_states(n_allC: int, n_allD: int, n_AAs: int, index_of_AA: int, populationsize: int, fixedAAreputations: bool, fixedAARep: str) -> list:
    # CHANGED: fixed AA reputations are switched off in this file, so this stops if they are asked for
    if fixedAAreputations:
        raise ValueError("fixed AA reputations are not available in reputation_dynamics_two_norms, use the norm (1, 1, 1, 1) or (0, 0, 0, 0) for the AAs instead")
    # if fixedAAreputations:
    #     return [(i, j, k) for i in range(n_allC + 1) for j in range(n_allD + 1) for k in range(populationsize - n_allC - n_allD + 1)
    #             if (fixedAARep == "G" and (i, j, k)[index_of_AA] >= n_AAs) or (fixedAARep == "B" and get_pop_number(n_allC, n_allD, index_of_AA, populationsize) - (i, j, k)[index_of_AA] >= n_AAs)]
    return get_states(n_allC, n_allD, populationsize, n_AAs, index_of_AA)


# CHANGED: the states have a fourth number (the good AAs, m), so there is one extra loop and the six transitions have the extra argument m
# the ranges of i, j, k count only the humans (h_allC, h_allD, h_disc), the AAs are counted by m
# added 2 transitions t7 and t8 for adding or removing a good AA, and the stay probability now subtracts them too
def calculate_stationary_dist_rep(n_allC: int, n_allD: int, socialnorm: tuple, n_AAs: int, index_of_AA: int, populationsize: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str) -> np.ndarray:
    states = get_filtered_rep_states(n_allC, n_allD, n_AAs, index_of_AA, populationsize, fixedAAreputations, fixedAARep)
    lookup = utils.create_lookup_table(states)

    transition_matrix = lil_matrix((len(states), len(states)))

    # CHANGED: number of humans per strategy (the AAs are not counted here)
    h_allC = n_allC - (n_AAs if index_of_AA == 0 else 0)
    h_allD = n_allD - (n_AAs if index_of_AA == 1 else 0)
    h_disc = populationsize - n_allC - n_allD - (n_AAs if index_of_AA == 2 else 0)

    for i in range(h_allC + 1):
        for j in range(h_allD + 1):
            for k in range(h_disc + 1):
                for m in range(n_AAs + 1):

                    # don't calculate illegal fixed rep states
                    if fixedAAreputations and (i, j, k, m) not in lookup:
                        continue

                    t1, t2, t3, t4, t5, t6, t7, t8 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

                    currentPos = utils.pos_of_state(lookup, (i, j, k, m))

                    # add or remove allC
                    if i < h_allC and (i + 1, j, k, m) in lookup:
                        t1 = t_plus_rep_all_c(n_allC, i, j, k, m, socialnorm, n_AAs, index_of_AA, populationsize, errorAssess, errorExecut, fixedAAreputations, fixedAARep)
                        transition_matrix[currentPos, utils.pos_of_state(lookup, (i + 1, j, k, m))] = t1
                    if i > 0 and (i - 1, j, k, m) in lookup:
                        t2 = t_minus_rep_all_c(i, j, k, m, socialnorm, n_AAs, index_of_AA, populationsize, errorAssess, errorExecut, fixedAAreputations, fixedAARep)
                        transition_matrix[currentPos, utils.pos_of_state(lookup, (i - 1, j, k, m))] = t2

                    # add or remove allD
                    if j < h_allD and (i, j + 1, k, m) in lookup:
                        t3 = t_plus_rep_all_d(i, n_allD, j, k, m, socialnorm, n_AAs, index_of_AA, populationsize, errorAssess, errorExecut, fixedAAreputations, fixedAARep)
                        transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j + 1, k, m))] = t3
                    if j > 0 and (i, j - 1, k, m) in lookup:
                        t4 = t_minus_rep_all_d(i, j, k, m, socialnorm, n_AAs, index_of_AA, populationsize, errorAssess, errorExecut, fixedAAreputations, fixedAARep)
                        transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j - 1, k, m))] = t4

                    # add or remove disc
                    if k < h_disc and (i, j, k + 1, m) in lookup:
                        t5 = t_plus_rep_disc(n_allC, i, n_allD, j, k, m, socialnorm, n_AAs, index_of_AA, populationsize, errorAssess, errorExecut, fixedAAreputations, fixedAARep)
                        transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j, k + 1, m))] = t5
                    if k > 0 and (i, j, k - 1, m) in lookup:
                        t6 = t_minus_rep_disc(i, j, k, m, socialnorm, n_AAs, index_of_AA, populationsize, errorAssess, errorExecut, fixedAAreputations, fixedAARep)
                        transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j, k - 1, m))] = t6

                    # CHANGED: added, add or remove an AA
                    if m < n_AAs and (i, j, k, m + 1) in lookup:
                        t7 = t_plus_rep_aa(n_AAs, i, j, k, m, socialnorm, index_of_AA, populationsize, errorAssess, errorExecut)
                        transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j, k, m + 1))] = t7
                    if m > 0 and (i, j, k, m - 1) in lookup:
                        t8 = t_minus_rep_aa(i, j, k, m, socialnorm, index_of_AA, populationsize, errorAssess, errorExecut)
                        transition_matrix[currentPos, utils.pos_of_state(lookup, (i, j, k, m - 1))] = t8

                    # stay in the same state
                    transition_matrix[currentPos, currentPos] = 1 - t1 - t2 - t3 - t4 - t5 - t6 - t7 - t8

    result = utils.get_transition_matrix_statdist(transition_matrix)

    return result


@lru_cache(maxsize=None)
def get_average_rep_state_aux(n_allC: int, n_allD: int, socialnorm: tuple, n_AAs: int, index_of_AA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, pop_sample: int) -> tuple:
    # assumes scaled nAllC, nAllD and nAAs

    states = get_filtered_rep_states(n_allC, n_allD, n_AAs, index_of_AA, pop_sample, fixedAAreputations, fixedAARep)
    stat_dist = calculate_stationary_dist_rep(n_allC, n_allD, socialnorm, n_AAs, index_of_AA, pop_sample, errorAssess, errorExecut, fixedAAreputations, fixedAARep)
    # CHANGED: the states have 4 numbers now, so avg_state has 4 numbers
    avg_state = np.zeros(4)

    for i in range(len(states)):
        avg_state += np.array(states[i]) * stat_dist[i]

    # CHANGED: the good AAs are counted in the strategy they play again, so the function still gives back 3 numbers (good allC, good allD, good disc)
    avg_state[index_of_AA] += avg_state[3]

    return tuple(avg_state[:3].tolist())


def get_average_rep_state(n_allC: int, n_allD: int, socialnorm: tuple, n_AAs: int, index_of_AA: int, errorAssess: float, errorExecut: float, fixedAAreputations: bool, fixedAARep: str, popsize: int, pop_sample: int) -> tuple:
    # we call this first so we can use the cached result in case roundings lead to the same sampled population as another case

    population_ratio = pop_sample / popsize
    new_nAAs = round(n_AAs * population_ratio)
    new_nAllC = round(n_allC * population_ratio)
    new_nAllD = round(n_allD * population_ratio)

    if pop_sample - new_nAllC - new_nAllD < 0:
        if new_nAllC > new_nAllD:
            new_nAllC -= 1
        else:
            new_nAllD -= 1
    newpop = (new_nAllC, new_nAllD, pop_sample - new_nAllC - new_nAllD)

    if newpop[index_of_AA] < new_nAAs:
        new_nAAs = newpop[index_of_AA]
    if new_nAAs < 0:
        new_nAAs = 0

    result = np.array(get_average_rep_state_aux(new_nAllC, new_nAllD, socialnorm, new_nAAs, index_of_AA, errorAssess, errorExecut, fixedAAreputations, fixedAARep, pop_sample))

    # empty groups give 0/0 = nan or x/0 = inf here, like in julia
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.array(newpop) / np.array([n_allC, n_allD, popsize - n_allC - n_allD])
        result = result / ratios
    result[np.isnan(result)] = 1  # change cases for scaling by 0

    return tuple(result.tolist())


# example usage to measure reputation in a certain state:
# errorTest = 0.01
# print(get_average_rep_state(5, 10, (1, 0, 0, 1), 2, 2, errorTest, errorTest, False, "G", 20, 10))