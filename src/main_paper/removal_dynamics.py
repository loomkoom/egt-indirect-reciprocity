from functools import lru_cache

import mixed_dynamics as mixed
import numpy as np
import utils
from scipy.sparse import lil_matrix
from strategy_dynamics import avg_coop_allC, avg_coop_allD, avg_coop_disc

errorAssess = 0.01
errorExecut = 0.01
pop_sample = 25
b = 2.0
mutationChance = 0.01  # stays the same when the AAs leave
strengthOfSelection = 1.0


def transition_matrix(socialnorm: tuple, nBots: tuple, nHumans: int):
    popsize = nHumans + sum(nBots)
    states = mixed.get_states_strat_mixed(nBots, popsize)
    lookup = utils.create_lookup_table(states)
    matrix = lil_matrix((len(states), len(states)))

    for row, (allC, allD, disc) in enumerate(states):
        args = (allC, allD, socialnorm, nBots, errorAssess, errorExecut, False, "G",
                popsize, pop_sample, True, b, mutationChance, strengthOfSelection)

        # only humans can change strategy
        if allC > nBots[0]:
            matrix[row, lookup[allC - 1, allD + 1, disc]] = mixed.t_all_c_all_d_mixed(*args)
            matrix[row, lookup[allC - 1, allD, disc + 1]] = mixed.t_all_c_disc_mixed(*args)
        if allD > nBots[1]:
            matrix[row, lookup[allC + 1, allD - 1, disc]] = mixed.t_all_d_all_c_mixed(*args)
            matrix[row, lookup[allC, allD - 1, disc + 1]] = mixed.t_all_d_disc_mixed(*args)
        if disc > nBots[2]:
            matrix[row, lookup[allC + 1, allD, disc - 1]] = mixed.t_disc_all_c_mixed(*args)
            matrix[row, lookup[allC, allD + 1, disc - 1]] = mixed.t_disc_all_d_mixed(*args)

    # remaining probability is the chance of staying in the same state
    matrix = matrix.tocsr()
    matrix.setdiag(1 - matrix.sum(axis=1).A1)
    return matrix


def change_AAs(dist: np.ndarray, nBots_old: tuple, nBots_new: tuple, nHumans: int) -> np.ndarray:
    old_states = mixed.get_states_strat_mixed(nBots_old, nHumans + sum(nBots_old))
    new_states = mixed.get_states_strat_mixed(nBots_new, nHumans + sum(nBots_new))
    lookup = utils.create_lookup_table(new_states)
    new_dist = np.zeros(len(new_states))

    for pos, (allC, allD, disc) in enumerate(old_states):
        new_state = (allC - nBots_old[0] + nBots_new[0],
                     allD - nBots_old[1] + nBots_new[1],
                     disc - nBots_old[2] + nBots_new[2])
        new_dist[lookup[new_state]] = dist[pos]
    return new_dist


def run_generations(dist: np.ndarray, matrix, nGenerations: int, popsize: int) -> np.ndarray:
    for step in range(nGenerations * popsize):
        dist = dist @ matrix
    return dist


# only state probabilities change between generations
@lru_cache(maxsize=2)
def human_donations_by_state(socialnorm: tuple, nBots: tuple, nHumans: int) -> np.ndarray:
    popsize = nHumans + sum(nBots)
    states = mixed.get_states_strat_mixed(nBots, popsize)
    donations = np.zeros(len(states))

    for pos, (allC, allD, disc) in enumerate(states):
        # Everyone affects reputations, but only human donations count.
        args = (allC, allD, socialnorm, 0, 2, errorAssess, errorExecut, False, "G", popsize, pop_sample)
        donations[pos] = (avg_coop_allC(*args) * (allC - nBots[0]) +
                          avg_coop_allD(*args) * (allD - nBots[1]) +
                          avg_coop_disc(*args) * (disc - nBots[2]))
    return donations


def coop_humans(dist: np.ndarray, socialnorm: tuple, nBots: tuple, nHumans: int) -> float:
    donations = human_donations_by_state(socialnorm, nBots, nHumans)
    cooperation = 0.0
    for pos in range(len(donations)):
        cooperation += dist[pos] * donations[pos]
    return float(cooperation / nHumans)


def share_cooperating(dist: np.ndarray, socialnorm: tuple, nBots: tuple, nHumans: int) -> float:
    cooperation = human_donations_by_state(socialnorm, nBots, nHumans) / nHumans
    return float(dist[cooperation > 0.5].sum())


def human_shares(dist: np.ndarray, nBots: tuple, nHumans: int) -> np.ndarray:
    states = mixed.get_states_strat_mixed(nBots, nHumans + sum(nBots))
    humans = np.array(states) - nBots
    return (dist @ humans) / nHumans
