import warnings
from functools import lru_cache
from math import exp

import numpy as np

import punishment_utils as utils


# add errors (assign and execute) to social norm
def add_errors_sn(sn: tuple, execError: float, assessmentError: float) -> tuple:
    p = sn[2]
    q = sn[3]

    newsn0 = (1 - execError) * (1 - assessmentError) + execError * assessmentError
    newsn1 = assessmentError
    newsn2 = p * (newsn0 - assessmentError) + q * (1 - newsn0 - assessmentError) + assessmentError
    newsn3 = q * (1 - 2 * assessmentError) + assessmentError

    return (newsn0, newsn1, newsn2, newsn3)


# ODEs to determine the average reputation of each strategy
# r = (rAllC_H, rAllD_H, rDisc_H, rAllC_AA, rAllD_AA, rDisc_AA, rAA_H), where rX_Y is the reputation of group X in the eyes of Y
def avg_rep_ode(r: np.ndarray, fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, sns: tuple, popsize: int, gossipRounds: int) -> list:
    rAllC_H, rAllD_H, rDisc_H, rAllC_AA, rAllD_AA, rDisc_AA, rAA_H = r.tolist()
    snH_H_H, snH_AA_H, snH_H_AA, snAA_H_H, snAA_H_AA = sns  # X_Y_Z = X observing Y playing against Z

    # the average reputation in an interaction for humans with humans
    rall_H_H = fAllC * rAllC_H + fAllD * rAllD_H + fDisc * rDisc_H
    # the average reputation in an interaction for humans with machines
    rall_H_AA = rAA_H
    # the average reputation in an interaction for machines with humans
    rall_AA_H = fAllC * rAllC_AA + fAllD * rAllD_AA + fDisc * rDisc_AA

    # pre gossip reputation alignment metrics for humans interacting with humans
    g2init_H_H = fAllC * rAllC_H**2 + fAllD * rAllD_H**2 + fDisc * rDisc_H**2  # fraction of agreement that a focal individual is good
    b2init_H_H = fAllC * (1 - rAllC_H)**2 + fAllD * (1 - rAllD_H)**2 + fDisc * (1 - rDisc_H)**2  # fraction of agreement that a focal individual is bad
    d2init_H_H = fAllC * rAllC_H * (1 - rAllC_H) + fAllD * rAllD_H * (1 - rAllD_H) + fDisc * rDisc_H * (1 - rDisc_H)  # fraction of disagreement about a focal individual

    # post gossip reputation alignment metrics for humans interacting with humans, using peer-to-peer
    T = gossipRounds / popsize
    g2_H_H = g2init_H_H + d2init_H_H * (1 - exp(-T))
    b2_H_H = b2init_H_H + d2init_H_H * (1 - exp(-T))
    d2_H_H = d2init_H_H * exp(-T)

    # pre gossip reputation alignment metrics for humans interacting with machines
    g2init_H_AA = rAA_H**2
    b2init_H_AA = (1 - rAA_H)**2
    d2init_H_AA = rAA_H * (1 - rAA_H)

    # post gossip reputation alignment metrics for humans interacting with machines, using peer-to-peer
    g2_H_AA = g2init_H_AA + d2init_H_AA * (1 - exp(-T))
    b2_H_AA = b2init_H_AA + d2init_H_AA * (1 - exp(-T))
    d2_H_AA = d2init_H_AA * exp(-T)

    # no gossip exists between the AA, so the alignment metrics are constant when it observes
    # in this case, we consider 4 scenarios:
    #   both AA and H see the recipient as good (g2), both see it as bad (b2)
    #   d2 is separated to use the two possibilities for the social norm:
    #       either the donor, human, sees the recipient as good, and the AA as bad (d2_hg_aab_AA_H)
    #       or the donor sees the recipient as bad, and the AA as good (d2_hb_aag_AA_H)
    g2_AA_H = fAllC * rAllC_H * rAllC_AA + fAllD * rAllD_H * rAllD_AA + fDisc * rDisc_H * rDisc_AA
    b2_AA_H = fAllC * (1 - rAllC_H) * (1 - rAllC_AA) + fAllD * (1 - rAllD_H) * (1 - rAllD_AA) + fDisc * (1 - rDisc_H) * (1 - rDisc_AA)
    d2_hg_aab_AA_H = fAllC * rAllC_H * (1 - rAllC_AA) + fAllD * rAllD_H * (1 - rAllD_AA) + fDisc * rDisc_H * (1 - rDisc_AA)
    d2_hb_aag_AA_H = fAllC * (1 - rAllC_H) * rAllC_AA + fAllD * (1 - rAllD_H) * rAllD_AA + fDisc * (1 - rDisc_H) * rDisc_AA

    # reputations of humans by humans
    # these have to account for the fraction of time you interact with the machine too
    drAllC_H = ((1 - interactionsAA) * (rall_H_H * snH_H_H[0] + (1 - rall_H_H) * snH_H_H[2])
                + interactionsAA * (rall_H_AA * snH_H_AA[0] + (1 - rall_H_AA) * snH_H_AA[2]) - rAllC_H)

    drAllD_H = ((1 - interactionsAA) * (rall_H_H * snH_H_H[1] + (1 - rall_H_H) * snH_H_H[3])
                + interactionsAA * (rall_H_AA * snH_H_AA[1] + (1 - rall_H_AA) * snH_H_AA[3]) - rAllD_H)

    drDisc_H = ((1 - interactionsAA) * (g2_H_H * snH_H_H[0] + d2_H_H * (snH_H_H[2] + snH_H_H[1]) + b2_H_H * snH_H_H[3])
                + interactionsAA * (g2_H_AA * snH_H_AA[0] + d2_H_AA * (snH_H_AA[2] + snH_H_AA[1]) + b2_H_AA * snH_H_AA[3]) - rDisc_H)

    # reputations of humans by AA
    # AA only see humans interacting with themselves or with itself. It always thinks of itself as good though
    drAllC_AA = ((1 - interactionsAA) * (rall_AA_H * snAA_H_H[0] + (1 - rall_AA_H) * snAA_H_H[2])
                 + interactionsAA * snAA_H_AA[0] - rAllC_AA)

    drAllD_AA = ((1 - interactionsAA) * (rall_AA_H * snAA_H_H[1] + (1 - rall_AA_H) * snAA_H_H[3])
                 + interactionsAA * snAA_H_AA[1] - rAllD_AA)

    # AA thinks itself is good, human thinks AA is good/bad. Human either cooperates with good or defects with good
    drDisc_AA = ((1 - interactionsAA) * (g2_AA_H * snAA_H_H[0] + d2_hg_aab_AA_H * snAA_H_H[2] + d2_hb_aag_AA_H * snAA_H_H[1] + b2_AA_H * snAA_H_H[3])
                 + interactionsAA * (rAA_H * snAA_H_AA[0] + (1 - rAA_H) * snAA_H_AA[1]) - rDisc_AA)

    # reputations of AA by human
    # an AA gets a good reputation following the social norm snH_AA_H
    # simpler than the above as the AA only interacts with humans
    if stratAA == utils.STRAT_ALLC:
        drAA_H = rall_H_H * snH_AA_H[0] + (1 - rall_H_H) * snH_AA_H[2] - rAA_H
    elif stratAA == utils.STRAT_ALLD:
        drAA_H = rall_H_H * snH_AA_H[1] + (1 - rall_H_H) * snH_AA_H[3] - rAA_H
    else:  # if AA is Disc. Notice the switched sn 1 and 2, due to the human's perspective
        drAA_H = g2_AA_H * snH_AA_H[0] + d2_hg_aab_AA_H * snH_AA_H[1] + d2_hb_aag_AA_H * snH_AA_H[2] + b2_AA_H * snH_AA_H[3] - rAA_H

    return [drAllC_H, drAllD_H, drDisc_H, drAllC_AA, drAllD_AA, drDisc_AA, drAA_H]


# plain newton-raphson with full steps, same as NewtonRaphson() from NonlinearSolve in julia
# scipy's fsolve limits its steps, so for a few states it ends in another solution than newton-raphson
def newton_raphson(function, start: np.ndarray, args: tuple, abstol: float = 3e-13, maxiters: int = 1000) -> np.ndarray:
    x = start.copy()

    for _ in range(maxiters):
        value = np.array(function(x, *args))
        if np.max(np.abs(value)) <= abstol:
            return x

        # our equations are quadratic, so central differences are exact for any step
        # it has to grow with x, otherwise it's lost in the rounding when x is very large
        step = 0.5 * max(1, np.max(np.abs(x)))
        jacobian = np.zeros((len(x), len(x)))
        for i in range(len(x)):
            change = np.zeros(len(x))
            change[i] = step
            jacobian[:, i] = (np.array(function(x + change, *args)) - np.array(function(x - change, *args))) / (2 * step)

        try:
            x = x - np.linalg.solve(jacobian, value)
        except np.linalg.LinAlgError:
            # singular, only happens for some states of norms without errors
            x = x - np.linalg.lstsq(jacobian, value)[0]

    warnings.warn(f"newton_raphson did not converge for {args}")
    return x


@lru_cache(maxsize=None)
def avg_rep(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, sns: tuple, popsize: int, gossipRounds: int) -> tuple:
    average_rep_strat0 = np.full(7, 0.5)  # initial reputation state

    sol = newton_raphson(avg_rep_ode, average_rep_strat0, (fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds))

    return tuple(np.clip(sol, 0, 1).tolist())


# agreement level of private reputations

def agreement_H_H(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, sns: tuple, popsize: int, gossipRounds: int) -> float:
    rAllC, rAllD, rDisc, _, _, _, _ = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    return fAllC * rAllC**2 + fAllD * rAllD**2 + fDisc * rDisc**2 + fAllC * (1 - rAllC)**2 + fAllD * (1 - rAllD)**2 + fDisc * (1 - rDisc)**2


def agreement_H_AA(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, sns: tuple, popsize: int, gossipRounds: int) -> float:
    rAllC_H, rAllD_H, rDisc_H, _, _, _, rAA_H = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    return ((fAllC * rAllC_H + fAllD * rAllD_H + fDisc * rDisc_H) * rAA_H
            + (fAllC * (1 - rAllC_H) + fAllD * (1 - rAllD_H) + fDisc * (1 - rDisc_H)) * (1 - rAA_H))


def disagreement_H_H(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, sns: tuple, popsize: int, gossipRounds: int) -> float:
    rAllC, rAllD, rDisc, _, _, _, _ = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    return 2 * (fAllC * rAllC * (1 - rAllC) + fAllD * rAllD * (1 - rAllD) + fDisc * rDisc * (1 - rDisc))


def disagreement_H_AA(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, sns: tuple, popsize: int, gossipRounds: int) -> float:
    rAllC_H, rAllD_H, rDisc_H, _, _, _, rAA_H = avg_rep(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds)

    return (fAllC * rAllC_H * (1 - rAA_H) + fAllD * rAllD_H * (1 - rAA_H) + fDisc * rDisc_H * (1 - rAA_H)
            + fAllC * (1 - rAllC_H) * rAA_H + fAllD * (1 - rAllD_H) * rAA_H + fDisc * (1 - rDisc_H) * rAA_H)


def agreement_and_disagreement(fAllC: float, fAllD: float, fDisc: float, interactionsAA: float, stratAA: int, sns: tuple, popsize: int, gossipRounds: int) -> tuple:
    # returns all the agreements and disagreements
    return (agreement_H_H(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds),
            disagreement_H_H(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds),
            agreement_H_AA(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds),
            disagreement_H_AA(fAllC, fAllD, fDisc, interactionsAA, stratAA, sns, popsize, gossipRounds))
