# python version of tests.jl
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "followup_paper"))

import punishment_utils as utils
from punishment_reputation import *
from punishment_strategy import *

tolerance = 1e-4
snIS = (1.0, 0.0, 1.0, 0.0)
snSJ = (1.0, 0.0, 0.0, 1.0)
snSS = (1.0, 0.0, 1.0, 1.0)
snSH = (1.0, 0.0, 0.0, 0.0)
snAG = (1.0, 1.0, 1.0, 1.0)
snAB = (0.0, 0.0, 0.0, 0.0)

n_tests = 0


def test(condition: bool):
    global n_tests
    assert condition
    n_tests += 1


def isapprox(a: float, b: float) -> bool:
    return abs(a - b) <= tolerance


def reputation_tests_no_AAs():
    # if everyone is AllC, in IS, everyone is good
    test(isapprox(avg_rep(1.0, 0.0, 0.0, 0.0, 0, (snIS,) * 5, 50, 0)[0], 1.0))

    # if everyone is AllD, in IS, everyone is bad
    test(isapprox(avg_rep(0.0, 1.0, 0.0, 0.0, 0, (snIS,) * 5, 50, 0)[1], 0.0))

    # in a mixed population, in IS, every AllC is good and every AllD is bad
    result = avg_rep(0.2, 0.2, 0.6, 0.0, 0, (snIS,) * 5, 50, 0)
    test(isapprox(result[0], 1.0))
    test(isapprox(result[1], 0.0))

    # in a Disc population, in SJ with errors, reputations without gossip should be around 0.5
    sns = (add_errors_sn(snSJ, 0.02, 0.02),) * 5
    test(0.4 < avg_rep(0.0, 0.0, 1.0, 0.0, 0, sns, 50, 0)[2] < 0.6)

    # in a Disc population, in SJ with errors, reputations with some gossip should follow the values from the article
    test(0.65 < avg_rep(0.0, 0.0, 1.0, 0.0, 0, sns, 50, 20)[2] < 0.75)

    # in a Disc population, in SJ with errors, agreement without gossip should be around 0.5
    test(0.4 < agreement_H_H(0.0, 0.0, 1.0, 0.0, 0, sns, 50, 0) < 0.6)

    # in a mixed population, agreement + disagreement = 1
    result1 = agreement_H_H(0.25, 0.35, 0.4, 0.0, 0, sns, 50, 2)
    result2 = disagreement_H_H(0.25, 0.35, 0.4, 0.0, 0, sns, 50, 2)
    test(isapprox(result1 + result2, 1.0))

    # in a Disc population, in SJ with errors, if everyone gossips a lot, the agreement is very high
    sns = (add_errors_sn(snSJ, 0.01, 0.01),) * 5
    test(agreement_H_H(0.0, 0.0, 1.0, 0.0, 0, sns, 50, 5000000) > 0.95)

    # if everyone is AllD, in IS, and the assessment and execution error is 0.5, half should be good
    sns = (add_errors_sn(snIS, 0.5, 0.5),) * 5
    test(isapprox(avg_rep(0.0, 1.0, 0.0, 0.0, 0, sns, 50, 0)[1], 0.5))

    # no matter the population, in SJ, and the assessment and execution error is 0.5, half should be good
    sns = (add_errors_sn(snSJ, 0.5, 0.5),) * 5
    result = avg_rep(0.3, 0.2, 0.5, 0.0, 0, sns, 50, 0)
    test(isapprox(result[0], 0.5))
    test(isapprox(result[1], 0.5))
    test(isapprox(result[2], 0.5))


def payoff_tests_no_AAs():
    b = 5.0

    # if everyone is AllC, in IS, the average payoff of AllC should be b - c
    test(isapprox(fit_allc(1.0, 0.0, 0.0, 0.0, 0, 0.0, b, (snIS,) * 5, 50, 0), b - 1))

    # if everyone is AllD, in IS, the average payoff of AllD should be 0
    test(isapprox(fit_alld(0.0, 1.0, 0.0, 0.0, 0, 0.0, b, (snIS,) * 5, 50, 0), 0.0))

    # if everyone is Disc, in All Good, the average payoff is b - c
    test(isapprox(fit_disc(0.0, 0.0, 1.0, 0.0, 0, 0.0, b, (snAG,) * 5, 50, 0), b - 1))


def evolutionary_tests_no_AAs():
    sns = (snSJ,) * 5
    pop = 30
    b = 5.0

    # in SJ, without gossip, the cooperation index should be very low
    test(coop_index(sns, 0.0, 0, pop, 0.0, b, 0.01, 0)[0][0] < 0.05)

    # in SJ, without gossip, the average state should be of full defection
    test(avg_state(sns, 0.0, 0, pop, 0.0, b, 0.01, 0)[1] > pop * 0.95)

    # in SJ, with gossip, the average state should no longer be full of defectors
    test(avg_state(sns, 0.0, 0, pop, 0.0, b, 0.01, 30)[1] < 0.6 * pop)

    # without AAs, the cooperation index H_H, _H and All should be the same
    result = coop_index(sns, 0.0, 0, pop, 0.0, b, 0.01, 2)[0]
    test(isapprox(result[0], result[3]))  # coop_H_H and coop_H
    test(isapprox(result[3], result[4]))  # coop_H and coop_All


def evolutionary_tests_with_AAs():
    # in IS, if a mixed population interacts only with robots, and the robots always defect, the payoff of all populations is correct
    args = (0.35, 0.3, 0.35, 1.0, utils.STRAT_ALLD, 0.0, 5.0, (snIS,) * 5, 30, 30)
    test(isapprox(fit_allc(*args), -1.0))  # payoff = -c
    test(isapprox(fit_alld(*args), 0.0))  # payoff = 0
    test(isapprox(fit_disc(*args), 0.0))  # payoff = 0


def evolutionary_tests_on_reputations_with_AAs():
    b = 5.0
    # rAllC_H, rAllD_H, rDisc_H, rAllC_AA, rAllD_AA, rDisc_AA, rAA_H

    # the second time is with errors and gossip, the effect remains
    for gossip, execError in ((0, 0.0), (2, 0.10)):
        # humans think all AAs are good, and AAs think all humans are bad
        result = avg_reputations((snSJ, snAG, snSJ, snAB, snAB), 0.2, utils.STRAT_DISC, 30, execError, b, 0.01, gossip)[0]
        test(isapprox(result[6], 1.0))
        for i in (3, 4, 5):
            test(isapprox(result[i], 0.0))

        # humans think all AAs are bad, and AAs think all humans are good
        result = avg_reputations((snSJ, snAB, snSJ, snAG, snAG), 0.2, utils.STRAT_DISC, 30, execError, b, 0.01, gossip)[0]
        test(isapprox(result[6], 0.0))
        for i in (3, 4, 5):
            test(isapprox(result[i], 1.0))

        # humans think all humans are good (and judge AAs with SS), and AAs judge humans with SS
        result = avg_reputations((snAG, snSS, snAG, snSS, snSS), 0.2, utils.STRAT_DISC, 30, execError, b, 0.01, gossip)[0]
        for i in (0, 1, 2):
            test(isapprox(result[i], 1.0))

    # AAs think all humans are bad, with Disc AAs and with AllC AAs
    for stratAA in (utils.STRAT_DISC, utils.STRAT_ALLC):
        result = avg_reputations((snSJ, snIS, snIS, snAB, snAB), 0.3, stratAA, 100, 0.10, b, 0.01, 2)[0]
        for i in (3, 4, 5):
            test(isapprox(result[i], 0.0))

    # AAs think all humans are good, with Disc AAs and with AllD AAs
    for stratAA in (utils.STRAT_DISC, utils.STRAT_ALLD):
        result = avg_reputations((snSJ, snIS, snIS, snAG, snAG), 0.5, stratAA, 100, 0.23, b, 0.01, 2)[0]
        for i in (3, 4, 5):
            test(isapprox(result[i], 1.0))


if __name__ == "__main__":
    for testset in (reputation_tests_no_AAs, payoff_tests_no_AAs, evolutionary_tests_no_AAs, evolutionary_tests_with_AAs, evolutionary_tests_on_reputations_with_AAs):
        n_tests = 0
        testset()
        print(f"{testset.__name__}: {n_tests} passed")
