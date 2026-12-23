"""Population Dynamics under Indirect Reciprocity (ir_dynamics_with_AAs.nb)."""

from functools import cache
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigs
from scipy.spatial.distance import cdist


# %% Variables

# Image-Score (IS)      (1, 0, 1, 0)
# Simple-Standing (SS)  (1, 0, 1, 1)
# Shunning (SH)         (1, 0, 0, 0)
# Stern-Judging (SJ)    (1, 0, 0, 1)
socialnorm = (1, 0, 0, 0)
simplexFileName = "SH_AA4_"

popsize = 100
sampleSize = 25
fractionOfAAs = 1 / 25
AAsPop = "Disc"

fixedAAstrategy = True
fixedAAreputations = False
fixedAARep = "G"

nAAs = round(popsize * fractionOfAAs)
indexOfAA = 0 if AAsPop == "AllC" else (1 if AAsPop == "AllD" else 2)

errorAssign = 0.01
errorExecut = 0.01
errorAssess = 0.01

strengthOfSelection = 1
mutationChance = 1 / popsize

b = 2
c = 1

allC = (1, 1)
allD = (0, 0)
disc = (1, 0)


def addExecError(strat):
    return (1 - 2 * errorExecut) * strat + errorExecut


allC = tuple(map(addExecError, allC))
allD = tuple(map(addExecError, allD))
disc = tuple(map(addExecError, disc))


def addError(socialn):
    return (1 - 2 * errorAssign) * socialn + errorAssign


socialnorm = tuple(map(addError, socialnorm))


# %% Calculate Reputation Dynamics

@cache
def coopSG(strategy):
    return (1 - errorAssess) * strategy[0] + errorAssess * strategy[1]


@cache
def coopSB(strategy):
    return errorAssess * strategy[0] + (1 - errorAssess) * strategy[1]


@cache
def assignGG(strategy):
    return ((1 - errorAssess) * (coopSG(strategy) * socialnorm[0] + (1 - coopSG(strategy)) * socialnorm[1]) +
            errorAssess * (coopSG(strategy) * socialnorm[2] + (1 - coopSG(strategy)) * socialnorm[3]))


@cache
def assignGB(strategy):
    return (errorAssess * (coopSB(strategy) * socialnorm[0] + (1 - coopSB(strategy)) * socialnorm[1]) +
            (1 - errorAssess) * (coopSB(strategy) * socialnorm[2] + (1 - coopSB(strategy)) * socialnorm[3]))


def commonFactorTPlus(strat, nAllC, gAllC, nAllD, gAllD, gDisc, popsample):
    return ((gAllC + gAllD + gDisc) / (popsample - 1) * assignGG(strat) +
            (popsample - gAllC - gAllD - gDisc - 1) / (popsample - 1) * assignGB(strat))


def commonFactorTMinus(strat, nAllC, gAllC, nAllD, gAllD, gDisc, popsample):
    return ((gAllC + gAllD + gDisc - 1) / (popsample - 1) * (1 - assignGG(strat)) +
            (popsample - gAllC - gAllD - gDisc) / (popsample - 1) * (1 - assignGB(strat)))


def dampFactorPlus(pop, AAs):
    if fixedAAreputations and indexOfAA == pop:
        return 0 if fixedAARep == "G" else AAs
    return 0


def dampFactorMinus(pop, AAs):
    if fixedAAreputations and indexOfAA == pop:
        return 0 if fixedAARep == "B" else AAs
    return 0


def TplusRepAllC(nAllC, gAllC, nAllD, gAllD, gDisc, popsample, AAs):
    return ((nAllC - gAllC - dampFactorPlus(0, AAs)) / popsample *
            commonFactorTPlus(allC, nAllC, gAllC, nAllD, gAllD, gDisc, popsample))


def TminusRepAllC(nAllC, gAllC, nAllD, gAllD, gDisc, popsample, AAs):
    return ((gAllC - dampFactorMinus(0, AAs)) / popsample *
            commonFactorTMinus(allC, nAllC, gAllC, nAllD, gAllD, gDisc, popsample))


def TplusRepAllD(nAllC, gAllC, nAllD, gAllD, gDisc, popsample, AAs):
    return ((nAllD - gAllD - dampFactorPlus(1, AAs)) / popsample *
            commonFactorTPlus(allD, nAllC, gAllC, nAllD, gAllD, gDisc, popsample))


def TminusRepAllD(nAllC, gAllC, nAllD, gAllD, gDisc, popsample, AAs):
    return ((gAllD - dampFactorMinus(1, AAs)) / popsample *
            commonFactorTMinus(allD, nAllC, gAllC, nAllD, gAllD, gDisc, popsample))


def TplusRepDisc(nAllC, gAllC, nAllD, gAllD, gDisc, popsample, AAs):
    return ((popsample - nAllC - nAllD - gDisc - dampFactorPlus(2, AAs)) / popsample *
            commonFactorTPlus(disc, nAllC, gAllC, nAllD, gAllD, gDisc, popsample))


def TminusRepDisc(nAllC, gAllC, nAllD, gAllD, gDisc, popsample, AAs):
    return ((gDisc - dampFactorMinus(2, AAs)) / popsample *
            commonFactorTMinus(disc, nAllC, gAllC, nAllD, gAllD, gDisc, popsample))


def TequalsRep(nAllC, gAllC, nAllD, gAllD, gDisc, popsample, AAs):
    args = (nAllC, gAllC, nAllD, gAllD, gDisc, popsample, AAs)
    return (1 - TplusRepAllC(*args) - TminusRepAllC(*args) - TplusRepAllD(*args)
            - TminusRepAllD(*args) - TplusRepDisc(*args) - TminusRepDisc(*args))


def getPopNumber(nAllC, nAllD, popsample):
    return (nAllC, nAllD, popsample - nAllC - nAllD)[indexOfAA]


def getStates(nAllC, nAllD, popsample):
    return [(i, j, k) for i in range(nAllC + 1) for j in range(nAllD + 1)
            for k in range(popsample - nAllC - nAllD + 1)]


def getFilteredRepStates(nAllC, nAllD, popsample, AAs):
    states = getStates(nAllC, nAllD, popsample)
    if not fixedAAreputations:
        return states
    n = getPopNumber(nAllC, nAllD, popsample)
    return [s for s in states if (fixedAARep == "G" and s[indexOfAA] >= AAs)
            or (fixedAARep == "B" and n - s[indexOfAA] >= AAs)]


def posOfState(states, state):
    return states.index(state)


def stationaryDistribution(transitionMatrix):
    # Eigenvectors[Transpose[...], 1, Method -> {"Arnoldi", "Criteria" -> "RealPart"}]
    matrix = transitionMatrix.T.tocsr()
    if matrix.shape[0] <= 2:  # ARPACK requires k < N - 1.
        values, vectors = np.linalg.eig(matrix.toarray())
        largestVec = vectors[:, np.argmax(values.real)]
    else:
        _, vectors = eigs(matrix, k=1, which="LR", v0=np.ones(matrix.shape[0]))
        largestVec = vectors[:, 0]
    return np.abs(largestVec) / np.abs(largestVec).sum()


def CalculateStationaryDistRep(nAllC, nAllD, popsample, AAs):
    states = getFilteredRepStates(nAllC, nAllD, popsample, AAs)
    positions = {state: pos for pos, state in enumerate(states)}
    transitionMatrix = lil_matrix((len(states), len(states)))

    for row, (i, j, k) in enumerate(states):
        args = (nAllC, i, nAllD, j, k, popsample, AAs)
        t1 = t2 = t3 = t4 = t5 = t6 = 0
        if (i + 1, j, k) in positions:
            t1 = TplusRepAllC(*args)
            transitionMatrix[row, positions[i + 1, j, k]] = t1
        if (i - 1, j, k) in positions:
            t2 = TminusRepAllC(*args)
            transitionMatrix[row, positions[i - 1, j, k]] = t2
        if (i, j + 1, k) in positions:
            t3 = TplusRepAllD(*args)
            transitionMatrix[row, positions[i, j + 1, k]] = t3
        if (i, j - 1, k) in positions:
            t4 = TminusRepAllD(*args)
            transitionMatrix[row, positions[i, j - 1, k]] = t4
        if (i, j, k + 1) in positions:
            t5 = TplusRepDisc(*args)
            transitionMatrix[row, positions[i, j, k + 1]] = t5
        if (i, j, k - 1) in positions:
            t6 = TminusRepDisc(*args)
            transitionMatrix[row, positions[i, j, k - 1]] = t6
        transitionMatrix[row, row] = 1 - t1 - t2 - t3 - t4 - t5 - t6

    return stationaryDistribution(transitionMatrix)


@cache
def AverageRepStateScaled(nAllC, nAllD, popsample, AAs):
    states = getFilteredRepStates(nAllC, nAllD, sampleSize, AAs)
    statDist = CalculateStationaryDistRep(nAllC, nAllD, sampleSize, AAs)
    return statDist @ np.asarray(states)


@cache
def AverageRepState(nAllC, nAllD):
    populationRatio = sampleSize / popsize
    newNAAs = round(nAAs * populationRatio)
    newNAllC = round(nAllC * populationRatio)
    newNAllD = round(nAllD * populationRatio)
    if sampleSize - newNAllC - newNAllD < 0:
        if newNAllC > newNAllD:
            newNAllC -= 1
        else:
            newNAllD -= 1

    nDisc = popsize - nAllC - nAllD
    allCRatio = 1 if nAllC == 0 else newNAllC / nAllC
    allDRatio = 1 if nAllD == 0 else newNAllD / nAllD
    discRatio = 1 if nDisc == 0 else (sampleSize - newNAllC - newNAllD) / nDisc
    result = AverageRepStateScaled(newNAllC, newNAllD, sampleSize, newNAAs)
    # The notebook replaces Indeterminate (0/0 after downsampling) with zero.
    with np.errstate(invalid="ignore"):
        result = result / (allCRatio, allDRatio, discRatio)
    result[np.isnan(result)] = 0
    return result


# %% Calculate Strategy Dynamics

def AllCReceives(nAllC, gAllC, nAllD, gAllD, gDisc):
    nDisc = popsize - nAllC - nAllD
    receivesGood = ((nAllC - 1) / (popsize - 1) * coopSG(allC) +
                    nAllD / (popsize - 1) * coopSG(allD) +
                    nDisc / (popsize - 1) * coopSG(disc))
    receivesBad = ((nAllC - 1) / (popsize - 1) * coopSB(allC) +
                    nAllD / (popsize - 1) * coopSB(allD) +
                    nDisc / (popsize - 1) * coopSB(disc))
    return gAllC / nAllC * receivesGood + (nAllC - gAllC) / nAllC * receivesBad


def AllDReceives(nAllC, gAllC, nAllD, gAllD, gDisc):
    nDisc = popsize - nAllC - nAllD
    receivesGood = (nAllC / (popsize - 1) * coopSG(allC) +
                    (nAllD - 1) / (popsize - 1) * coopSG(allD) +
                    nDisc / (popsize - 1) * coopSG(disc))
    receivesBad = (nAllC / (popsize - 1) * coopSB(allC) +
                    (nAllD - 1) / (popsize - 1) * coopSB(allD) +
                    nDisc / (popsize - 1) * coopSB(disc))
    return gAllD / nAllD * receivesGood + (nAllD - gAllD) / nAllD * receivesBad


def DiscReceives(nAllC, gAllC, nAllD, gAllD, gDisc):
    nDisc = popsize - nAllC - nAllD
    receivesGood = (nAllC / (popsize - 1) * coopSG(allC) +
                    nAllD / (popsize - 1) * coopSG(allD) +
                    (nDisc - 1) / (popsize - 1) * coopSG(disc))
    receivesBad = (nAllC / (popsize - 1) * coopSB(allC) +
                    nAllD / (popsize - 1) * coopSB(allD) +
                    (nDisc - 1) / (popsize - 1) * coopSB(disc))
    return gDisc / nDisc * receivesGood + (nDisc - gDisc) / nDisc * receivesBad


def AllCDonates(nAllC, gAllC, nAllD, gAllD, gDisc):
    if nAllC == 0:
        return 0
    good = gAllC + gAllD + gDisc
    return (gAllC / nAllC * ((good - 1) / (popsize - 1) * coopSG(allC) +
                              (popsize - good) / (popsize - 1) * coopSB(allC)) +
            (nAllC - gAllC) / nAllC * (good / (popsize - 1) * coopSG(allC) +
                                         (popsize - good - 1) / (popsize - 1) * coopSB(allC)))


def AllDDonates(nAllC, gAllC, nAllD, gAllD, gDisc):
    if nAllD == 0:
        return 0
    good = gAllC + gAllD + gDisc
    return (gAllD / nAllD * ((good - 1) / (popsize - 1) * coopSG(allD) +
                              (popsize - good) / (popsize - 1) * coopSB(allD)) +
            (nAllD - gAllD) / nAllD * (good / (popsize - 1) * coopSG(allD) +
                                         (popsize - good - 1) / (popsize - 1) * coopSB(allD)))


def DiscDonates(nAllC, gAllC, nAllD, gAllD, gDisc):
    nDisc = popsize - nAllC - nAllD
    if nDisc == 0:
        return 0
    good = gAllC + gAllD + gDisc
    return (gDisc / nDisc * ((good - 1) / (popsize - 1) * coopSG(disc) +
                              (popsize - good) / (popsize - 1) * coopSB(disc)) +
            (nDisc - gDisc) / nDisc * (good / (popsize - 1) * coopSG(disc) +
                                         (popsize - good - 1) / (popsize - 1) * coopSB(disc)))


def fitAllC(nAllC, gAllC, nAllD, gAllD, gDisc):
    if nAllC == 0:
        return 0
    return (b * AllCReceives(nAllC, gAllC, nAllD, gAllD, gDisc) -
            c * AllCDonates(nAllC, gAllC, nAllD, gAllD, gDisc))


def fitAllD(nAllC, gAllC, nAllD, gAllD, gDisc):
    if nAllD == 0:
        return 0
    return (b * AllDReceives(nAllC, gAllC, nAllD, gAllD, gDisc) -
            c * AllDDonates(nAllC, gAllC, nAllD, gAllD, gDisc))


def fitDisc(nAllC, gAllC, nAllD, gAllD, gDisc):
    if popsize - nAllC - nAllD == 0:
        return 0
    return (b * DiscReceives(nAllC, gAllC, nAllD, gAllD, gDisc) -
            c * DiscDonates(nAllC, gAllC, nAllD, gAllD, gDisc))


@cache
def avgFitnessAllC(nAllC, nAllD):
    gAllC, gAllD, gDisc = AverageRepState(nAllC, nAllD)
    return fitAllC(nAllC, gAllC, nAllD, gAllD, gDisc)


@cache
def avgFitnessAllD(nAllC, nAllD):
    gAllC, gAllD, gDisc = AverageRepState(nAllC, nAllD)
    return fitAllD(nAllC, gAllC, nAllD, gAllD, gDisc)


@cache
def avgFitnessDisc(nAllC, nAllD):
    gAllC, gAllD, gDisc = AverageRepState(nAllC, nAllD)
    return fitDisc(nAllC, gAllC, nAllD, gAllD, gDisc)


def pImit(fA, fB):
    return (1 + np.exp(-strengthOfSelection * (fB - fA))) ** -1


def dampFactorAllC(nAllC, nAllD):
    if indexOfAA == 0 and fixedAAstrategy:
        if nAllC < nAAs:
            return 0
        return 1 if nAllC == 0 else (nAllC - nAAs) / nAllC
    return 1


def dampFactorAllD(nAllC, nAllD):
    if indexOfAA == 1 and fixedAAstrategy:
        if nAllD < nAAs:
            return 0
        return 1 if nAllD == 0 else (nAllD - nAAs) / nAllD
    return 1


def dampFactorDisc(nAllC, nAllD):
    nDisc = popsize - nAllC - nAllD
    if indexOfAA == 2 and fixedAAstrategy:
        if nDisc < nAAs:
            return 0
        return 1 if nDisc == 0 else (nDisc - nAAs) / nDisc
    return 1


# All six imitation terms use popsize - 1 in the Mathematica notebook.
@cache
def TAllDAllC(nAllC, nAllD):
    return dampFactorAllD(nAllC, nAllD) * (
        (1 - mutationChance) * (nAllD / popsize) * (nAllC / (popsize - 1)) *
        pImit(avgFitnessAllD(nAllC, nAllD), avgFitnessAllC(nAllC, nAllD)) +
        mutationChance * (nAllD / (2 * popsize))
    )


@cache
def TDiscAllC(nAllC, nAllD):
    nDisc = popsize - nAllC - nAllD
    return dampFactorDisc(nAllC, nAllD) * (
        (1 - mutationChance) * (nDisc / popsize) * (nAllC / (popsize - 1)) *
        pImit(avgFitnessDisc(nAllC, nAllD), avgFitnessAllC(nAllC, nAllD)) +
        mutationChance * (nDisc / (2 * popsize))
    )


@cache
def TAllCAllD(nAllC, nAllD):
    return dampFactorAllC(nAllC, nAllD) * (
        (1 - mutationChance) * (nAllC / popsize) * (nAllD / (popsize - 1)) *
        pImit(avgFitnessAllC(nAllC, nAllD), avgFitnessAllD(nAllC, nAllD)) +
        mutationChance * (nAllC / (2 * popsize))
    )


@cache
def TDiscAllD(nAllC, nAllD):
    nDisc = popsize - nAllC - nAllD
    return dampFactorDisc(nAllC, nAllD) * (
        (1 - mutationChance) * (nDisc / popsize) * (nAllD / (popsize - 1)) *
        pImit(avgFitnessDisc(nAllC, nAllD), avgFitnessAllD(nAllC, nAllD)) +
        mutationChance * (nDisc / (2 * popsize))
    )


@cache
def TAllCDisc(nAllC, nAllD):
    nDisc = popsize - nAllC - nAllD
    return dampFactorAllC(nAllC, nAllD) * (
        (1 - mutationChance) * (nAllC / popsize) * (nDisc / (popsize - 1)) *
        pImit(avgFitnessAllC(nAllC, nAllD), avgFitnessDisc(nAllC, nAllD)) +
        mutationChance * (nAllC / (2 * popsize))
    )


@cache
def TAllDDisc(nAllC, nAllD):
    nDisc = popsize - nAllC - nAllD
    return dampFactorAllD(nAllC, nAllD) * (
        (1 - mutationChance) * (nAllD / popsize) * (nDisc / (popsize - 1)) *
        pImit(avgFitnessAllD(nAllC, nAllD), avgFitnessDisc(nAllC, nAllD)) +
        mutationChance * (nAllD / (2 * popsize))
    )


def TplusStratAllC(nAllC, nAllD):
    return TAllDAllC(nAllC, nAllD) + TDiscAllC(nAllC, nAllD)


def TminusStratAllC(nAllC, nAllD):
    return TAllCAllD(nAllC, nAllD) + TAllCDisc(nAllC, nAllD)


def TplusStratAllD(nAllC, nAllD):
    return TAllCAllD(nAllC, nAllD) + TDiscAllD(nAllC, nAllD)


def TminusStratAllD(nAllC, nAllD):
    return TAllDAllC(nAllC, nAllD) + TAllDDisc(nAllC, nAllD)


def TplusStratDisc(nAllC, nAllD):
    return TAllDDisc(nAllC, nAllD) + TAllCDisc(nAllC, nAllD)


def TminusStratDisc(nAllC, nAllD):
    return TDiscAllD(nAllC, nAllD) + TDiscAllC(nAllC, nAllD)


def SelectionGradient(nAllC, nAllD):
    return (TplusStratAllC(nAllC, nAllD) - TminusStratAllC(nAllC, nAllD),
            TplusStratAllD(nAllC, nAllD) - TminusStratAllD(nAllC, nAllD))


def SelectionGradient3D(nAllC, nAllD):
    return (*SelectionGradient(nAllC, nAllD),
            TplusStratDisc(nAllC, nAllD) - TminusStratDisc(nAllC, nAllD))


# %% Stationary Distribution And Other Statistics

allStates = [(i, j, popsize - i - j) for i in range(popsize + 1) for j in range(popsize - i + 1)]
allAAstates = [s for s in allStates if not fixedAAstrategy or s[indexOfAA] >= nAAs]
positions = {state: pos for pos, state in enumerate(allAAstates)}


def StationaryDistStrategy():
    transitionMatrix = lil_matrix((len(allAAstates), len(allAAstates)))
    for row, (i, j, k) in enumerate(allAAstates):
        t1 = t2 = t3 = t4 = t5 = t6 = 0
        # The filtered state list excludes changes of strategy by fixed AAs.
        if (i + 1, j - 1, k) in positions:
            t1 = TAllDAllC(i, j)
            transitionMatrix[row, positions[i + 1, j - 1, k]] = t1
        if (i + 1, j, k - 1) in positions:
            t2 = TDiscAllC(i, j)
            transitionMatrix[row, positions[i + 1, j, k - 1]] = t2
        if (i - 1, j + 1, k) in positions:
            t3 = TAllCAllD(i, j)
            transitionMatrix[row, positions[i - 1, j + 1, k]] = t3
        if (i - 1, j, k + 1) in positions:
            t4 = TAllCDisc(i, j)
            transitionMatrix[row, positions[i - 1, j, k + 1]] = t4
        if (i, j + 1, k - 1) in positions:
            t5 = TDiscAllD(i, j)
            transitionMatrix[row, positions[i, j + 1, k - 1]] = t5
        if (i, j - 1, k + 1) in positions:
            t6 = TAllDDisc(i, j)
            transitionMatrix[row, positions[i, j - 1, k + 1]] = t6
        transitionMatrix[row, row] = 1 - t1 - t2 - t3 - t4 - t5 - t6

    transitionMatrix = transitionMatrix.tocsr()
    transitionMatrix = transitionMatrix.multiply(1 / transitionMatrix.sum(axis=1))
    return stationaryDistribution(transitionMatrix)


def averageRepAtStratState(nAllC, nAllD):
    repLevels = AverageRepState(nAllC, nAllD)
    return sum(repLevels) / popsize


def avgCoopAllC(nAllC, nAllD):
    gAllC, gAllD, gDisc = AverageRepState(nAllC, nAllD)
    return AllCDonates(nAllC, gAllC, nAllD, gAllD, gDisc)


def avgCoopAllD(nAllC, nAllD):
    gAllC, gAllD, gDisc = AverageRepState(nAllC, nAllD)
    return AllDDonates(nAllC, gAllC, nAllD, gAllD, gDisc)


def avgCoopDisc(nAllC, nAllD):
    gAllC, gAllD, gDisc = AverageRepState(nAllC, nAllD)
    return DiscDonates(nAllC, gAllC, nAllD, gAllD, gDisc)


def coopLevelsAtStratState(nAllC, nAllD):
    return avgCoopAllC(nAllC, nAllD), avgCoopAllD(nAllC, nAllD), avgCoopDisc(nAllC, nAllD)


def averageCoopAtStratState(nAllC, nAllD):
    coopLevels = coopLevelsAtStratState(nAllC, nAllD)
    return (coopLevels[0] * nAllC + coopLevels[1] * nAllD + coopLevels[2] * (popsize - nAllC - nAllD)) / popsize


# %% Plot 2D with Gradients, Stationary Distribution of strategies, Reputation and Cooperation

popSizeForPlot = sampleSize
sampleStates = [(i, j, popSizeForPlot - i - j) for i in range(popSizeForPlot + 1)
                for j in range(popSizeForPlot - i + 1)]
possibleStratStates = [tuple(round(n * popsize / popSizeForPlot) for n in state) for state in sampleStates]
possibleStates = [(i, j) for i, j, k in possibleStratStates]
validStates = [(i, j) for i, j in possibleStates if i > 0 and j > 0 and popsize - i - j > 0]

possibleStratStates = [(i, j, k) for i, j, k in possibleStratStates if (i, j, popsize - i - j) in positions]
possibleAAstates = [(i, j) for i, j, k in possibleStratStates]
notpossibleAAstates = [(i, j) for i, j in possibleStates if getPopNumber(i, j, popsize) < nAAs]
validAAstates = [(i, j) for i, j in validStates if (i, j, popsize - i - j) in positions]
notvalidAAstates = [(i, j) for i, j in validStates if getPopNumber(i, j, popsize) < nAAs]


def simplexValues(statDist):
    gradients = np.array([SelectionGradient(i, j) for i, j in possibleAAstates])
    reputations = np.array([averageRepAtStratState(i, j) for i, j in possibleAAstates])
    cooperation = np.array([averageCoopAtStratState(i, j) for i, j in possibleAAstates])

    # Nearest on the three strategy counts, before projection onto the triangle.
    # Take the first point in table order when several points are equally close.
    nearestPoints = cdist(allAAstates, possibleStratStates, metric="sqeuclidean").argmin(axis=1)
    stationary = np.bincount(nearestPoints, weights=statDist, minlength=len(possibleStratStates))
    return gradients, reputations, cooperation, stationary


# %% Cooperation Index

def sumCoop(allc, alld, statDist):
    nDisc = popsize - allc - alld
    return statDist[positions[allc, alld, nDisc]] * (
        avgCoopAllC(allc, alld) * (allc / popsize) +
        avgCoopAllD(allc, alld) * (alld / popsize) +
        avgCoopDisc(allc, alld) * (nDisc / popsize)
    )


def coopIndex(statDist):
    return sum(sumCoop(i, j, statDist) for i, j, k in allAAstates)


if __name__ == "__main__":
    from simplex_plots import plotSimplexes

    folder = Path("Plots") / "FinalSimplexes"
    folder.mkdir(parents=True, exist_ok=True)

    statDist = StationaryDistStrategy()
    gradients, reputations, cooperation, stationary = simplexValues(statDist)
    plotSimplexes(folder, simplexFileName, popsize, popSizeForPlot, possibleAAstates,
                  notpossibleAAstates if fixedAAstrategy else [], gradients, reputations, cooperation, stationary)

    result = coopIndex(statDist)
    print(result)
    (folder / (simplexFileName + "coop.txt")).write_text(str(result) + "\n", encoding="utf-8")
