# Writes reference values from the authors' unmodified reputation.jl, strategy.jl and utils.jl.
# usage: julia punishment_reference.jl <authors' folder> <output folder> points|averages|tests
# NonlinearSolve, ArnoldiMethod and Memoization are replaced by the small versions below, so no
# packages have to be installed. The model code is from the authors, only the solvers are not.

module Memoization
    const caches = Dict{Symbol,Dict{Any,Any}}()
    empty_all_caches!() = foreach(empty!, values(caches))
    macro memoize(ex)
        signature = ex.args[1].head == :(::) ? ex.args[1].args[1] : ex.args[1]
        name = signature.args[1]
        arguments = [a isa Expr ? a.args[1] : a for a in signature.args[2:end]]
        original = Symbol(name, "_original")
        signature.args[1] = original
        cache = get!(caches, name, Dict{Any,Any}())
        esc(quote
            $ex
            $name($(arguments...)) = get!(() -> $original($(arguments...)), $cache, ($(arguments...),))
        end)
    end
    export @memoize
end

module NonlinearSolve
    using LinearAlgebra
    struct NewtonRaphson end
    struct NonlinearProblem; f!; u0; p; end
    function solve(prob::NonlinearProblem, ::NewtonRaphson)
        u, n = copy(prob.u0), length(prob.u0)
        f(x) = (out = zeros(n); prob.f!(out, x, prob.p); out)
        for _ in 1:1000
            value = f(u)
            maximum(abs, value) <= 3e-13 && return (u=u,)
            h = 0.5 * max(1, maximum(abs, u))
            J = zeros(n, n)
            for i in 1:n
                d = zeros(n); d[i] = h
                J[:, i] = (f(u + d) - f(u - d)) / 2h  # exact, the equations are quadratic
            end
            # least squares when it is singular, only happens for some states of norms without errors
            u -= issuccess(lu(J, check=false)) ? J \ value : qr(J, ColumnNorm()) \ value
        end
        error("newton did not converge")
    end
    export NewtonRaphson, NonlinearProblem, solve
end

module ArnoldiMethod
    using SparseArrays, LinearAlgebra
    # eigenvector of eigenvalue 1, from (A - I) x = 0 with the last equation replaced by sum(x) = 1
    function partialschur(A; nev, which, tol)
        M = sparse(A) - I
        n = size(M, 1)
        M = vcat(M[1:n-1, :], sparse(ones(1, n)))
        return (Q=reshape(M \ [zeros(n - 1); 1.0], n, 1),), nothing
    end
    export partialschur
end

# "using X" in the authors' files looks for a package, so point it to the modules above
function include_authors(path)
    include(path) do ex
        fix(e) = e
        fix(e::Expr) = e.head == :using && e.args[1].head == :. && e.args[1].args[1] in (:Memoization, :NonlinearSolve, :ArnoldiMethod) ?
            Expr(:using, Expr(:., :Main, e.args[1].args[1])) :
            e.head == :call && e.args[1] == :include ? :(Main.include_authors(joinpath($(dirname(path)), $(e.args[2])))) :
            Expr(e.head, map(fix, e.args)...)
        fix(ex)
    end
end

const OUT = ARGS[2]
include_authors(joinpath(abspath(ARGS[1]), ARGS[3] == "tests" ? "tests.jl" : "strategy.jl"))

if ARGS[3] != "tests"
    err(sn) = add_errors_sn(sn, 0.01, 0.01)
    IS, SJ, SH, SS = err(utils.snIS_noerrors), err(utils.snSJ_noerrors), err(utils.snSH_noerrors), err(utils.snSS_noerrors)
    AG, AB = Float64.(utils.snAG), Float64.(utils.snAB)
    const NORMS = ["IS"=>fill(IS,5), "SJ"=>fill(SJ,5), "SH"=>fill(SH,5), "SS"=>fill(SS,5), "AG"=>fill(AG,5), "AB"=>fill(AB,5), "MIX"=>[SJ,IS,SS,SH,IS]]
end

if ARGS[3] == "points"
    open(joinpath(OUT, "punishment_points.csv"), "w") do f
        println(f, "norm,tau,stratAA,imitAAs,gossip,allC,allD,", join(["rep$i" for i in 1:7], ","), ",", join(["ag$i" for i in 1:4], ","), ",",
                join(["fit$i" for i in 1:4], ","), ",", join(["grad$i" for i in 1:3], ","), ",", join(["coop$i" for i in 1:5], ","), ",grad_disc_alld")
        Z, e, b, mu = 100, 0.01, 3.0, 0.01
        for (label, sns) in NORMS, tau in (0.0, 0.02, 0.5, 0.9), strat in 0:2, imit in (false, true), gossip in (0, 20),
            (c, d) in ((0,0), (100,0), (0,100), (33,33), (10,10), (5,60), (60,5), (0,50))
            k = Z - c - d
            rep = avg_rep(c/Z, d/Z, k/Z, tau, strat, sns, Z, gossip)
            ag = agreement_and_disagreement(c/Z, d/Z, k/Z, tau, strat, sns, Z, gossip)
            fit = all_fitness(c, d, sns, tau, strat, Z, e, b, gossip)
            grad = gradient_of_selection_at_state(c, d, k, sns, tau, strat, Z, e, b, mu, gossip, imit)
            coop = coop_at_state(c, d, k, sns, tau, strat, Z, e, b, mu, gossip, imit)
            println(f, join([label, tau, strat, imit, gossip, c, d, rep..., ag..., fit..., grad..., coop..., grad_disc_alld(c, d, sns, tau, strat, Z, e, b, gossip, mu, imit)], ","))
        end
    end
elseif ARGS[3] == "averages"
    open(joinpath(OUT, "punishment_averages.csv"), "w") do f
        println(f, "norm,tau,stratAA,imitAAs,popsize,", join(["coop$i" for i in 1:5], ","), ",", join(["rep$i" for i in 1:7], ","), ",nAllC,nAllD,nDisc,", join(["ag$i" for i in 1:4], ","))
        settings = [(l, s, t, a, i, 30) for (l, s) in NORMS for t in (0.0, 0.1, 0.5) for a in 0:2 for i in (false, true)]
        append!(settings, [(l, s, t, 2, false, 100) for (l, s) in NORMS for t in (0.0, 0.1)])  # settings of stats.jl
        for (label, sns, tau, strat, imit, Z) in settings
            coop, rep, _, state, ag, _ = get_all_data(sns, tau, strat, Z, 0.01, 3.0, 1/Z, 0, imit)
            println(f, join([label, tau, strat, imit, Z, coop[1]..., rep[1]..., state..., ag[1]...], ","))
            Memoization.empty_all_caches!()
        end
    end
end
