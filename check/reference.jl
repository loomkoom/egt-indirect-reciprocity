# Writes reference values from the authors' unmodified model files.
# usage: julia reference.jl <authors' folder> <output folder> points|FSA|G|B
include(joinpath(ARGS[1], "strategy_dynamics.jl"))

const e = 0.01f0
const Z, ZS, B, MU, SOS = 100, 25, 2.0f0, 0.01f0, 1.0f0
const NORMS = ["IS"=>[1,0,1,0], "SS"=>[1,0,1,1], "SH"=>[1,0,0,0], "SJ"=>[1,0,0,1], "AG"=>[1,1,1,1]]
const AGENTS = Dict("FSA"=>(false,"G"), "G"=>(true,"G"), "B"=>(true,"B"))
const POINTS = [(0,0),(50,50),(2,0),(34,33),(100,0),(0,100),(0,50),(50,0),(10,70),(70,10),(1,1),(3,90),(40,39)]

if ARGS[3] == "points"
    open(joinpath(ARGS[2], "points.csv"), "w") do f
        println(f, "agents,norm,A,allC,allD,g_allC,g_allD,g_disc,fit_allC,fit_allD,fit_disc,DC,PC,CD,PD,CP,DP,grad_noimit")
        for ag in ("FSA","G","B"), (label, raw) in NORMS, A in (0,4,20), (c,d) in POINTS
            Z-c-d >= A || continue
            fr, r = AGENTS[ag]
            norm = utils.make_social_norm_error(raw, e)
            rep = get_average_rep_state(c, d, norm, A, 2, e, e, fr, r, Z, ZS)
            fit = [g(c, d, norm, A, 2, e, e, fr, r, Z, ZS, B) for g in (avg_fitness_all_c, avg_fitness_all_d, avg_fitness_disc)]
            t = [g(c, d, norm, A, 2, e, e, fr, r, Z, ZS, true, B, MU, SOS) for g in (t_all_d_all_c, t_disc_all_c, t_all_c_all_d, t_disc_all_d, t_all_c_disc, t_all_d_disc)]
            grad = grad_disc_alld(c, d, norm, A, 2, e, e, fr, r, Z, ZS, false, B, MU, SOS)
            println(f, join([ag, label, A, c, d, rep..., fit..., t..., grad], ","))
        end
    end
else
    fr, r = AGENTS[ARGS[3]]
    open(joinpath(ARGS[2], "coop_index_$(ARGS[3]).csv"), "w") do f
        println(f, "agents,norm,A,coop_index")
        for (label, raw) in NORMS
            for A in (0,4,8,20,40,60)
                println(f, join([ARGS[3], label, A, coop_index(utils.make_social_norm_error(raw, e), A, 2, e, e, fr, r, Z, ZS, true, B, MU, SOS)], ","))
            end
            Memoization.empty_all_caches!()
        end
    end
end
