# PRAS risk-at-candidate verification, not the native capacity-credit root solver.
# Runtime qualification pending. Same pinned 0.9.0 API as Phase C.
using PRAS, DelimitedFiles, Dates
out=ARGS[1]; samples=length(ARGS)>1 ? parse(Int,ARGS[2]) : 4096
exchange=joinpath(out,"exchange")
readcsv(name)=readdlm(joinpath(exchange,name),',',Any;header=true)[1]
units=readcsv("units.csv"); wind=vec(Int.(readcsv("wind400.csv")))
cases=readdlm(joinpath(out,"pras_cases.csv"),',',Any;header=true)[1]
N=length(wind); @assert N==8784
T=Hour; L=1; P=MW; E=MWh
stamp=DateTime(2020,1,1):Hour(1):DateTime(2020,12,31,23)
prob(f,r)=begin q=f/(f+r); m=-expm1(-(f+r)); (q*m,(1-q)*m) end
function model(scale,kind,shift)
    data=Int.(readcsv("rounded_$(round(Int,scale*100)).csv"))
    demand=vec(sum(data[:,1:3],dims=2)).+shift; renew=vec(sum(data[:,4:6],dims=2))
    @assert minimum(demand)>=0
    names=String[]; cats=String[]; capacities=Vector{Vector{Int}}(); f=Float64[]; r=Float64[]
    for i in axes(units,1)
        push!(names,string(units[i,1]));push!(cats,"conventional");push!(capacities,fill(Int(units[i,3]),N))
        x,y=prob(1/Float64(units[i,4]),1/Float64(units[i,5]));push!(f,x);push!(r,y)
    end
    push!(names,"profile");push!(cats,"deterministic-profile");push!(capacities,renew);push!(f,0.);push!(r,1.)
    # Keep an extra unit in each case for matched seed structure. A stochastic
    # 400 MW unit uses explicit 450/50 h MTTF/MTTR (stationary FOR 0.1).
    push!(names,"candidate");push!(cats,"capacity-test");push!(capacities,kind=="wind400" ? wind : fill(kind=="base" ? 0 : 400,N))
    x,y=kind=="outage400" ? prob(1/450,1/50) : (0.,1.);push!(f,x);push!(r,y)
    gens=Generators{N,L,T,P}(names,cats,Matrix(permutedims(hcat(capacities...))),repeat(f,1,N),repeat(r,1,N))
    SystemModel(gens,Storages{N,L,T,P,E}(),GeneratorStorages{N,L,T,P,E}(),stamp,demand)
end
cache=Dict{Tuple{Float64,String,Int},NTuple{4,Float64}}()
open(joinpath(out,"pras_capacity_results.csv"),"w") do io
    println(io,"scale,resource,case,model,load_shift_mw,exact_eue,exact_lole,samples,eue,eue_se,lole,lole_se")
    for i in axes(cases,1)
        scale=Float64(cases[i,1]); kind=string(cases[i,4]); shift=Int(cases[i,5]); key=(scale,kind,shift)
        vals=get!(cache,key) do
            sf,=assess(model(scale,kind,shift),SequentialMonteCarlo(samples=samples,seed=650710),Shortfall())
            e=EUE(sf);h=LOLE(sf);(Float64(val(e)),Float64(stderror(e)),Float64(val(h)),Float64(stderror(h)))
        end
        row=join(vcat(collect(cases[i,:]),samples,collect(vals)),",");println(io,row);flush(io);println(row)
    end
end
