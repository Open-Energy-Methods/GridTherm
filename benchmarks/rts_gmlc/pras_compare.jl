# External qualification; requires Julia and PRAS. Not run in authoring environment.
# Usage: julia --project=benchmarks/rts_gmlc -t auto benchmarks/rts_gmlc/pras_compare.jl external_benchmarks/rts_v070c 1024
using PRAS, DelimitedFiles, Dates
out = ARGS[1]; samples = length(ARGS)>1 ? parse(Int,ARGS[2]) : 1024
exchange = joinpath(out,"exchange")
readcsv(name) = readdlm(joinpath(exchange,name), ',', Any; header=true)[1]
profiles = Float64.(readcsv("profiles.csv")); units=readcsv("units.csv"); ties=readcsv("ties.csv")
N=size(profiles,1); @assert N==8784
T=Hour; L=1; P=MW; E=MWh
stamp=DateTime(2020,1,1):Hour(1):DateTime(2020,12,31,23)
prob(f,r)=begin q=f/(f+r); m=-expm1(-(f+r)); (q*m,(1-q)*m) end
function model(scale, copper)
    rounded=Int.(readcsv("rounded_$(round(Int,scale*100)).csv"))
    demand=rounded[:,1:3]; renew=rounded[:,4:6];
    names=String[]; cats=String[]; capacities=Vector{Vector{Int}}(); f=Float64[]; r=Float64[]; ranges=UnitRange{Int}[]
    nr=copper ? 1 : 3
    for a in 1:nr
        start=length(names)+1
        for i in axes(units,1)
            if copper || Int(units[i,2])==a-1
                push!(names,string(units[i,1])); push!(cats,"conventional"); push!(capacities,fill(Int(units[i,3]),N))
                x,y=prob(1/Float64(units[i,4]),1/Float64(units[i,5])); push!(f,x);push!(r,y)
            end
        end
        push!(names,"profile-$a");push!(cats,"deterministic-profile");push!(capacities,copper ? vec(sum(renew,dims=2)) : renew[:,a]);push!(f,0.0);push!(r,1.0)
        push!(ranges,start:length(names))
    end
    gens=Generators{N,L,T,P}(names,cats,Matrix(permutedims(hcat(capacities...))),repeat(f,1,N),repeat(r,1,N))
    stores=Storages{N,L,T,P,E}(); hybrids=GeneratorStorages{N,L,T,P,E}()
    if copper
        return SystemModel(gens,stores,hybrids,stamp,vec(sum(demand,dims=2)))
    end
    regions=Regions{N,P}(["1","2","3"],Matrix(permutedims(demand)))
    pairs=[(1,2),(1,3),(2,3)]; line_names=String[]; caps=Int[]; lf=Float64[]; lr=Float64[]; lranges=UnitRange{Int}[]; icaps=Int[]
    for (a,b) in pairs
        start=length(caps)+1
        for i in axes(ties,1)
            ends=sort([Int(ties[i,2])+1,Int(ties[i,3])+1])
            if ends==[a,b]
                push!(line_names,string(ties[i,1]));push!(caps,Int(ties[i,4]));x,y=prob(Float64(ties[i,5])/8760,1/Float64(ties[i,6]));push!(lf,x);push!(lr,y)
            end
        end
        push!(lranges,start:length(caps));push!(icaps,sum(caps[start:end]))
    end
    interfaces=Interfaces{N,P}([1,1,2],[2,3,3],repeat(icaps,1,N),repeat(icaps,1,N))
    lines=Lines{N,L,T,P}(line_names,fill("AC-tie",length(caps)),repeat(caps,1,N),repeat(caps,1,N),repeat(lf,1,N),repeat(lr,1,N))
    SystemModel(regions,interfaces,gens,ranges,stores,fill(1:0,3),hybrids,fill(1:0,3),lines,lranges,stamp)
end
open(joinpath(out,"pras_results.csv"),"w") do io
    println(io,"scale,mode,samples,eue,eue_se,lole,lole_se")
    for scale in (1.0,1.15,1.25), copper in (true,false)
        sys=model(scale,copper); sf,=assess(sys,SequentialMonteCarlo(samples=samples,seed=650705),Shortfall()); e=EUE(sf); h=LOLE(sf)
        row=join([scale,copper ? "copper" : "network",samples,val(e),stderror(e),val(h),stderror(h)],",");println(io,row);flush(io);println(row)
    end
end
# Native model smoke test is separate: its inputs are NOT this simplified model.
sys=rts_gmlc();sf,=assess(sys,SequentialMonteCarlo(samples=100,seed=650706),Shortfall())
open(joinpath(out,"pras_native_smoke.txt"),"w") do io
    println(io,"Julia ",VERSION,"; PRAS ",Base.pkgversion(PRAS));println(io,sys);println(io,EUE(sf));println(io,LOLE(sf))
end
