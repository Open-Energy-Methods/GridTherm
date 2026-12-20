using PRAS, Dates, Pkg
for name in ("PRAS", "PRASCore", "PRASFiles", "PRASCapacityCredits")
    p = only(filter(x -> x.second.name == name, collect(Pkg.dependencies()))).second
    @assert p.version == v"0.9.0" "Unexpected PRAS component version"
end
# Deterministic two-area toy system. A supplies 10 MW, B needs 8 MW, tie allows 5 MW.
# Each of four hours has a 3 MW shortage with the tie, and zero in copperplate.
N=4; L=1; T=Hour; P=MW; E=MWh
stamp=DateTime(2020,1,1):Hour(1):DateTime(2020,1,1,3)
gens=Generators{N,L,T,P}(["G"],["fixed"],fill(10,1,N),zeros(1,N),ones(1,N))
stores=Storages{N,L,T,P,E}(); hybrids=GeneratorStorages{N,L,T,P,E}()
regions=Regions{N,P}(["A","B"],vcat(zeros(Int,1,N),fill(8,1,N)))
interfaces=Interfaces{N,P}([1],[2],fill(5,1,N),fill(5,1,N))
lines=Lines{N,L,T,P}(["tie"],["fixed"],fill(5,1,N),fill(5,1,N),zeros(1,N),ones(1,N))
network=SystemModel(regions,interfaces,gens,[1:1,2:1],stores,[1:0,1:0],hybrids,[1:0,1:0],lines,[1:1],stamp)
copper=SystemModel(gens,stores,hybrids,stamp,fill(8,N))
for (sys,expected_eue,expected_lole) in ((network,12.,4.),(copper,0.,0.))
    sf,=assess(sys,SequentialMonteCarlo(samples=4,seed=1,threaded=false),Shortfall())
    @assert isapprox(val(EUE(sf)),expected_eue; atol=1e-10)
    @assert isapprox(val(LOLE(sf)),expected_lole; atol=1e-10)
    @assert stderror(EUE(sf))==0.0 && stderror(LOLE(sf))==0.0
end
println("PASS: deterministic PRAS transport and copperplate smoke cases.")
println("Julia ",VERSION,"; PRAS ",Base.pkgversion(PRAS)); Pkg.status()
