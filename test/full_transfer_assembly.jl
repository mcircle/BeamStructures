using Test, LinearAlgebra, ForwardDiff, Zygote, Printf
import BeamStructures as BS
import ChainRulesCore as CRC

# Reuse the independent RK4 and Newton reference without executing its testsets twice.
if !isdefined(@__MODULE__, :make_case)
    reference_source = read(joinpath(@__DIR__,"stiffness_tests.jl"),String)
    include_string(@__MODULE__,"# Three DOFs" * split(split(reference_source,"points2=")[1],"# Three DOFs")[2])
    include_string(@__MODULE__,"# Return the full equilibrium state" * split(split(reference_source,"# Return the full equilibrium state")[2],"case=make_case(")[1])
end
if !isdefined(@__MODULE__, :six_seed_forward)
    include("six_direction_transfer.jl")
end

# Reconstruct the independently equilibrated nodal states and beam forces.
function full_fixture_states(case,fixed,loaded,u,q)
    n=length(case.points); m=length(case.edges)
    free=setdiff(1:3n,union(fixed,loaded)); nf=length(free)
    moves=zeros(3n); moves[free].=q[1:nf]; moves[loaded].=u
    names=Tuple(Symbol("n",i) for i in 1:n)
    nodes=NamedTuple{names}(Tuple(BS.Clamp(case.points[i][1]+moves[3i-1],case.points[i][2]+moves[3i],moves[3i-2],0.,0.,0.) for i in 1:n))
    states,beams,_=BS.GroundStructure()(reshape(q[nf+1:end],3,m),case.beamtuple,nodes,case.adjacency)
    states,values(beams)
end

@testset "Full physical transfer and mixed stiffness" begin
    case=make_case([(0.,0.),(5.,2.),(10.,0.)])
    fixed=[1,2,3,7,8]; loaded=[9]; dofs=fixed=>loaded
    for u in (0.0,0.02,-0.02)
        q,_,residual=solve_state(case,fixed,loaded,u)
        @test residual < 1e-10
        states,beams=full_fixture_states(case,fixed,loaded,u,q)
        blocks=BS.tangent_transfer_data(states,beams)
        new,active=BS.assemble_tangent_system_full(states,case.adjacency,beams,blocks)
        old,_=BS.assemble_tangent_system(states,case.adjacency,beams,blocks)
        @test active == [1,2,3]
        knew=BS.mixed_tangent_stiffness_full(states,case.adjacency,beams,dofs,blocks)
        kold=BS.mixed_tangent_stiffness(states,case.adjacency,beams,dofs,blocks)
        @test isapprox(knew,kold;rtol=2e-4,atol=2e-6)
        h=1e-4
        _,fm,rm=solve_state(case,fixed,loaded,u-h;initial=q)
        _,fp,rp=solve_state(case,fixed,loaded,u+h;initial=q)
        @test max(rm,rp)<1e-10
        @test isapprox(knew,(fp-fm)/(2h);rtol=2e-3,atol=2e-5)
        @test isapprox(BS.effective_stiffness(new.matrix,dofs),knew;rtol=2e-5,atol=2e-6)
        @test isapprox(BS.effective_stiffness(old.matrix,dofs),kold;rtol=2e-5,atol=2e-6)

        # All six seed columns must influence the new force/position maps.
        for column in (1,5,6)
            changed=deepcopy(blocks);changed[1][1,column]+=0.2
            altered,_=BS.assemble_tangent_system_full(states,case.adjacency,beams,changed)
            @test altered.matrix != new.matrix
        end
        @test_throws DimensionMismatch BS.physical_transfer_maps(beams[1],blocks[1][:,1:3])

        # Verify all four physical block scalings against an independent forward Jacobian.
        b=beams[1]; norm=BS.normvector(b); initial=states[:,1,1]
        input=[initial[1]/norm[1],initial[5]/norm[2],initial[6]/norm[3],initial[2],initial[3]*b.l,initial[4]*b.l]
        function physical_endpoint(v)
            z=[v[1]*norm[1],v[4],v[5]/b.l,v[6]/b.l,v[2]*norm[2],v[3]*norm[3]]
            y=six_seed_forward(z,initial[7])
            [y[2],y[3]*b.l,y[4]*b.l,y[1]/norm[1],y[5]/norm[2],y[6]/norm[3]]
        end
        maps=BS.physical_transfer_maps(b,blocks[1])
        jacobian_full=[maps.position_force maps.position_start; maps.force_force maps.force_start]
        @test jacobian_full ≈ ForwardDiff.jacobian(physical_endpoint,input) rtol=3e-5 atol=3e-6
    end
end

@testset "Full-transfer adjacency gradients" begin
    case=make_case([(0.,0.),(5.,2.),(10.,0.)]);fixed=[1,2,3,7,8];loaded=[9];dofs=fixed=>loaded
    q,_,_=solve_state(case,fixed,loaded,0.02)
    states,beams=full_fixture_states(case,fixed,loaded,0.02,q)
    blocks=BS.tangent_transfer_data(states,beams)
    adjacency(w)=[zero(eltype(w)) w[1] w[2];w[1] zero(eltype(w)) w[3];w[2] w[3] zero(eltype(w))]
    weights=[0.5,0.7,0.8]; seed=reshape(cos.(1.:324.),18,18)
    # transfers = first(BS.assemble_tangent_system_full(states,adjacency(w),beams,blocks)).matrix
    # @show rank(transfers),size(transfers)
    assemble(w)=sum(first(BS.assemble_tangent_system_full(states,adjacency(w),beams,blocks)).matrix .* seed)
    @test only(Zygote.gradient(assemble,weights)) ≈ ForwardDiff.gradient(assemble,weights) rtol=1e-10 atol=1e-10
    scalar(w)=BS.mixed_tangent_stiffness_full(states,adjacency(w),beams,dofs,blocks)
    scalar_lazy(w)=BS.mixed_tangent_stiffness_full(states,adjacency(w),beams,dofs)
    grad=only(Zygote.gradient(scalar,weights))
    @test grad ≈ ForwardDiff.gradient(scalar,weights) rtol=2e-5 atol=1e-7
    @test grad ≈ only(Zygote.gradient(scalar_lazy,weights)) rtol=1e-5 atol=1e-7
    _,zeroback=CRC.rrule(BS.mixed_tangent_stiffness_full,states,adjacency(weights),beams,dofs,blocks)
    @test zeroback(CRC.ZeroTangent())[3] isa CRC.AbstractZero
    @test zeroback(CRC.@thunk(1.0))[3] ≈ zeroback(1.0)[3]
    a32=Float32.(adjacency(weights))
    _,mixedback=CRC.rrule(BS.mixed_tangent_stiffness_full,states,a32,beams,dofs,blocks)
    @test eltype(mixedback(1.0)[3]) == Float32
    for i in eachindex(weights)
        h=1e-5; up=copy(weights);down=copy(weights);up[i]+=h;down[i]-=h
        @test isapprox(grad[i],(scalar(up)-scalar(down))/(2h);rtol=3e-3,atol=1e-6)
    end
    weights[2]=0.0
    gradzero=only(Zygote.gradient(scalar_lazy,weights)); h=1e-5;up=copy(weights);up[2]+=h
    @test isapprox(gradzero[2],(scalar_lazy(up)-scalar_lazy(weights))/h;rtol=3e-3,atol=1e-6)
end
