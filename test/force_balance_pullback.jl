using Test, LinearAlgebra, Zygote
import BeamStructures as BS
const FD=Base.require(Base.PkgId(Base.UUID("f6369f11-7733-5829-9624-2563aa707210"),"ForwardDiff"))

# Three edges cover an incoming and an outgoing force at the middle node.
function force_fixture()
    beams=(b1=BS.Beam(1.,1.,1.,0.;E=12.),b2=BS.Beam(2.,1.,1.,0.;E=12.),b3=BS.Beam(1.,1.,1.,0.;E=12.))
    nodes=(n1=BS.Clamp(0.,0.,0.,0.,0.,0.),n2=BS.Branch(1.,0.,0.,0.2,0.7,0.1),n3=BS.Clamp(2.,0.,0.,0.,0.,0.))
    adjacency=[0.0 0.4 0.6;0.4 0.0 0.7;0.6 0.7 0.0]
    p=zeros(3,4);p[:,2].=[1.,0.,-1.];p[:,4].=[3.,0.,-0.5]
    states,_,_=BS.GroundStructure()(p,beams,nodes,adjacency)
    beams,nodes,adjacency,states
end

# Compare the full force cotangent, so start and end contributions cannot hide.
function force_objective(states,adj,beams,nodes,weighted)
    T=promote_type(eltype(states),eltype(adj),typeof(nodes.n2.x),typeof(beams.b1.E))
    residual=BS.residuals!(zeros(T,3,4),adj,states,beams,nodes;dfac=weighted)
    dot(T[0.7,-0.4,0.3],residual[:,1])
end

@testset "Nodal force residual pullback" begin
    beams,nodes,adj,states=force_fixture()
    for weighted in (false,true)
        objective(v)=force_objective(reshape(v,size(states)),adj,beams,nodes,weighted)
        forward=FD.gradient(objective,vec(states))
        reverse=only(Zygote.gradient(objective,vec(states)))
        @test reverse ≈ forward rtol=2e-8 atol=1e-9
        for idx in (CartesianIndex(1,1,1),CartesianIndex(1,2,1),CartesianIndex(5,1,3),CartesianIndex(6,2,3))
            v=copy(states); h=1e-6; v[idx]+=h; plus=force_objective(v,adj,beams,nodes,weighted)
            v[idx]-=2h; minus=force_objective(v,adj,beams,nodes,weighted)
            @test isapprox(reshape(reverse,size(states))[idx],(plus-minus)/(2h);rtol=1e-6,atol=1e-8)
        end
        # External forces at a Branch must propagate with the sign used by the primal.
        nodefun(x)=force_objective(states,adj,beams,merge(nodes,(n2=BS.Branch(1.,0.,0.,x,0.7,0.1),)),weighted)
        @test only(Zygote.gradient(nodefun,0.2)) ≈ FD.derivative(nodefun,0.2) atol=1e-9
        # Beam geometry affects the dimensional force scaling.
        beamfun(x)=force_objective(states,adj,merge(beams,(b1=BS.Beam(1.,1.,1.,0.;E=x,θs=0.0,θe=0.0),)),nodes,weighted)
        @test only(Zygote.gradient(beamfun,12.0)) ≈ FD.derivative(beamfun,12.0) rtol=1e-7 atol=1e-9
    end
    # Symmetric adjacency construction exposes the lower-triangle pullback.
    function adjfun(w)
        a=[zero(w[1]) w[1] w[2];w[1] zero(w[1]) w[3];w[2] w[3] zero(w[1])]
        force_objective(states,a,beams,nodes,true)
    end
    weights=[0.4,0.6,0.7]
    @test only(Zygote.gradient(adjfun,weights)) ≈ FD.gradient(adjfun,weights) rtol=1e-8 atol=1e-9
    # Direct and in-place force sums should agree for ordinary Branch nodes.
    pairs=([3],[1]); direct=BS.reduceforceat(nodes.n2,beams,states,pairs)
    inplace=zeros(3);BS.reduceforceat!(inplace,nodes.n2,beams,states,pairs)
    @test direct ≈ inplace
end

@testset "Slider force projection pullback" begin
    beams,nodes,adj,states=force_fixture()
    for weighted in (false,true)
        function sliderfun(x)
            T=eltype(x); slider=BS.LinearSlider(T(1),T(0),x[1],x[2],T(0.7),T(0.1))
            force_objective(states,adj,beams,merge(nodes,(n2=slider,)),weighted)
        end
        x=[0.3,0.2]
        @test only(Zygote.gradient(sliderfun,x)) ≈ FD.gradient(sliderfun,x) rtol=1e-7 atol=1e-8
        function sliderstate(v)
            slider=BS.LinearSlider(1.,0.,0.3,0.2,0.7,0.1)
            force_objective(reshape(v,size(states)),adj,beams,merge(nodes,(n2=slider,)),weighted)
        end
        @test only(Zygote.gradient(sliderstate,vec(states))) ≈ FD.gradient(sliderstate,vec(states)) rtol=1e-7 atol=1e-8
    end
end
