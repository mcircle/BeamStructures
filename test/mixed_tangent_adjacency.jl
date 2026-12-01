# Verify the partial adjacency pullback with arbitrary matrix cotangents.
@testset "Mixed tangent adjacency pullback" begin
    beams=(BS.Beam(3.0,1.0,1.0,0.03;E=100.0),
           BS.Beam(4.0,1.0,1.0,0.02;E=110.0),
           BS.Beam(5.0,1.0,1.0,0.01;E=120.0))
    states=reshape(collect(range(-0.2,0.3;length=42)),7,2,3)
    transfers=[reshape(sin.(collect(1.0:18.0).+i),6,3) for i in 1:3]
    adjacency(w)=[zero(eltype(w)) w[1] w[2]; w[1] zero(eltype(w)) w[3]; w[2] w[3] zero(eltype(w))]
    weights=[0.35,0.6,0.8]
    assemble(w)=first(BS.assemble_tangent_system(states,adjacency(w),beams,transfers)).matrix
    seed=reshape(cos.(1.0:324.0),18,18)
    objective(w)=sum(assemble(w).*seed)
    directions=Matrix{Float64}[]
    for i in 1:3
        up=copy(weights);down=copy(weights);up[i]+=0.1;down[i]-=0.1
        push!(directions,(assemble(up)-assemble(down))/0.2)
    end
    base=assemble(weights)-sum(weights[i]*directions[i] for i in 1:3)
    affine(w)=base+sum(w[i]*directions[i] for i in 1:3)
    reverse=only(Zygote.gradient(objective,weights))
    forward=ForwardDiff.gradient(w->sum(affine(w).*seed),weights)
    @test reverse ≈ forward rtol=1e-10 atol=1e-10
    h=1e-5
    finite=[(objective(weights+[i==j ? h : 0. for i in 1:3])-objective(weights-[i==j ? h : 0. for i in 1:3]))/(2h) for j in 1:3]
    @test reverse ≈ finite rtol=1e-8 atol=1e-8
    primal,pullback=CRC.rrule(BS.assemble_tangent_system,states,adjacency(weights),beams,transfers)
    actual=BS.assemble_tangent_system(states,adjacency(weights),beams,transfers)
    @test primal[1].matrix == actual[1].matrix
    @test primal[2] == actual[2]
    @test pullback(CRC.ZeroTangent())[3] isa CRC.AbstractZero
    @test pullback((CRC.ZeroTangent(),CRC.NoTangent()))[3] isa CRC.AbstractZero
    no_matrix=CRC.Tangent{typeof(primal[1])}(;matrix=CRC.ZeroTangent())
    @test pullback((no_matrix,CRC.NoTangent()))[3] isa CRC.AbstractZero
    a32=Float32.(adjacency(weights))
    mixed,_=CRC.rrule(BS.assemble_tangent_system,states,a32,beams,transfers)
    @test mixed[1].matrix == first(BS.assemble_tangent_system(states,a32,beams,transfers)).matrix
end

# Exact zero removes an edge; the returned zero is a pullback convention, not a derivative at a topology change.
@testset "Mixed tangent with an inactive edge" begin
    beams=(BS.Beam(3.0,1.0,1.0,0.03;E=100.0),BS.Beam(4.0,1.0,1.0,0.02;E=110.0),BS.Beam(5.0,1.0,1.0,0.01;E=120.0))
    states=reshape(collect(range(-0.2,0.3;length=42)),7,2,3)
    transfers=[reshape(sin.(collect(1.0:18.0).+i),6,3) for i in 1:3]
    adjacency(w)=[zero(eltype(w)) w[1] w[2];w[1] zero(eltype(w)) w[3];w[2] w[3] zero(eltype(w))]
    weights=[0.35,0.0,0.8]; seed=reshape(cos.(1.0:225.0),15,15)
    objective(w)=sum(first(BS.assemble_tangent_system(states,adjacency(w),beams,transfers)).matrix.*seed)
    result=BS.assemble_tangent_system(states,adjacency(weights),beams,transfers)
    @test result[2] == [1,3]
    gradient=only(Zygote.gradient(objective,weights))
    h=1e-5
    for j in (1,3)
        d=zeros(3);d[j]=h
        @test isapprox(gradient[j],(objective(weights+d)-objective(weights-d))/(2h);rtol=1e-8,atol=1e-8)
    end
    @test iszero(gradient[2])
end
