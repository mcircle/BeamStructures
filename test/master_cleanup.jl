using Test, LinearAlgebra, Zygote, ForwardDiff
import ChainRulesCore as CRC
import BeamStructures as BS

@testset "Master admittance primal and pullback" begin
    beam=BS.Beam(12.0,0.8,2.0,0.025;E=1200.0,θs=0.25)
    beams=(b1=beam,)
    nodes=(n1=BS.Clamp(0.,0.,0.,0.,0.,0.),n2=BS.Clamp(11.,4.,0.,0.,0.,0.))
    str=BS.GroundStructure(); adj=[0.0 0.6;0.6 0.0]
    states=first(str(reshape([0.2,1.0,-0.8],3,1),beams,nodes,adj))
    primal,back=CRC.rrule(BS.admittance_matrix,states,adj,str,values(beams))
    expected=BS.admittance_matrix(states,adj,str,values(beams))
    @test primal isa BS.TangentSystem
    @test primal.matrix ≈ expected.matrix
    @test back(CRC.ZeroTangent())[3] isa CRC.AbstractZero
    seed=reshape(cos.(1.:length(primal.matrix)),size(primal.matrix))
    objective(a)=sum(BS.admittance_matrix(states,[0.0 0.6;a 0.0],str,values(beams)).matrix .* seed)
    gradient=only(Zygote.gradient(objective,0.6)); h=1e-5
    @test isapprox(gradient,(objective(0.6+h)-objective(0.6-h))/(2h);rtol=1e-6,atol=1e-7)
    K=[4.0 1.0;1.0 3.0]; system=BS.TangentSystem(K,2); dofs=Int[]=>[1]
    @test BS.effective_stiffness(system,dofs) ≈ BS.effective_stiffness(K,dofs)
    @test BS.effective_compliance(system,dofs) ≈ BS.effective_compliance(K,dofs)
    for fun in (BS.effective_stiffness,BS.effective_compliance)
        value,pullback = CRC.rrule(fun,K,dofs)
        @test value ≈ fun(K,dofs)
        @test pullback(1.0)[2] ≈ ForwardDiff.gradient(x -> fun(x,dofs),K)
        @test pullback(CRC.ZeroTangent())[2] isa CRC.AbstractZero
    end
end
