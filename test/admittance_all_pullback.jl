using Test, LinearAlgebra, ForwardDiff, Zygote
import ChainRulesCore as CRC
import BeamStructures as BS
# Independent affine reference for the adjacency-dependent element assembly.
function reference_coefficients(states,beams,blocks,seed)
    ids=BS.getindices(3)
    map(eachindex(beams)) do e
        i,j=Tuple(ids[e]); ii=3(i-1)+1:3i; jj=3(j-1)+1:3j; b=beams[e]
        d0=blocks[e][1:3,2:4]
        C=Matrix(transpose(BS.normvector(b).*[1 b.l b.l].*d0))
        x,y=(states[3:4,2,e].-states[3:4,1,e]).*b.l
        D=copy(C);D[1,:].=-(C[1,:].+y.*C[2,:].+x.*C[3,:])
        sum(seed[ii,ii].*C)+sum(seed[jj,jj].*C)-sum(seed[ii,jj].*D)-sum(seed[jj,ii].*transpose(D))
    end
end
@testset "Six-direction admittance partial rrule" begin
    beams=(b1=BS.Beam(3.0,0.8,1.3,0.04;E=500.,θs=0.1),b2=BS.Beam(4.0,1.0,1.0,-0.03;E=700.,θs=0.2),b3=BS.Beam(5.0,1.1,0.9,0.02;E=600.,θs=-0.1))
    nodes=(n1=BS.Clamp(0.,0.,0.,0.,0.,0.),n2=BS.Clamp(2.,2.,0.,0.,0.,0.),n3=BS.Clamp(5.,1.,0.,0.,0.,0.))
    adjacency(w)=[zero(eltype(w)) w[1] w[2];w[1] zero(eltype(w)) w[3];w[2] w[3] zero(eltype(w))]
    w=[0.35,0.6,0.8];str=BS.GroundStructure();seed=reshape(cos.(1.:81.),9,9)
    for loads in (zeros(3,3),[0.2 -0.3 0.1;1.0 -0.5 0.7;-0.4 0.8 -0.2])
        states,_,_=str(loads,beams,nodes,adjacency(w));blocks=BS.tangent_transfer_data(states,values(beams))
        matrix=BS.admittance_matrix_all(states,adjacency(w),str,values(beams))
        primal,back=CRC.rrule(BS.admittance_matrix_all,states,adjacency(w),str,values(beams))
        @test primal ≈ matrix rtol=1e-10 atol=1e-10
        obj(x)=sum(BS.admittance_matrix_all(states,adjacency(x),str,values(beams)).*seed)
        reverse=only(Zygote.gradient(obj,w))
        coeff=reference_coefficients(states,values(beams),blocks,seed)
        expected=ForwardDiff.gradient(x->sum(x.*coeff),w)
        @test reverse ≈ expected rtol=5e-5 atol=1e-6
        for i in 1:3
            h=1e-5; up=copy(w);dn=copy(w);up[i]+=h;dn[i]-=h
            @test isapprox(reverse[i],(obj(up)-obj(dn))/(2h);rtol=2e-6,atol=1e-6)
        end
        @test back(CRC.ZeroTangent())[3] isa CRC.AbstractZero
        @test back(CRC.NoTangent())[3] isa CRC.AbstractZero
        @test back(CRC.@thunk(seed))[3] ≈ back(seed)[3]
        a32=Float32.(adjacency(w)); p32,pb32=CRC.rrule(BS.admittance_matrix_all,states,a32,str,values(beams))
        @test eltype(pb32(Float32.(seed))[3]) == Float32
        # A zero-weight edge contributes nothing forward, but has a right derivative.
        wz=copy(w); wz[1]=0.0
        gz=only(Zygote.gradient(obj,wz)); h=1e-5; up=copy(wz); up[1]+=h
        @test isapprox(gz[1],(obj(up)-obj(wz))/h;rtol=2e-6,atol=1e-6)
    end
end
