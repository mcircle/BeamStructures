using Test, LinearAlgebra, ForwardDiff, Zygote
import BeamStructures as BS

# Integrate the forward beam ODE independently to check all six adjoint seeds.
function six_seed_forward(z, curvature; steps=512)
    state = [z; curvature]
    k1, k2, k3, k4, tmp = (similar(state) for _ in 1:5)
    dt = one(eltype(state)) / steps
    for step in 1:steps
        t = (step - 1) * dt
        BS.ode!(k1, state, BS.SciMLBase.NullParameters(), t)
        @. tmp = state + dt * k1 / 2
        BS.ode!(k2, tmp, BS.SciMLBase.NullParameters(), t + dt / 2)
        @. tmp = state + dt * k2 / 2
        BS.ode!(k3, tmp, BS.SciMLBase.NullParameters(), t + dt / 2)
        @. tmp = state + dt * k3
        BS.ode!(k4, tmp, BS.SciMLBase.NullParameters(), t + dt)
        @. state = state + dt * (k1 + 2k2 + 2k3 + k4) / 6
    end
    state[1:6]
end

# Solve the former three-seed adjoint ODE as an independent compatibility reference.
function three_seed_transfer(states, beam)
    u0, p = BS.initialize_u0_vjp(states[:,2,1], beam)
    problem = BS.remake(BS.vjpprob; u0, p)
    solution = BS.solve(problem, BS.Tsit5(); save_on=false, save_start=true,
                        save_end=true, reltol=1e-6, abstol=1e-6)
    Array(solution)[[1,5,6,2,3,4],:,2]
end

@testset "Six endpoint VJP directions" begin
    beam = BS.Beam(12.0, 0.8, 2.0, 0.025; E=1200.0, θs=0.25)
    beams = (b1=beam,)
    nodes = (n1=BS.Clamp(0.0,0.0,0.0,0.0,0.0,0.0),
             n2=BS.Clamp(11.0,4.0,0.0,0.0,0.0,0.0))
    adjacency = [0.0 0.6; 0.6 0.0]
    structure = BS.GroundStructure()
    for forces in ([0.0,0.0,0.0], [0.2,1.0,-0.8])
        states, _, _ = structure(reshape(forces,3,1),beams,nodes,adjacency)
        full = only(BS.tangent_transfer_data(states,values(beams)))
        @test size(full) == (6,6)
        previous = three_seed_transfer(states,beam)
        @test BS.position_transfer_block(full) ≈ previous rtol=2e-5 atol=2e-6
        forward = ForwardDiff.jacobian(z -> six_seed_forward(z,states[7,1,1]),states[1:6,1,1])
        @test full ≈ transpose(forward)[[1,5,6,2,3,4],:] rtol=3e-5 atol=3e-6

        six, active = BS.assemble_tangent_system(states,adjacency,values(beams),[full])
        three, _ = BS.assemble_tangent_system(states,adjacency,values(beams),[previous])
        @test active == [1]
        @test six.matrix ≈ three.matrix rtol=2e-5 atol=2e-6
        @test BS.mixed_tangent_system(states,adjacency,structure,values(beams)).matrix ≈ six.matrix rtol=2e-5 atol=2e-6
        mixed = BS.admittance_matrix(states,adjacency,structure,values(beams))
        @test mixed isa BS.TangentSystem
        @test mixed.matrix ≈ six.matrix rtol=2e-5 atol=2e-6
        @test size(BS.admittance_matrix_all(states,adjacency,structure,values(beams))) == (6,6)

        # Both transfer representations must give the same adjacency pullback.
        seed = reshape(cos.(1.0:length(six.matrix)),size(six.matrix))
        objective(a, transfer) = sum(first(BS.assemble_tangent_system(states,a,values(beams),[transfer])).matrix .* seed)
        g6 = only(Zygote.gradient(a -> objective(a,full),adjacency))
        g3 = only(Zygote.gradient(a -> objective(a,previous),adjacency))
        @test g6 ≈ g3 rtol=2e-5 atol=2e-6
    end
    @test_throws DimensionMismatch BS.position_transfer_block(zeros(6,4))
end
