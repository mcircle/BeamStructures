using Test, LinearAlgebra, BeamStructures
const BS = BeamStructures

@testset "Mixed solver rank warning" begin
    # Numerically rank deficient in Float32, but algebraically invertible.
    A = Float32[1 1; 1 nextfloat(1f0)]
    @test rank(A) == 1
    factor = @test_logs (:warn, r"numerically rank-deficient") BS._balanced_mixed_factor(A)
    rhs = Float32[1, 1]
    @test BS._balanced_mixed_solve(factor,rhs) ≈ Float32[1, 0]
    # A true zero pivot is not replaced by a fabricated solution.
    singular = @test_logs (:warn, r"numerically rank-deficient") try
        BS._balanced_mixed_factor(ones(Float32,2,2))
    catch err
        err
    end
    @test singular isa SingularException
    @test_throws ArgumentError BS._balanced_mixed_factor(Float32[NaN 0; 0 1])
end
