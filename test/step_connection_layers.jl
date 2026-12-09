using Test
import BeamStructures as BS

@testset "STEP connection layers" begin
    beam = (; w=2.0, h=1.0)
    tangent(s) = BS.SVector(1.0, 0.0, 0.0)
    axis_a(s) = BS.SVector(5s, 0.0, 0.0)
    axis_b(s) = BS.SVector(7 + 5s, 0.0, 0.0)
    caps = [BS.step_connection_caps(axis_a, tangent, beam, (1, 2)),
            BS.step_connection_caps(axis_b, tangent, beam, (2, 3))]
    gmsh = BS._gmsh()
    Base.invokelatest() do
        mktempdir() do directory
            path = joinpath(directory, "branch.step")
            gmsh.initialize()
            try
                gmsh.model.add("branch")
                for axis in (axis_b, axis_a) # Independent of the solid order in STEP.
                    BS.add_beam_solid!(axis, tangent, beam; nstations=5)
                end
                gmsh.model.occ.synchronize()
                gmsh.write(path)
                BS.write_step_connection_layers(path, caps)
                entities = BS.step_entities(read(path, String))
                layers = Dict(split(args, ',')[1] => BS.step_refs(args)
                              for (kind, args) in values(entities)
                              if kind == "PRESENTATION_LAYER_ASSIGNMENT")
                @test length(layers) == 3
                @test length(layers["'2'"]) == 2
                @test sort([sum(first, BS.step_face_corners(entities, f)) / 4
                            for f in layers["'2'"]]) ≈ [5, 7]
                @test length(unique(vcat(values(layers)...))) == 4
                gmsh.clear()
                solids = gmsh.model.occ.importShapes(path)
                @test count(x -> first(x) == 3, solids) == 2
            finally
                gmsh.finalize()
            end
        end
    end
end

@testset "Structure STEP export" begin
    beam = BS.Beam(5.0, 1.0, 2.0, 0.02)
    beams = (Beam_1=beam, Beam_2=beam)
    nodes = (Node_1=BS.Clamp(0., 0., 0., 0., 0., 0.),
             Node_2=BS.Branch(7., 0., 0., 0., 0., 0.),
             Node_3=BS.Clamp(14., 0., 0., 0., 0., 0.))
    str = BS.Structure([0. 1. 0.; 1. 0. 1.; 0. 1. 0.])
    mktempdir() do directory
        path = BS.export_structure_step(str, beams, nodes;
                                        filename=joinpath(directory, "curved"), nstations=5)
        @test occursin(r"PRESENTATION_LAYER_ASSIGNMENT\('2','Node_2',\(#\d+,#\d+\)\)", read(path, String))
    end
end
