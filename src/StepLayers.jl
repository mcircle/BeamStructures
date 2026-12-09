# Read the simple Part 21 entity records emitted by Gmsh/OpenCASCADE.
function step_entities(text)
    records = Dict{Int,Tuple{String,String}}()
    pattern = r"(?ms)^#(\d+)\s*=\s*([A-Z_]+)\((.*?)\);"
    for m in eachmatch(pattern, text)
        records[parse(Int, m[1])] = (m[2], m[3])
    end
    records
end

# Strip string literals so references in entity names cannot be mistaken for IDs.
step_refs(args) = [parse(Int, m[1]) for m in
    eachmatch(r"#(\d+)", replace(args, r"'(?:[^']|'')*'" => ""))]

function step_children(entities, id, allowed)
    kind, args = entities[id]
    kind in allowed || error("Unexpected STEP entity #$id ($kind)")
    step_refs(args)
end

"""Recover a rectangular end face's four corners from its STEP B-rep."""
function step_face_corners(entities, id)
    refs = step_children(entities, id, ("ADVANCED_FACE",))
    length(refs) == 2 || return nothing
    loop, = step_children(entities, first(refs), ("FACE_OUTER_BOUND", "FACE_BOUND"))
    edges = step_children(entities, loop, ("EDGE_LOOP",))
    length(edges) == 4 || return nothing
    vertices = Int[]
    for edge in edges
        curve, = step_children(entities, edge, ("ORIENTED_EDGE",))
        ends = step_children(entities, curve, ("EDGE_CURVE",))
        append!(vertices, ends[1:2])
    end
    length(unique!(vertices)) == 4 || return nothing
    map(vertices) do vertex
        point, = step_children(entities, vertex, ("VERTEX_POINT",))
        kind, args = entities[point]
        kind == "CARTESIAN_POINT" || error("Expected a STEP Cartesian point")
        coords = match(r"\(([^()]*)\)\s*$", args)
        SVector{3}(parse.(Float64, split(coords[1], ',')))
    end
end

"""Add node layers to an OpenCASCADE STEP export by matching both caps per solid."""
function write_step_connection_layers(path, caps; atol=1e-6)
    text = read(path, String)
    if occursin("FILE_SCHEMA((''));", text) &&
       occursin("'automotive_design'", text)
        text = replace(text, "FILE_SCHEMA((''));" => "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));"; count=1)
    end
    entities = step_entities(text)
    shells = Dict{Int,Vector{Int}}()
    for (id, (kind, _)) in entities
        kind == "MANIFOLD_SOLID_BREP" || continue
        shell, = step_children(entities, id, ("MANIFOLD_SOLID_BREP",))
        shells[id] = step_children(entities, shell, ("CLOSED_SHELL",))
    end
    length(shells) == length(caps) || error("STEP solid count differs from beam count")
    face_corners = Dict(face => step_face_corners(entities, face)
                        for faces in values(shells) for face in faces)
    matches(face, corners) = face_corners[face] !== nothing &&
        all(p -> count(q -> norm(p-q) <= atol, face_corners[face]) == 1, corners)
    layers = Dict{Int,Vector{Int}}()
    used = Set{Int}()
    for (i, cap) in enumerate(caps)
        candidates = Tuple{Int,Int,Int}[]
        for (solid, faces) in shells
            starts = filter(f -> matches(f, cap.start), faces)
            ends = filter(f -> matches(f, cap.stop), faces)
            isempty(starts) || isempty(ends) || push!(candidates, (solid, only(starts), only(ends)))
        end
        length(candidates) == 1 || error("Cannot identify a unique pair of STEP end faces for beam $i")
        solid, start, stop = only(candidates)
        (solid in used || start == stop) && error("Reused STEP body or face for beam $i")
        push!(used, solid)
        push!(get!(layers, cap.nodes[1], Int[]), start)
        push!(get!(layers, cap.nodes[2], Int[]), stop)
    end
    tail = findlast("ENDSEC;", text)
    isnothing(tail) && error("Missing STEP data section end")
    last_id = maximum(parse(Int, m[1]) for m in eachmatch(r"(?m)^#(\d+)\s*=", text))
    records = map(enumerate(sort!(collect(keys(layers))))) do (i, node)
        faces = join(("#$face" for face in sort!(layers[node])), ",")
        "#$(last_id+i) = PRESENTATION_LAYER_ASSIGNMENT('$node','Node_$node',($faces));\n"
    end
    write(path, SubString(text, 1, prevind(text, first(tail))), join(records),
          SubString(text, first(tail)))
    return path
end

"""Return a beam's endpoint corners and their logical node numbers."""
function step_connection_caps(center, tangent, beam, edge)
    corners(s) = crosssection_corners(center, tangent, s, beam.w / 2, beam.h / 2)
    (; nodes=edge, start=corners(0.0), stop=corners(1.0))
end
