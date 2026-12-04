struct GroundStructure{So,Se}
    Solver::So
    SensAlg::Se
    kwargs
    function GroundStructure(solver::So,sensalg::Se,kwargs) where{So,Se}
        new{So,Se}(solver,sensalg,kwargs)
    end 
end 

function GroundStructure(;solver = Tsit5(),sensalg = ForwardDiffSensitivity(),kwargs...)
    GroundStructure(solver,sensalg,kwargs)
end 



function (str::GroundStructure)(x::AbstractMatrix{T},beamtpl::NamedTuple,nodetpl::NamedTuple,adj::AbstractMatrix{TA},vplt::Val{plt}) where{T,TA,plt}
    # x_ = reshape(x,3,:)
    
    nodepos = getstartnodes(adj)
    cbeams = size(adj,1) * (size(adj,1)-1) ÷ 2
    movables = count(x->canchangeposition(x),values(nodetpl))
    xpos = @view x[:,1:movables]
    xforces = @view x[:,movables+1:end]
    nodes_ = addpositions(nodetpl,xpos)
    
    prob_func = make_prob_func(beamtpl, nodes_, xforces, nodepos)

    ensprob  =  EnsembleProblem(prob;
                prob_func = prob_func,
                output_func = output_func(plt),
                reduction = reduction_funcF!(plt),
                u_init = initialize_u(T,beamtpl,plt)
                )

    sol = solve(ensprob,str.Solver,
                EnsembleThreads(),
                reltol = 1e-6,abstol = 1e-6,
                save_start = true,save_on = plt,save_end = true,
                sensealg=str.SensAlg,verbose=DEVerbosity(SciMLLogging.None()),
                trajectories = cbeams
                )

    output(sol,beamtpl,nodes_,vplt)
end



function reduction_func_admittance!(u,data,I,solfw,adj,beams)
    d = Matrix{eltype(solfw)}(undef,3,3)
    scale = Matrix{eltype(solfw)}(undef,3,3)
    for (sol,id,d0,beam) in zip(eachslice(solfw,dims = 3),I,data,beams)
        isapprox(adj[id],0) && continue
        # @show force_scale = normvector(beam)
        # @show length_scale = [1 beam.l beam.l]
        scale .= normvector(beam) .* [1 beam.l beam.l]
        d .= transpose(scale .* d0) .* adj[id] 

        x,y = (sol[3:4,2] .- sol[3:4,1]) .* beam.l
        # 1 = M, 2 = Fx , 3 = Fy
        i = id[1]
        j = id[2]
        i_ = 3 * (i-1)+1:3*i 
        j_ = 3 * (j-1)+1:3*j
        u[i_,i_] .+= d
        u[j_,j_] .+= d
        d[1,:] .= -(d[1,:] .+ y .* d[2,:] .+ x .* d[3,:])
        
        u[i_,j_] .-= d 
        u[j_,i_] .-= d' 
    end 
    for (idx,val) in enumerate(diag(u))
        # iszero(val) || continue
        u[idx,idx] +=  eps(eltype(val)) # avoid singularity
    end
    u,false
end 

function output_func_admittance(bsol::ODESolution{T,N,Q},i,fsol) where{T,N,Q}
    (Array(bsol)[[1,5,6],:,2] ,false) 
end

function getidxs(sz)
    len = reduce(+,1:sz-1)
    idxs = Vector{NTuple{2,Int}}(undef,len)
    i = 1
    j = 1
    for id in eachindex(idxs)
        j += i == sz ? 1 : 0
        i += i == sz ? -(sz-1-j) : 1   
        idxs[id] = (i,j)      
    end
    idxs
end 

sigmoid(x) = 1 ./ (1 .+ exp.(-x))




"""Coupled nodal-displacement and active-beam-force tangent equations.

Rows and columns start with three DOFs per node (angle, x, y), followed by
three starting-force unknowns per active beam. Exact zero weights remove a
beam; at that topology change the adjacency derivative is not defined.
"""
struct TangentSystem{T,M<:AbstractMatrix{T}}
    matrix::M
    node_dofs::Int
end

"""Collect six normalized endpoint VJPs per beam in deterministic edge order.

Each `6×6` block has starting-state rows `(M,Fx,Fy,ϕ,x,y)` and
endpoint-seed columns `(M,ϕ,x,y,Fx,Fy)`. The three-position assembly
uses columns `2:4` and applies the physical force and length scales.
"""
function tangent_transfer_data(sol::AbstractArray{T,3},beams) where{T}
    all(beam -> beam isa Beam,beams) || throw(ArgumentError("tangent system currently supports straight Beam elements only"))
    function store_transfer!(result,data,indices)
        for (block,index) in zip(data,indices)
            result[index] = block
        end
        result,false
    end
    problem = EnsembleProblem(vjpprob;prob_func=make_vjp_func(sol,beams,Val(true)),
                                output_func=(beam_solution,index)->(Array(beam_solution)[[1,5,6,2,3,4],:,2],false),
                                reduction=store_transfer!,
                                u_init=Vector{Matrix{T}}(undef,length(beams)))
    solve(problem,Tsit5(),EnsembleThreads();
            save_on=false,save_start=true,save_end=true,
            reltol=1e-6,abstol=1e-6,trajectories=length(beams)).u
end

"""Select the endpoint (ϕ,x,y) seeds, accepting legacy three-column transfers."""
function position_transfer_block(block::AbstractMatrix)
    size(block,1) == 6 || throw(DimensionMismatch("transfer block must have six input rows"))
    size(block,2) == 3 && return view(block,:,1:3)
    size(block,2) == 6 && return view(block,:,2:4)
    throw(DimensionMismatch("transfer block must have three or six endpoint columns"))
end

"""Convert all six normalized endpoint VJPs to physical position and force maps."""
function physical_transfer_maps(beam::Beam, block::AbstractMatrix)
    size(block) == (6,6) || throw(DimensionMismatch("full transfer block must be 6×6"))
    T = eltype(block)
    force_scale = reshape(collect(normvector(beam)),3,1)
    position_input_scale = reshape(T[1,inv(beam.l),inv(beam.l)],3,1)
    position_output_scale = reshape(T[1,beam.l,beam.l],1,3)
    force_output_scale = reshape(inv.(vec(force_scale)),1,3)
    position_columns = 2:4
    force_columns = [1,5,6]
    position_force = Matrix(transpose(force_scale .* view(block,1:3,position_columns) .* position_output_scale))
    position_start = Matrix(transpose(position_input_scale .* view(block,4:6,position_columns) .* position_output_scale))
    force_force = Matrix(transpose(force_scale .* view(block,1:3,force_columns) .* force_output_scale))
    force_start = Matrix(transpose(position_input_scale .* view(block,4:6,force_columns) .* force_output_scale))
    (;position_force,position_start,force_force,force_start)
end

"""Assemble the mixed system using all six endpoint VJP directions.

The global unknowns remain nodal `(ϕ,x,y)` and beam-start `(M,Fx,Fy)`.
End-force derivatives come from the full ODE transfer, instead of the
analytical geometric and force-transfer blocks. A zero weight removes an
edge, so the matrix dimension changes at that topology boundary.
"""
function assemble_tangent_system_full(sol::AbstractArray{T,3},adj::AbstractMatrix,beams,transfers) where{T<:Real}
    first(_assemble_tangent_system_full(sol,adj,beams,transfers,Val(false)))
end

# Cache only the adjacency-dependent force maps for the partial reverse rule.
function _assemble_tangent_system_full(sol::AbstractArray{T,3},adj::AbstractMatrix,beams,transfers,::Val{C}) where{T<:Real,C}
    n = size(adj,1)
    size(adj,2) == n || throw(DimensionMismatch("adjacency must be square"))
    ids = getindices(n)
    length(ids) == length(beams) == size(sol,3) == length(transfers) || throw(DimensionMismatch("one state and beam per candidate edge are required"))
    all(index -> isfinite(adj[index]) && zero(T) <= adj[index] <= one(T),ids) || throw(ArgumentError("adjacency weights must be finite and in [0,1]"))
    active = findall(e -> !iszero(adj[ids[e]]),eachindex(ids))
    nq = 3n
    P = promote_type(T,eltype(adj))
    matrix = zeros(P,nq+3length(active),nq+3length(active))
    cache = C ? Vector{NamedTuple}(undef,length(active)) : nothing
    for (slot,e) in enumerate(active)
        i,j = Tuple(ids[e])
        endpoint = 3(i-1)+1:3i
        startpoint = 3(j-1)+1:3j
        forces = nq+3(slot-1)+1:nq+3slot
        maps = physical_transfer_maps(beams[e],transfers[e])
        weight = adj[ids[e]]
        matrix[forces,endpoint] .+= I(3)
        matrix[forces,startpoint] .-= maps.position_start
        matrix[forces,forces] .-= maps.position_force
        matrix[startpoint,forces] .-= weight .* I(3)
        matrix[endpoint,forces] .+= weight .* maps.force_force
        matrix[endpoint,startpoint] .+= weight .* maps.force_start
        if C
            cache[slot] = (;id=ids[e],endpoint,startpoint,forces,
                            force_force=maps.force_force,force_start=maps.force_start)
        end
    end
    (TangentSystem(matrix,nq),active),cache
end

"""Compute balanced mixed stiffness from full transfers and prescribed nodal DOFs.

The adjacency pullback holds the supplied states, beam geometry, and transfer
blocks fixed. Exactly zero weights have a one-sided reactivation derivative.
"""
function mixed_tangent_stiffness_full(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair,transfers) where{T<:AbstractFloat}
    first(_mixed_tangent_stiffness_full_data(sol,adj,beams,dofs,transfers))
end

"""Compute full transfers only for active beams before assembling mixed stiffness."""
function mixed_tangent_stiffness_full(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair) where{T<:AbstractFloat}
    first(_mixed_tangent_stiffness_full_data(sol,adj,beams,dofs))
end

# Defer ODE solves for absent edges, retaining their right derivative in the pullback.
function _mixed_tangent_stiffness_full_data(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair) where{T<:AbstractFloat}
    ids = getindices(size(adj,1))
    active = findall(e -> !iszero(adj[ids[e]]),eachindex(ids))
    blocks = Vector{Union{Nothing,Matrix{T}}}(nothing,length(ids))
    if !isempty(active)
        computed = tangent_transfer_data(sol[:,:,active],Tuple(beams[e] for e in active))
        for (slot,e) in enumerate(active)
            blocks[e] = computed[slot]
        end
    end
    _mixed_tangent_stiffness_full_data(sol,adj,beams,dofs,blocks)
end

# Use the existing balanced solver for the full-transfer mixed system.
function _mixed_tangent_stiffness_full_data(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair,blocks) where{T<:AbstractFloat}
    ids = getindices(size(adj,1))
    system,active = assemble_tangent_system_full(sol,adj,beams,blocks)
    kff,kfa,kaa,kaf,loaded,_ = _stiffness_system(system.matrix,dofs)
    # ForwardDiff dual matrices use a direct solve; SVD/rank balancing requires floating-point matrices.
    if !(eltype(system.matrix) <: AbstractFloat)
        value = effective_stiffness(system.matrix,dofs)
        return value,(system,blocks,ids,active,nothing,nothing)
    end
    factor = _balanced_mixed_factor(kff)
    ua = ones(T,length(loaded))
    uf = -_balanced_mixed_solve(factor,kfa*ua)
    value = dot(ua,kaa*ua+kaf*uf)
    value,(system,blocks,ids,active,factor,uf)
end

"""Build mixed tangent equations from force and position sensitivities."""
function assemble_tangent_system(sol::AbstractArray{T,3},adj,beams,transfers) where{T}
    first(_assemble_tangent_system(sol,adj,beams,transfers,Val(false)))
end

# Assemble once and optionally cache the weighted blocks needed by the adjacency pullback.
function _assemble_tangent_system(sol::AbstractArray{T,3},adj,beams,transfers,::Val{C}) where{T,C}
    n = size(adj,1)
    size(adj,2) == n || throw(DimensionMismatch("adjacency must be square"))
    ids = getindices(n)
    length(ids) == length(beams) == size(sol,3) == length(transfers) || throw(DimensionMismatch("one state and beam per candidate edge are required"))
    all(index -> isfinite(adj[index]) && zero(T) <= adj[index] <= one(T),ids) || throw(ArgumentError("adjacency weights must be finite and in [0,1]"))
    active = findall(e -> !iszero(adj[ids[e]]),eachindex(ids))
    nq = 3n
    matrix = zeros(T,nq + 3length(active),nq + 3length(active))
    scalebeam_up = ones(T,1,3)
    scalebeam_down = ones(T,3,1)
    norm_v = Matrix{T}(undef,3,1)
    cache = C ? Vector{NamedTuple{(:id,:endpoint,:startpoint,:forces,:geometric,:force_transfer),Tuple{CartesianIndex{2},UnitRange{Int},UnitRange{Int},UnitRange{Int},Matrix{T},Matrix{T}}}}(undef,length(active)) : nothing
    for (slot,e) in enumerate(active)
        i,j = Tuple(ids[e]) # lower-triangle entry: endpoint, startpoint
        beam = beams[e]
        block = position_transfer_block(transfers[e])
        scalebeam_up[2:3] .= beam.l
        scalebeam_down[2:3] .= inv(beam.l)
        norm_v .= normvector(beam)
        # Convert input-by-output VJP blocks to physical endpoint-by-input maps.
        compliance = transpose(norm_v .* view(block,1:3,:) .* scalebeam_up)
        start_transfer = transpose(scalebeam_down .* view(block,4:6,:) .* scalebeam_up)
        endpoint = 3(i-1)+1:3i
        startpoint = 3(j-1)+1:3j
        forces = nq+3(slot-1)+1:nq+3slot
        matrix[forces,endpoint] .+= I(3)
        matrix[forces,startpoint] .-= start_transfer
        matrix[forces,forces] .-= compliance
        dx,dy = (sol[3:4,2,e] .- sol[3:4,1,e]) .* beam.l
        _,fx,fy = scaleforce(beam,sol[[1,5,6],1,e])
        geometric = T[0 -fy fx; 0 0 0; 0 0 0]
        force_transfer = T[1 dy -dx; 0 1 0; 0 0 1]
        weight = adj[ids[e]]
        matrix[startpoint,forces] .-= weight .* I(3)
        matrix[endpoint,forces] .+= weight .* force_transfer
        matrix[endpoint,endpoint] .+= weight .* geometric
        matrix[endpoint,startpoint] .-= weight .* geometric
        if C
            cache[slot] = (;id=ids[e],endpoint,startpoint,forces,geometric,force_transfer)
        end
    end
    # matrix .+= I(nq + 3length(active)) 
    (TangentSystem(matrix,nq),active),cache
end

"""
    mixed_tangent_system(sol, adj, str, beams)

Build the mixed nodal-displacement/beam-force tangent system. This is a
separate API: the legacy admittance matrix and its pullback are unchanged.
Currently only straight Beam elements are supported.
"""
function mixed_tangent_system(sol::AbstractArray{T,3}, adj, str, beams) where {T}
    transfers = tangent_transfer_data(sol, beams)
    return first(assemble_tangent_system(sol, adj, beams, transfers))
end

"""The selected tangent load or displacement is not mechanically compatible."""
struct TangentCompatibilityError <: Exception
    message::String
end
Base.showerror(io::IO,error::TangentCompatibilityError) = print(io,error.message)

"""Coupled nodal-displacement and active-beam-force tangent equations.

Rows and columns start with three DOFs per node (angle, x, y), followed by
three starting-force unknowns per active beam. Exact zero weights remove a
beam; at that topology change the adjacency derivative is not defined.
"""
struct TangentSystem{T,M<:AbstractMatrix{T}}
    matrix::M
    node_dofs::Int
end

"""Collect each beam's end-position VJP in deterministic beam order."""
function tangent_transfer_data(sol::AbstractArray{T,3},str,beams) where{T}
    all(beam -> beam isa Beam,beams) ||
        throw(ArgumentError("tangent system currently supports straight Beam elements only"))
    function store_transfer!(result,data,indices)
        for (block,index) in zip(data,indices)
            result[index] = block
        end
        result,false
    end
    problem = EnsembleProblem(vjpprob;prob_func=make_vjp_func(sol,beams),
        output_func=(beam_solution,index)->(Array(beam_solution)[[1,5,6,2,3,4],:,2],false),
        reduction=store_transfer!,u_init=Vector{Matrix{T}}(undef,length(beams)))
    solve(problem,str.Solver,EnsembleThreads();save_on=false,save_start=true,save_end=true,
        reltol=1e-6,abstol=1e-6,trajectories=length(beams)).u
end

"""Build mixed tangent equations from force and position sensitivities."""
function assemble_tangent_system(sol::AbstractArray{T,3},adj,beams,transfers) where{T}
    n = size(adj,1)
    size(adj,2) == n || throw(DimensionMismatch("adjacency must be square"))
    ids = getindices(n)
    length(ids) == length(beams) == size(sol,3) == length(transfers) ||
        throw(DimensionMismatch("one state and beam per candidate edge are required"))
    all(index -> isfinite(adj[index]) && zero(T) <= adj[index] <= one(T),ids) ||
        throw(ArgumentError("adjacency weights must be finite and in [0,1]"))
    active = findall(e -> !iszero(adj[ids[e]]),eachindex(ids))
    nq = 3n
    matrix = zeros(T,nq + 3length(active),nq + 3length(active))
    for (slot,e) in enumerate(active)
        i,j = Tuple(ids[e]) # lower-triangle entry: endpoint, startpoint
        beam,block = beams[e],transfers[e]
        scale = reshape(T[one(T),beam.l,beam.l],1,3)
        compliance = transpose(reshape(normvector(beam),3,1) .* block[1:3,:] .* scale)
        start_transfer = transpose(reshape(T[one(T),inv(beam.l),inv(beam.l)],3,1) .* block[4:6,:] .* scale)
        endpoint = 3(i-1)+1:3i
        startpoint = 3(j-1)+1:3j
        forces = nq+3(slot-1)+1:nq+3slot
        matrix[forces,endpoint] .+= I(3)
        matrix[forces,startpoint] .-= start_transfer
        matrix[forces,forces] .-= compliance
        dx,dy = (sol[3:4,2,e] .- sol[3:4,1,e]) .* beam.l
        _,fx,fy = scaleforce(beam,sol[[1,5,6],1,e])
        geometric = T[0 -fy fx; 0 0 0; 0 0 0]
        force_transfer = T[1 dy -dx; 0 1 0; 0 0 1]
        weight = adj[ids[e]]
        matrix[startpoint,forces] .-= weight .* I(3)
        matrix[endpoint,forces] .+= weight .* force_transfer
        matrix[endpoint,endpoint] .+= weight .* geometric
        matrix[endpoint,startpoint] .-= weight .* geometric
    end
    TangentSystem(matrix,nq),active
end

"""Assemble a constrained physical tangent system for Clamp/Branch graphs.

The return type is `TangentSystem`, not the historical 3n×3n sensitivity
matrix. Use `effective_stiffness` with node DOF indices and check equilibrium
separately. Geometric/state pullbacks are not implemented by the custom rrule.
"""
function admittance_matrix(sol::AbstractArray{T,3},adj,str,beams) where{T}
    transfers = tangent_transfer_data(sol,str,beams)
    first(assemble_tangent_system(sol,adj,beams,transfers))
end

function admittance_matrix_all(sol::AbstractArray{T,N},adj,str,beams) where{T,N}
    # adj = sigmoid(adj)
    idxs = getindices(size(adj,1))
    lensol = length(beams)
    
    prob_func = make_vjp_func(sol,beams,Val(true))
    #dadj Gradient der Steifigkeitsmatrix berechnen  
    ensprob2  =  EnsembleProblem(vjpprob;prob_func = prob_func,
                                # The legacy global matrix uses force inputs and endpoint position seeds.
                                output_func = (bsol,i) ->  (Array(bsol)[[1,5,6],2:4,2] ,false),
                                reduction = (u,data,I) -> reduction_func_admittance!(u,data,idxs[I],sol,adj,beams),
                                u_init = zeros(eltype(adj),3 .* size(adj)...),
                                )
    sol = solve(ensprob2,str.Solver,save_on = false,save_start = true,save_end = true,#save_idxs = ad,#[2,3,4,9,10,11,16,17,18,22,23,24],#
                EnsembleThreads(),
                reltol = 1e-6,abstol = 1e-6,
                trajectories = lensol
                )
    
    return sol.u
end 

function reduction_func_admittance_!((u,data_out),data,I,solfw,adj,beams)
    reduction_func_admittance!(u,data,I,solfw,adj,beams)
    [u,append!(data_out,data)],false
end 
# DOFs use the per-node ordering (ϕ, x, y).
# function _compliance_system(k::AbstractMatrix{T}, dofs::Pair) where {T<:Real}
function _stiffness_system(k::AbstractMatrix{T}, dofs::Pair) where {T<:Real}
    Base.require_one_based_indexing(k)
    size(k, 1) == size(k, 2) || throw(DimensionMismatch("k must be square"))
    fixed, loaded = collect(first(dofs)), collect(last(dofs))
    isempty(loaded) && throw(ArgumentError("at least one loaded DOF is required"))
    for indices in (fixed, loaded)
        all(i -> i isa Integer && 1 <= i <= size(k, 1), indices) || throw(ArgumentError("DOFs must be integer indices within k"))
        allunique(indices) || throw(ArgumentError("DOFs must not contain duplicates"))
    end
    isempty(intersect(fixed, loaded)) || throw(ArgumentError("loaded DOFs must not be fixed"))
    free = setdiff(axes(k, 1), union(fixed, loaded))
    kff = @view k[free, free]
    kaa = @view k[loaded, loaded]
    kaf = @view k[loaded, free]
    kfa = @view k[free, loaded]

    return kff, kfa, kaa, kaf,loaded,free
end

"""Apply the selected machine-epsilon diagonal regularization to the free block."""
function _regularized_stiffness_system(k::AbstractMatrix{T},dofs::Pair) where {T<:Real}
    ids,ke,f = _stiffness_system(k,dofs)
    ke[I(size(ke,1))] .+= eps(T)
    ids,ke,f
end

"""
    effective_stiffness(k, fixed => loaded)

Return k[free, free], with unit loads at the selected global
DOFs and zero incremental displacement at fixed DOFs. All other free DOFs
equilibrate without applied incremental loads. The free block is regularized
by adding `eps(T)` to its diagonal. This is a numerical convention, not proof
that the unregularized physical system is stable or nonsingular.

For one loaded DOF this is its directional compliance (rotation DOFs carry
unit moments). Multiple loaded DOFs define a simultaneous unit-load pattern,
not separate compliances; mixed translation/rotation requires consistent
physical scaling.
"""
function effective_stiffness(k::AbstractMatrix{T}, dofs::Pair) where {T<:Real}
    kff, kfa, kaa, kaf,loaded,free = _stiffness_system(k, dofs)
    ua = ones(T, length(loaded))
    uf = -(kff \ (kfa * ua))
    # Reaktion an den Aktuatorfreiheitsgraden.
    reaction = kaa * ua + kaf * uf
    return dot(ua, reaction)
end

"""
    effective_stiffness(k, fixed => loaded)

Reciprocal of effective_compliance. For one loaded DOF this is the effective
tangent stiffness with the remaining free DOFs relaxed. For several loaded
DOFs it refers to the generalized displacement conjugate to their load pattern.
This corrects the historical behavior, which returned compliance.
"""
function effective_compliance(k::AbstractMatrix{T}, dofs::Pair) where {T<:Real}
    stiffness = effective_stiffness(k, dofs)
    return inv(stiffness)
end

"""Compute mixed stiffness while integrating transfers only for active edges.

At exactly zero weight the scalar response can have only a right derivative;
the corresponding transfer data are computed lazily by the reverse rule.
States and beams are held fixed in that rule.
"""
function mixed_tangent_stiffness(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair) where{T<:AbstractFloat}
    first(_mixed_tangent_stiffness_data(sol,adj,beams,dofs))
end

"""Compute mixed stiffness using already computed beam transfer blocks.

Transfer blocks, states and beams are held fixed in the adjacency pullback.
Provide one block for each candidate edge, including inactive edges when
its one-sided adjacency derivative is needed without a new transfer solve.
"""
function mixed_tangent_stiffness(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair,transfers) where{T<:AbstractFloat}
    first(_mixed_tangent_stiffness_data(sol,adj,beams,dofs,transfers))
end

# Scale equations and unknowns before the rank check and direct solve.
function _balanced_mixed_factor(matrix::AbstractMatrix{T}) where{T<:AbstractFloat}
    all(isfinite,matrix) || throw(ArgumentError("mixed stiffness system contains nonfinite entries"))
    n = size(matrix,1)
    n == 0 && return (lu=lu(Matrix{T}(undef,0,0)),rows=T[],cols=T[])
    row_norm = vec(maximum(abs,matrix;dims=2))
    all(>(zero(T)),row_norm) || throw(ArgumentError("mixed stiffness system has a zero equation"))
    rows = inv.(row_norm)
    scaled = rows .* matrix
    col_norm = vec(maximum(abs,scaled;dims=1))
    all(>(zero(T)),col_norm) || throw(ArgumentError("mixed stiffness system has an unconstrained unknown"))
    cols = inv.(col_norm)
    scaled = scaled .* transpose(cols)
    all(isfinite,scaled) || throw(ArgumentError("scaled mixed stiffness system contains nonfinite entries"))
    numerical_rank = rank(scaled)
    if numerical_rank < n
        @warn "mixed stiffness system is numerically rank-deficient after scaling; attempting direct solve" numerical_rank dimension=n
    end
    (lu=lu(scaled),rows,cols)
end

# Solve the original system, or its transpose, using the same balanced factorization.
function _balanced_mixed_solve(factor,rhs;transposed=false)
    transposed ? factor.rows .* (transpose(factor.lu) \ (factor.cols .* rhs)) : factor.cols .* (factor.lu \ (factor.rows .* rhs))
end

# Assemble active transfers in candidate-edge order; absent edges are not integrated.
function _mixed_tangent_stiffness_data(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair) where{T<:AbstractFloat}
    ids = getindices(size(adj,1))
    active = findall(e -> !iszero(adj[ids[e]]),eachindex(ids))
    blocks = Vector{Union{Nothing,Matrix{T}}}(nothing,length(ids))
    if !isempty(active)
        subset = Tuple(beams[e] for e in active)
        computed = tangent_transfer_data(sol[:,:,active],subset)
        for (slot,e) in enumerate(active)
            blocks[e] = computed[slot]
        end
    end
    _mixed_tangent_stiffness_data(sol,adj,beams,dofs,blocks)
end

# Assemble and solve with supplied transfer blocks; reuse them in the pullback.
function _mixed_tangent_stiffness_data(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair,blocks) where{T<:AbstractFloat}
    ids = getindices(size(adj,1))
    active = findall(e -> !iszero(adj[ids[e]]),eachindex(ids))
    system,_ = assemble_tangent_system(sol,adj,beams,blocks)
    kff,kfa,kaa,kaf,loaded,_ = _stiffness_system(system.matrix,dofs)
    factor = _balanced_mixed_factor(kff)
    ua = ones(T,length(loaded))
    uf = -_balanced_mixed_solve(factor,kfa*ua)
    value = dot(ua,kaa*ua+kaf*uf)
    value,(system,blocks,ids,active,factor,uf)
end

# function effective_movement(k::AbstractMatrix{T},u::Pair{AV,AB}) where{T,AV,AB}
#     nomoveidcs = [u[1]...]
#     moveables = [u[2]...]
#     ids = setdiff(axes(k,1),nomoveidcs)    
#     ke = @view k[ids,ids]
#     f = zeros(T,size(k,1))
#     u = zero(f)
#     u[moveables] .= [1]
#     f[ids] .= ke * u[ids]
#     f
# end

function check_structure(beams,nodes,adj)
    cbeams = reduce(+,1:size(adj,1)-1)
    @assert cbeams == length(beams) "Missing Beams! Need $(cbeams) and got only $(length(beams))"
    @assert size(adj,1) == length(nodes) "Missing Nodes! Need $(size(adj,1)) and got only $(length(nodes))"
end 

function (str::GroundStructure)(x::AbstractMatrix,beams::NamedTuple,nodes::NamedTuple,adj::AbstractMatrix,plt::Bool=false)
    check_structure(beams,nodes,adj)
    return str(x,beams,nodes,adj,Val(plt))
end 

(str::GroundStructure)(x::AbstractMatrix,bn::NamedTuple,adj::AbstractMatrix,plt::Bool = false) = str(x,bn.Beams,bn.Nodes,adj,plt)
# (str::GroundStructure)(x::AbstractMatrix,beams::NamedTuple,nodes::NamedTuple,adj,plt::Bool = false) = str(x,beams,nodes,adj,plt)

function (str::GroundStructure)(residuals::T,values::T,beams::NamedTuple,nodes::NamedTuple,adj::AbstractMatrix) where{T<:AbstractMatrix} #new loss
    sols,beams,nodes = str(values,beams,nodes,adj)
    # sols_ = toArray(sols)
    residuals!(residuals,adj,sols,beams,nodes)
end 

"""Return the lower-triangular candidate-edge weights in beam order."""
function adjacency_factors(adj::AbstractMatrix{T}) where{T}
    ids = getindices(size(adj,1))
    clamp.(adj[ids],zero(T),one(T))
end

"""Write position compatibility residuals scaled by relaxed edge weights."""
function reduceposat_weighted!(res,node::Boundary,beams::NamedTuple,y::AbstractArray{T,3},factors,beamnbrs) where{T}
    for (column,beam) in enumerate(beamnbrs)
        res[:,column] .= factors[beam] .* ([node.ϕ,node.x,node.y] .- scalepos(beams[beam],y[2:4,2,beam],Val(2)))
    end
    nothing
end

"""Write force equilibrium residuals scaled by relaxed edge weights."""
function reduceforceat_weighted!(res,node::Boundary,beams::NamedTuple,y::AbstractArray{T,3},factors,beamidxs) where{T}
    res .= .-node[[6,4,5]]
    for beam in beamidxs[1]
        res .-= factors[beam] .* scaleforce(beams[beam],y[[1,5,6],1,beam])
    end
    for beam in beamidxs[2]
        res .+= factors[beam] .* scaleforce(beams[beam],y[[1,5,6],2,beam])
    end
    nothing
end

function reduceforceat_weighted!(res,node::LinearSlider,beams::NamedTuple,y::AbstractArray{T,3},factors,beamidxs) where{T}
    tmp = similar(res); tmp .= node[[6,4,5]]
    for beam in beamidxs[1]
        tmp .-= factors[beam] .* scaleforce(beams[beam],y[[1,5,6],1,beam])
    end
    for beam in beamidxs[2]
        tmp .+= factors[beam] .* scaleforce(beams[beam],y[[1,5,6],2,beam])
    end
    res[1] = tmp[1]
    res[2] = tmp[2] * cos(node.ϕ) + tmp[3] * sin(node.ϕ)
    res[3] = atan(tmp[3],tmp[2]) - node.ϕ - π / 2f0
    nothing
end

"""
    residuals!(residuals, adj, y, beams, nodes; dfac=false)

Compute force and position residuals. With `dfac=false` (the default), retain the
existing unweighted residual path used by method 2. With `dfac=true`, scale each
beam contribution by its relaxed adjacency value and enable its pullback.
"""
function residuals!(residuals::Matrix,adj::AbstractMatrix,y::AbstractArray,beamstpl,nodestpl;dfac::Bool=false)
    residuals!(residuals,adj,y,beamstpl,nodestpl,Val(dfac))
end

function residuals!(residuals::Matrix,adj::AbstractMatrix{TA},y::AbstractArray{T,N},beamstpl,nodestpl,::Val{false}) where{T,TA,N}
    branches = count(x->!isa(x,Clamp),nodestpl)
    residuals_forces = @view residuals[:,1:branches]
    residuals_positions = @view residuals[:,branches+1:end]
    forces = 1
    for (node,beams) in beamsatnode(adj,nodestpl,beamstpl)
        if forcesatnode(nodestpl[node])
            reduceforceat!(view(residuals_forces,:,forces),nodestpl[node],beamstpl,y,beams)
            forces += 1
        end
        if !isempty(beams[2])
            reduceposat!(view(residuals_positions,:,beams[2]),nodestpl[node],beamstpl,y,beams[2])
        end
    end
    residuals
end

function residuals!(residuals::Matrix,adj::AbstractMatrix{TA},y::AbstractArray{T,N},beamstpl,nodestpl,::Val{true}) where{T,TA,N}
    ids = getindices(size(adj,1))
    length(beamstpl) == length(ids) || throw(ArgumentError("dfac=true requires one candidate beam for every lower-triangular adjacency entry"))
    factors = adjacency_factors(adj)
    branches = count(x->!isa(x,Clamp),nodestpl)
    residuals_forces = @view residuals[:,1:branches]
    residuals_positions = @view residuals[:,branches+1:end]
    forces = 1
    for (node,beams) in beamsatnode(adj,nodestpl,beamstpl)
        if forcesatnode(nodestpl[node])
            reduceforceat_weighted!(view(residuals_forces,:,forces),nodestpl[node],beamstpl,y,factors,beams)
            forces += 1
        end
        if !isempty(beams[2])
            reduceposat_weighted!(view(residuals_positions,:,beams[2]),nodestpl[node],beamstpl,y,factors,beams[2])
        end
    end
    residuals
end

function residuals!(residuals::Matrix,adj::AbstractMatrix,
                    y::EnsembleSolution,bn;dfac::Bool=false)
    residuals!(residuals,adj,toArray(y),bn.Beams,bn.Nodes;dfac=dfac)
end

function residuals!(residuals::Matrix,adj::AbstractMatrix,
                    y::EnsembleSolution,beams,nodes;dfac::Bool=false)
    residuals!(residuals,adj,toArray(y),beams,nodes;dfac=dfac)
end
