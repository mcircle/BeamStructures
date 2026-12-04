CRC.has_mutable_tangent(::BeamElement) = true
CRC.has_mutable_tangent(::Boundary) = true

function CRC.rrule(::typeof(reducevcat),res)
    sol = reducevcat(res)
    function vcat_back(ȳ)
        if isempty(res)
            grads = NoTangent()
        else
            grads = @thunk(collect(eachcol(reshape(ȳ,3,:))))
        end 
        return NoTangent(),grads
    end 

    return sol,vcat_back
end 

function force_sum_cotangent(node::Branch, ȳ, tmp)
    dnode = Tangent{typeof(node)}(;
        mz = -ȳ[1],
        fx = -ȳ[2],
        fy = -ȳ[3],
    )
    return ȳ, dnode
end

function CRC.rrule(::Type{Beam},l,h,w,κ0,E,θs,θe)
    function back_beam(ȳ)
        return NoTangent(),ȳ.l,ȳ.h,ȳ.w,ȳ.κ0,ȳ.E,ȳ.θs,ȳ.θe
    end 
    return Beam(l,h,w,κ0,E,θs,θe),back_beam
end 

function CRC.rrule(::Type{B},x,y,ϕ,fx,fy,mz) where{T<:Real,B<:Boundary{T}}
    function back_boundary(ȳ)
        return NoTangent(),ȳ.x,ȳ.y,ȳ.ϕ,ȳ.fx,ȳ.fy,ȳ.mz
    end 
    return B(x,y,ϕ,fx,fy,mz),back_boundary
end

function CRC.rrule(::typeof(+),b::B,nt::NamedTuple{names,Types}) where{T<:Real,names,Types,B<:Boundary{T}}
    function back_add(ȳ)
        # @show ȳ,NamedTuple{names}(map(x->getproperty(ȳ,x),names)...)
        # nt_ =ZeroTangent() #@thunk(NamedTuple{names}(map(x->getproperty(ȳ,x),names)...))
        nt_ = Tangent{NamedTuple{names,Types}}(;map(x->x => getproperty(ȳ,x),names)...)
        return NoTangent(), ȳ, nt_
    end 
    return b + nt,back_add
end

function scalepos_back(ȳ,y,beam::B) where{T,B<:BeamElement{T}}
    dy = ȳ .* [1,beam.l,beam.l]
    dbeam = Tangent{B}(;l = sum(y[2:3] .* ȳ[2:3] ) ,θe = -ȳ[1])
    return NoTangent(),dbeam, dy,NoTangent() 
end 

function CRC.rrule(::typeof(scalepos),beam::B,y,side::Val{2}) where{T,B<:BeamElement{T}}
    sol = scalepos(beam,y,side)
    sc_back(ȳ) = scalepos_back(ȳ,y,beam)
    return sol,sc_back
end 

function CRC.rrule(::typeof(reduceposat),node::LinearSlider{T},beams,y,beamnbrs) where{T}
    sol = reduceposat(node,beams,y,beamnbrs)
    function reduceposat_back(ȳ)
        rȳ = reshape(ȳ,3,:)
        
        ∂beams= Tangent{typeof(beams)}(;ntuple(x->keys(beams)[x]=>ZeroTangent(),length(beams))...)
        ∂y = zero(y)
        for (n,b) in enumerate(beamnbrs[1])
            _,dbeam,dy,_ = scalepos_back(rȳ[:,n],y[:,n],beams[b])    
            ∂beams -= Tangent{typeof(beams)}(;Symbol(:Beam_,b) => dbeam)
            ∂y[2:4,2,b] .-= dy
        end
        dϕ =  sum(rȳ[1,:])
        dx = sum(rȳ[2,:]) 
        dy = sum(rȳ[3,:]) 
        ds = dx * cos(dϕ) + dy * sin(dϕ)
        dir = node.s*(dx * sum(x->-sin(x),rȳ[1,:]) + dy * sum(x->cos(x),rȳ[1,:]))
        dnode = Tangent{LinearSlider{T}}(;x = dx,y = dy,dir = dir,ϕ = dϕ,s = ds)
        return NoTangent(),dnode,∂beams,∂y,NoTangent()
    end 
    return sol, reduceposat_back
end 

function reduceposat_back(ȳ,∂y,y,
                          beamnbrs::AbstractVector{Int},node::Bo,beams::BT,
                          ∂beams = CRC.zero_tangent(beams),dnode = CRC.zero_tangent(node)) where{beamnames,Tu,Bo,BT<:NamedTuple{beamnames,Tu}}
    
    for (n,b) in enumerate(beamnbrs)
        _,dbeam,dy,_ = scalepos_back(ȳ[:,n],y[2:4,2,b],beams[b])    
        ∂beams -= Tangent{BT}(;beamnames[b] => dbeam)
        @inbounds ∂y[2:4,2,b] .-= dy
    end
    dnode += Tangent{Bo}(;x = sum(ȳ[2,:]),y =  sum(ȳ[3,:]),ϕ = sum(ȳ[1,:]))
    return dnode,∂beams,∂y
end 

function reduceposat_back!(ȳ,∂y,y,
    beamnbrs::AbstractVector{Int},node::Bo,beams::BT,
    ∂beams = CRC.zero_tangent(beams)) where{beamnames,Tu,Bo,BT<:NamedTuple{beamnames,Tu}}
    for (n,b) in enumerate(beamnbrs)
        _,dbeam,dy,_ = scalepos_back(ȳ[:,n],y[2:4,2,b],beams[b])    
        ∂beams -= Tangent{BT}(;beamnames[b] => dbeam)
        @inbounds ∂y[2:4,2,b] .-= dy
    end
    return ∂beams
end 

function CRC.rrule(::typeof(reduceposat),node::Bo,beams::BT,y,beamnbrs) where{T,Bo<:Boundary{T},BT<:NamedTuple} 
    sol = reduceposat(node,beams,y,beamnbrs)
    
    function reducepose_back(ȳ,∂y = zero(y))
        dnode,∂beams,∂y =  reduceposat_back(ȳ,∂y,y,beamnbrs,node,beams)
        return NoTangent(),dnode,∂beams,∂y,NoTangent()
    end
    return sol, reduceposat_back
end 

"""Accumulate the weighted position-residual pullback for one node."""
function reduceposat_weighted_back!(ȳ,∂y,∂factors,y,factors,
                                    beamnbrs::AbstractVector{Int},
                                    node::Bo,beams::BT,
                                    ∂beams=CRC.zero_tangent(beams),
                                    dnode=CRC.zero_tangent(node)) where{names,Types,Bo,BT<:NamedTuple{names,Types}}
    for (column,beam) in enumerate(beamnbrs)
        position,position_back = CRC.rrule(
            scalepos,beams[beam],y[2:4,2,beam],Val(2))
        difference = @SVector [node.ϕ-position[1],
                               node.x-position[2],
                               node.y-position[3]]
        ∂factors[beam] += dot(ȳ[:,column],difference)
        _,dbeam,dy,_ = position_back(-factors[beam] .* ȳ[:,column])
        ∂beams += Tangent{BT}(;names[beam] => dbeam)
        ∂y[2:4,2,beam] .+= dy
        dnode += Tangent{Bo}(;
            ϕ=factors[beam] * ȳ[1,column],
            x=factors[beam] * ȳ[2,column],
            y=factors[beam] * ȳ[3,column])
    end
    ∂beams,dnode
end

# function pullback_normfactor(ȳ,b::BeamElement{T}) where{T}
#     nom = normfactor(b)
#     ∂b = Tangent{typeof(b)}(;
#         h = (-3  * ȳ * nom / b.h) ,
#         w = - ȳ * nom / b.w ,
#         E = - ȳ * nom / b.E
#     )
#     return (NoTangent(), ∂b)
# end

# function CRC.rrule(::typeof(normfactor), b::B) where{T,B<:BeamElement{T}}
#     y = normfactor(b)
#     pullback_norm(ȳ) = pullback_normfactor(ȳ,b)
#     return y, pullback_norm
# end

function pullback_normfactor_m(ȳ,b::B,nom) where{T,B<:BeamElement{T}}
    
    ∂b = Tangent{B}(;
        l = ȳ  * nom ,
        h = (-3 * b.l * ȳ * nom / b.h) ,
        w = -b.l * ȳ * nom / b.w ,
        E = -b.l * ȳ * nom / b.E
    )
    return (NoTangent(), ∂b)
end

function CRC.rrule(::typeof(normfactor_m), b::B) where{T,B<:BeamElement{T}}
    nf = normfactor(b)
    pullback_norm_m(ȳ) = pullback_normfactor_m(ȳ,b,nf)
    return b.l * nf, pullback_norm_m
end

function pullback_normfactor_f(ȳ,b::B) where{T,B<:BeamElement{T}}
    nf = normfactor_f(b)
    ∂b = Tangent{B}(;
        l = 2 * ȳ * nf / b.l,
        h = -3 * ȳ * nf / b.h,
        w = -ȳ * nf / b.w,
        E = -ȳ * nf / b.E,
    )
    return (NoTangent(), ∂b)
end

function CRC.rrule(::typeof(normfactor_f), b::B) where{T,B<:BeamElement{T}}
    y = normfactor_f(b)
    pullback_norm_f(ȳ) = pullback_normfactor_f(ȳ,b)
    return y, pullback_norm_f
end

function pullback_normvector(ȳ,b::BeamElement{T},nom) where{T}
    all(ȳ .== 0) && return (NoTangent(),ZeroTangent())
    # ȳ = CRC.unthunk(ȳ)
    # Ableitung von m nach b-Parametern
    ∂m_l = nom / b.l
    ∂m_h = -3 * nom / b.h
    ∂m_w = - nom / b.w
    ∂m_E = - nom / b.E
    # Ableitung von f = b.l * m nach b-Parametern

    ∂f_l = 2 * nom
    ∂f_h = b.l * ∂m_h # -3f/b.h = -3 * nom * b.l / b.h 
    ∂f_w = b.l * ∂m_w
    ∂f_E = b.l * ∂m_E
    dy_f = ȳ[2] + ȳ[3]
    # Zusammenführen (ȳ = [ȳ_m, ȳ_f1, ȳ_f2])
   ∂beam = Tangent{typeof(b)}(;
        l = ȳ[1] * ∂m_l + dy_f * ∂f_l,
        h = ȳ[1] * ∂m_h + dy_f * ∂f_h,
        w = ȳ[1] * ∂m_w + dy_f * ∂f_w,
        E = ȳ[1] * ∂m_E + dy_f * ∂f_E,
    )
    return (NoTangent(), ∂beam)
end

function CRC.rrule(::typeof(normvector), b::B) where{T,B<:BeamElement{T}}
    y = normfactor_m(b)

    pullback_norm(ȳ) = pullback_normvector(ȳ,b,y)
    return y .* [one(T),b.l,b.l], pullback_norm
end

function pullback_scaleforce(ȳ,y,b,::Val{false})
    m = normfactor_m(b)
    f = b.l * m
    ∂y = @SVector [ȳ[1] / m, ȳ[2] / f,ȳ[3] / f]
    return (NoTangent(),∂y,ZeroTangent())
end

function pullback_scaleforce(ȳ,y,b,::Val{true})

    m = normfactor_m(b)
    f = b.l * m
    ∂y = @SVector [-ȳ[1] / m,-ȳ[2] / f,-ȳ[3] / f]
    ∂nv = @SVector [-ȳ[1] * y[1] / m^2, -ȳ[2] * y[2] / f^2, -ȳ[3] * y[3] / f^2]
    ∂beam = pullback_normvector(∂nv,b,m)[2]
    return (NoTangent(),∂beam,∂y)
end 

function CRC.rrule(::typeof(scaleforce),b::B,y) where{T,B<:BeamElement{T}}
    nv , pb_nv = CRC.rrule(normvector, b)

    result =  y ./ nv
    
    function pullback(ȳ)
        ∂y = ȳ ./ nv
        ∂nv = - ∂y .* y ./ nv 
        _, ∂beam = pb_nv(∂nv)
        return (NoTangent(),∂beam,∂y)
    end
    
    return result, pullback
end

function gettangent(beam::B,node,xb,yb,θb,κb::AbstractVector{T}) where{B<:BeamElement,T<:Real} 
    
    dl = -node.x/beam.l^2 * xb - node.y/beam.l^2 * yb + only(κb * beam.κ0)
    dκ0 = only(beam.l * κb)
    return Tangent{B}(;l = dl,κ0 = dκ0,θs = θb)
end 

function gettangent(beam::B,node,xb,yb,θb,κb::AbstractVector{T}) where{B<:CurvedBeam,T<:Real}

    dl = -node.x/beam.l^2 * xb - node.y/beam.l^2 * yb 
    if length(κb) > 1
        dl += reduce(+,beam.κ0 .* κb)
        dκ0 = beam.l .* κb
    else
        dκ0 = zeros(T,5)
    end

    return Tangent{B}(;l = dl,κ0 = dκ0,θs = θb)
end 

function pullback_init_beam(ȳ,node::No,beam::B,pars) where{BT,B<:BeamElement{BT},No<:Boundary{T} where{T}}
    @inbounds mb,θb,xb,yb,fxb,fyb,κb... = ȳ
    @inbounds m,fx,fy = pars 
    normf = normfactor_m(beam)
    _,∂beam = pullback_normvector([mb * m, fxb * fx,fyb * fy],beam,normf)
    ∂beam += gettangent(beam,node,xb,yb,θb,κb)
    return ∂beam
end 

function pullback_init_node(ȳ,::Type{No},beam::B) where{BT,B<:BeamElement{BT},No<:Boundary{T} where{T}}
    @inbounds θb,xb,yb = ȳ
    ∂node = Tangent{No}(;x = xb/beam.l,y=yb/beam.l,ϕ = θb)
    return ∂node
end 
function pullback_init_forces(ȳ,beam::B,pars) where{BT,B<:BeamElement{BT}}
    @inbounds mb,fxb,fyb = ȳ
    @inbounds m,fx,fy = pars 
    normf = normfactor(beam)
    ∂pars =  @SVector [mb * normf * beam.l,fxb * normf * beam.l^2,fyb * normf * beam.l^2]
    return ∂pars
end 

function CRC.rrule(::typeof(initialize_beam),node::No,beam::BeamElement{BT},pars::AbstractVector) where{BT,No<:Boundary}
    x,y,θ0, = node.x,node.y,node.ϕ
    l,θs,κ = beam.l,beam.θs,beam.κ0
    m,fx,fy = pars .* normvector(beam) #am Balkenelement
    result = @SVector [m,θ0 + θs,x./l,y./l,fx,fy,κ*l]
    function init_beam_back(ȳ) 
        dbeam = pullback_init_beam(ȳ,node,beam,pars)
        dnode = pullback_init_node(ȳ,typeof(node),beam)
        dpars = pullback_init_forces(ȳ,beam,pars)
        return NoTangent(),dnode,dbeam,dpars
    end 
    return result, init_beam_back
end 

function init_u0_pullback(ȳ,beams::BT,nodes::NT,pars,nodepos,i,symbolcache) where{BT<:NamedTuple,NT<:NamedTuple}
           
    ∂pars = zero(pars)
    dbeam = pullback_init_beam(ȳ,nodes[nodepos[i]],beams[i],pars[:,i])
    dnode = pullback_init_node(ȳ,typeof(nodes[nodepos[i]]),beams[i])
    ∂pars[:,i] += pullback_init_forces(ȳ,beams[i],pars[:,i])
    ∂beams = Tangent{typeof(beams)}(;symbolcache[1][i] => dbeam)
    ∂nodes = Tangent{typeof(nodes)}(;symbolcache[2][nodepos[1]] => dnode)
    return NoTangent(), ∂beams,∂nodes,∂pars,NoTangent(),NoTangent()
end 

function CRC.rrule(::typeof(initialize_beam),beams::NamedTuple,nodes::NamedTuple,pars,x_idxs::Number,i::Int)
    result = initialize_beam(nodes[x_idxs],beams[i],pars[:,x_idxs])
    symbolcache = (keys(beams),keys(nodes))
    init_u0_back(ȳ) = init_u0_pullback(ȳ,beams,nodes,pars,x_idxs,i,symbolcache)
    result,init_u0_back
end 

function CRC.rrule(::typeof(initialize_beam),beams::NamedTuple,nodes::NamedTuple,pars,idxs::AbstractVector,i::Int)
    x_idxs = idxs[i]
    result = initialize_beam(nodes[x_idxs],beams[i],pars[:,x_idxs])
    symbolcache = (keys(beams),keys(nodes))  
    init_u0_back(ȳ) = init_u0_pullback(ȳ,beams,nodes,pars,idxs,i,symbolcache)
    result,init_u0_back
end 

function forcesbackatend!(∂y,∂beams::CRC.AbstractTangent,ȳ,y,beams::NamedTuple{names,BT},idxs) where{names,BT}
    isempty(idxs) && return ∂beams
    y_ = @view y[[1,5,6],2,idxs]
    ∂y_ = @view ∂y[[1,5,6],2,idxs] 
    for (n,b) in enumerate(idxs) 
        _,dbeam,dy = pullback_scaleforce(ȳ,y_[:,n],beams[b],Val(true))
        ∂beams += Tangent{NamedTuple{names,BT}}(;names[b] => dbeam)
        ∂y_[:,n] .-= dy
    end
    return ∂beams
end 

function forcesbackatstart!(∂y,∂beams::CRC.AbstractTangent,ȳ,y,beams::NamedTuple{names,BT},idxs) where{names,BT}
    isempty(idxs) && return ∂beams
    y_ = @view y[[1,5,6],1,idxs]
    ∂y_ = @view ∂y[[1,5,6],1,idxs] 
    for (n,b) in enumerate(idxs) 
        _,dbeam,dy = pullback_scaleforce(ȳ,y_[:,n],beams[b],Val(true))
        ∂beams -= Tangent{NamedTuple{names,BT}}(;names[b] => dbeam)
        ∂y_[:,n] .+= dy
    end
    return ∂beams
end

function force_bound_back(ȳ,∂y,y,beams,idxs,∂beams::Tangent{BT} = CRC.zero_tangent(beams)) where{BT}
    ∂beams = forcesbackatend!(∂y,∂beams,ȳ,y,beams,idxs[2])
    ∂beams = forcesbackatstart!(∂y,∂beams,ȳ,y,beams,idxs[1])
    return ∂beams, ZeroTangent()
end 

force_bound_back(ȳ,∂y,y,beams,idxs,∂beams,::B) where{T,B<:Boundary{T}} = force_bound_back(ȳ,∂y,y,beams,idxs,∂beams)

"""Backpropagate Branch force equilibrium using the physical beam ends."""
function force_bound_back(ȳ,∂y,y,beams,idxs,∂beams,node::Branch)
    ∂beams,_ = force_bound_back(ȳ,∂y,y,beams,force_equilibrium_sides(node,idxs),∂beams)
    dnode = Tangent{typeof(node)}(;mz=-ȳ[1],fx=-ȳ[2],fy=-ȳ[3])
    ∂beams,dnode
end

# Pull back the unprojected slider force sum before its angular projection.
function force_bound_back(ȳ,∂y,y,beams,idxs,∂beams,node::No) where{T,No<:LinearSlider{T}}
    tmp = weighted_force_sum(node,beams,y,ones(eltype(y),length(beams)),idxs)
    force_ȳ,dnode = force_sum_cotangent(node,ȳ,tmp)
    ∂beams,_ = force_bound_back(force_ȳ,∂y,y,beams,idxs,∂beams)
    return ∂beams,dnode
end

"""Map a force-residual cotangent to the unprojected nodal force sum."""
force_sum_cotangent(node::Boundary,ȳ,tmp) = (ȳ,CRC.zero_tangent(node))

function force_sum_cotangent(node::LinearSlider,ȳ,tmp)
    sine,cosine = sincos(node.ϕ)
    denominator = tmp[2]^2 + tmp[3]^2
    tmp̄ = @SVector [
        ȳ[1],
        ȳ[2] * cosine - ȳ[3] * tmp[3] / denominator,
        ȳ[2] * sine + ȳ[3] * tmp[2] / denominator,
    ]
    dnode = Tangent{typeof(node)}(;
        ϕ=ȳ[2] * (-tmp[2] * sine + tmp[3] * cosine) - ȳ[3],
        mz=tmp̄[1], fx=tmp̄[2], fy=tmp̄[3])
    tmp̄,dnode
end

# Reconstruct the unprojected force sum: slider projection needs the raw vector.
initial_weighted_force(node::Boundary) = .-node[[6,4,5]]
initial_weighted_force(node::LinearSlider) = copy(node[[6,4,5]])

function weighted_force_sum(node::Boundary,beams,y,factors,beamidxs)
    tmp = initial_weighted_force(node)
    for beam in beamidxs[1]
        tmp .-= factors[beam] .* scaleforce(beams[beam],y[[1,5,6],1,beam])
    end
    for beam in beamidxs[2]
        tmp .+= factors[beam] .* scaleforce(beams[beam],y[[1,5,6],2,beam])
    end
    tmp
end
"""Accumulate the weighted force-residual pullback for one node."""
function reduceforceat_weighted_back!(ȳ,∂y,∂factors,y,factors,beamidxs,node::Bo,beams::BT,
                                      ∂beams=CRC.zero_tangent(beams)) where{names,Types,Bo,BT<:NamedTuple{names,Types}}
    tmp = weighted_force_sum(node,beams,y,factors,beamidxs)
    force_ȳ,dnode = force_sum_cotangent(node,ȳ,tmp)
    beamidxs = force_equilibrium_sides(node,beamidxs)
    for beam in beamidxs[1]
        values = y[[1,5,6],1,beam]
        force,force_back = CRC.rrule(scaleforce,beams[beam],values)
        ∂factors[beam] -= dot(force_ȳ,force)
        _,dbeam,dy = force_back(-factors[beam] .* force_ȳ)
        ∂beams += Tangent{BT}(;names[beam] => dbeam)
        ∂y[[1,5,6],1,beam] .+= dy
    end
    for beam in beamidxs[2]
        values = y[[1,5,6],2,beam]
        force,force_back = CRC.rrule(scaleforce,beams[beam],values)
        ∂factors[beam] += dot(force_ȳ,force)
        _,dbeam,dy = force_back(factors[beam] .* force_ȳ)
        ∂beams += Tangent{BT}(;names[beam] => dbeam)
        ∂y[[1,5,6],2,beam] .+= dy
    end
    ∂beams,dnode
end

@non_differentiable reduceforceat(n::Clamp,beams,y,idxs) 

function CRC.rrule(::typeof(residuals!),residuals,str::Structure,y,beamtpl::BT,nodetpl::NT) where{BT<:NamedTuple,NT<:NamedTuple}
    ind = 1
    adj = str.AdjMat
    branches = filter(x->canchangeposition(nodetpl[x]),eachindex(nodetpl))
    nbr_branches = length(branches)
    residuals_forces = @view residuals[:,1:nbr_branches]
    residuals_positions = @view residuals[:,nbr_branches+1:end]
    forces = 1

    for (node,beams) in beamsatnode(adj,nodetpl,beamtpl)
        
        if forcesatnode(nodetpl[node])
            reduceforceat!(view(residuals_forces,:,forces),nodetpl[node],beamtpl,y,beams)
            forces += 1
        end 
        if !isempty(beams[2])
            reduceposat!(view(residuals_positions,:,beams[2]),nodetpl[node],beamtpl,y,beams[2])
        end  
    end

    function residuals!_back(ȳt)
        ȳ = CRC.unthunk(ȳt)
        ∂res = ZeroTangent()
        ∂y = zero(y) 
        dstr = NoTangent()

        ȳ_forces = @view ȳ[:,1:nbr_branches] #similar(y,Float32,3,nbr_branches)         #
        ȳ_positions = @view ȳ[:,nbr_branches+1:end] # similar(y,Float32,3,length(beamtpl))   #
  
        ∂beams = CRC.zero_tangent(beamtpl)       
        ∂nodes = CRC.zero_tangent(nodetpl)
        forcenbr = 1

        for (node,beams) in beamsatnode(adj,nodetpl,beamtpl)
            
            if forcesatnode(nodetpl[node])
                ∂beams,dnode = force_bound_back(view(ȳ_forces,:,forcenbr),∂y,y,beamtpl,beams,∂beams,nodetpl[node])
                ∂nodes += Tangent{NT}(;node => dnode)
                forcenbr += 1
            end
            if !isempty(beams[2])
                
                ∂beams = reduceposat_back!(view(ȳ_positions,:,beams[2]),∂y,y,beams[2],nodetpl[node],beamtpl,∂beams)
                ∂nodes += Tangent{NT}(;node =>  Tangent{typeof(nodetpl[node])}(;x = sum(ȳ_positions[2,beams[2]]),y =  sum(ȳ_positions[3,beams[2]]),ϕ = sum(ȳ_positions[1,beams[2]])))
               
                # @show ∂nodes[node]
            end
            
        end 

        return NoTangent(),∂res,dstr,∂y,∂beams,∂nodes
    end 

    return residuals,residuals!_back
end 


function CRC.rrule(::typeof(residuals!),residuals::Matrix,str::Structure,y::EnsembleSolution,beamtpl::BT,nodetpl::NT) where{BT<:NamedTuple,NT<:NamedTuple}
    y = toArray(y)
    res,back = rrule(residuals!,residuals,str,y,beamtpl,nodetpl)
    return res,back
end

function CRC.rrule(::typeof(residuals!),residuals::AbstractMatrix,
                   adj::AbstractMatrix,y::AbstractArray,
                   beamtpl::BT,nodetpl::NT,::Val{false}) where{BT<:NamedTuple,NT<:NamedTuple}
    result = residuals!(residuals,adj,y,beamtpl,nodetpl,Val(false))
    branches = filter(x->canchangeposition(nodetpl[x]),eachindex(nodetpl))
    nbr_branches = length(branches)
    function residuals!_back(ȳ)
        ȳ_ = CRC.unthunk(ȳ)
        ∂res = @thunk(CRC.zero_tangent(residuals))
        ∂y = zero(y)
        ∂adj = zero(adj)
        ∂beams = CRC.zero_tangent(beamtpl)         
        ∂nodes = CRC.zero_tangent(nodetpl) 

        ȳ_forces = @view ȳ_[:,1:nbr_branches]
        ȳ_positions = @view ȳ_[:,nbr_branches+1:end]
        forcenbr = 1

        for (node,beams) in beamsatnode(adj,nodetpl,beamtpl)
            
            if forcesatnode(nodetpl[node])
                ∂beams,dnode = force_bound_back(view(ȳ_forces,:,forcenbr),∂y,y,beamtpl,beams,∂beams,nodetpl[node])
                ∂nodes += Tangent{NT}(;node => dnode)
                forcenbr += 1
            end
            if !isempty(beams[2])
                ∂beams = reduceposat_back!(view(ȳ_positions,:,beams[2]),∂y,y,beams[2],nodetpl[node],beamtpl,∂beams)
                ∂nodes += Tangent{NT}(;node =>  Tangent{typeof(nodetpl[node])}(;x = sum(ȳ_positions[2,beams[2]]),y =  sum(ȳ_positions[3,beams[2]]),ϕ = sum(ȳ_positions[1,beams[2]])))
                
                # @show ∂nodes[node]
            end
        end 
        return NoTangent(),∂res,∂adj,∂y,∂beams,∂nodes,NoTangent()
    end    
    result,residuals!_back
end

"""Accumulate candidate-edge cotangents in the lower adjacency triangle."""
function adjacency_factor_back!(∂adj,∂factors,adj)
    for (beam,index) in enumerate(getindices(size(adj,1)))
        value = adj[index]
        if zero(value) <= value <= one(value)
            ∂adj[index] += ∂factors[beam]
        end
    end
    ∂adj
end

function CRC.rrule(::typeof(residuals!),residuals::AbstractMatrix,
                   adj::AbstractMatrix,y::AbstractArray,
                   beamtpl::BT,nodetpl::NT,::Val{true}) where{BT<:NamedTuple,NT<:NamedTuple}
    result = residuals!(residuals,adj,y,beamtpl,nodetpl,Val(true))
    factors = adjacency_factors(adj)
    branches = filter(x->canchangeposition(nodetpl[x]),eachindex(nodetpl))
    nbr_branches = length(branches)
    function residuals!_back(ȳ)
        ȳ_ = CRC.unthunk(ȳ)
        ∂res = @thunk(CRC.zero_tangent(residuals))
        ∂adj = zero(adj)
        ∂factors = zero(factors)
        ∂y = zero(y)
        ∂beams = CRC.zero_tangent(beamtpl)
        ∂nodes = CRC.zero_tangent(nodetpl)
        ȳ_forces = @view ȳ_[:,1:nbr_branches]
        ȳ_positions = @view ȳ_[:,nbr_branches+1:end]
        force_column = 1
        for (node,beams) in beamsatnode(adj,nodetpl,beamtpl)
            dnode = CRC.zero_tangent(nodetpl[node])
            if forcesatnode(nodetpl[node])
                ∂beams,dnode = reduceforceat_weighted_back!(
                    view(ȳ_forces,:,force_column),∂y,∂factors,y,factors,
                    beams,nodetpl[node],beamtpl,∂beams)
                force_column += 1
            end
            if !isempty(beams[2])
                ∂beams,dnode = reduceposat_weighted_back!(
                    view(ȳ_positions,:,beams[2]),∂y,∂factors,y,factors,
                    beams[2],nodetpl[node],beamtpl,∂beams,dnode)
            end
            ∂nodes += Tangent{NT}(;node => dnode)
        end
        adjacency_factor_back!(∂adj,∂factors,adj)
        return NoTangent(),∂res,∂adj,∂y,∂beams,∂nodes,NoTangent()
    end
    result,residuals!_back
end

function CRC.rrule(::typeof(residuals!),residuals::AbstractMatrix,
                   adj::AbstractMatrix,y::AbstractArray,
                   beams::NamedTuple,nodes::NamedTuple;dfac::Bool=false)
    result,back = CRC.rrule(
        residuals!,residuals,adj,y,beams,nodes,Val(dfac))
    function keyword_back(ȳ)
        _,∂res,∂adj,∂y,∂beams,∂nodes,_ = back(ȳ)
        NoTangent(),∂res,∂adj,∂y,∂beams,∂nodes
    end
    result,keyword_back
end

function CRC.rrule(::typeof(residuals!),residuals::Matrix,
                   adj::AbstractMatrix,y::EnsembleSolution,beams,nodes;
                   dfac::Bool=false)
    CRC.rrule(residuals!,residuals,adj,toArray(y),beams,nodes;dfac=dfac)
end

function CRC.rrule(::Type{BT}, x,y,θ,fx,fy,mz) where{BT<:Boundary{T}} where{T}
    Bar_pullback(ȳ) = (NoTangent(),ȳ.x,ȳ.y,ȳ.θ,ȳ.fx,ȳ.fy,ȳ.mz)
    return BT(x,y,θ,fx,fy,mz), Bar_pullback
end
function CRC.rrule(::Type{Clamp{T}}, x,y,θ,fx,fy,mz) where{T}
    Bar_pullback(ȳ) = (NoTangent(),ȳ.x,ȳ.y,ȳ.θ,ȳ.fx,ȳ.fy,ȳ.mz)
    return Clamp{T}(x,y,θ,fx,fy,mz), Bar_pullback
end

function CRC.rrule(::typeof(+),a::BT,b::BT) where{BT<:Boundary{T}} where{T}
    backaddb(ȳ) = (NoTangent(), ȳ,ȳ)
    return a + b,backaddb
end 

function CRC.rrule(::typeof(addposition),mv::LinearSlider{BT},disp) where{BT}
    res = addposition(mv,disp)
    function addpos_back_x(ȳ)
        return NoTangent(),ȳ,ȳ.s
    end
    return res,addpos_back_x
end 

function CRC.rrule(::typeof(addposition),mv::Joint{BT},disp) where{BT}
    res = addposition(mv,disp)
    function addpos_back_x(ȳ)
        return NoTangent(),ȳ,ȳ.ϕ
    end
    return res,addpos_back_x
end 

function CRC.rrule(::typeof(addpositions),nodes::NamedTuple{names,NT},xpos::AbstractMatrix{T}) where{names,T,NT}
    # branches = Vector{Int}
    newnodes = Vector{Pair{Symbol,Boundary}}(undef, size(xpos,2))
    n = 0
    pullbacknodes = Vector{Symbol}(undef,size(xpos,2))
    for node in names
        if canchangeposition(nodes[node])            
            n += 1
            newnode = addposition(nodes[node],xpos[:,n])
            @inbounds pullbacknodes[n] = node
            @inbounds newnodes[n] = node => newnode
        end 
    end
    function addpos_back(ȳ,∂xpos = zero(xpos)) 
        for (colx,node) in zip(eachcol(∂xpos),pullbacknodes)
            @inbounds colx[1] += ȳ[node].x
            @inbounds colx[2] += ȳ[node].y
            @inbounds colx[3] += ȳ[node].ϕ
        end
        return NoTangent(),ZeroTangent(),∂xpos
    end 
    return merge(nodes,newnodes),addpos_back
end

function split_primals(x::AbstractVecOrMat{T},beam::B) where{T,B<:BeamElement{T}}
    λ_jvp = @view x[1:7]

    # λ_ode = @view x[end-6:end]
    forces = @view x[[1,5,6]]
    positions = @view x[2:4]
    return λ_jvp,forces,positions
end 

function split_primals(x::AbstractVecOrMat{T},beam::CurvedBeam) where{T}
    λ_jvp = @view x[1:6+length(beam.κ0)]
    # @show λ_jvp[7:end] 
    forces = @view x[[1,5,6]]
    positions = @view x[2:4]
    # @show x[end-6:end]
    return λ_jvp,forces,positions
end 

function output_func(u,beams::NamedTuple{beamnames,BT},nodes::NamedTuple{nodenames,NT},nodepos,x,i) where{beamnames,nodenames,BT,NT}
    x_idxs = nodepos[i]

    λ_jvp,λ_forces,λ_positions = split_primals(u[end],beams[i])
    ∂xforces = pullback_init_forces(λ_forces,beams[i],x[:,i]) 
    ∂beams = Tangent{NamedTuple{beamnames,BT}}(;beamnames[i] => pullback_init_beam(λ_jvp,nodes[x_idxs],beams[i],x[:,i]))
    ∂nodes = Tangent{NamedTuple{nodenames,NT}}(;nodenames[x_idxs] => pullback_init_node(λ_positions,typeof(nodes[x_idxs]),beams[i]))
    (∂beams,∂nodes,∂xforces),false
end 
output_func(u::ODESolution,beams::NamedTuple{beamnames,BT},nodes::NamedTuple{nodenames,NT},nodepos,x,i) where{beamnames,nodenames,BT,NT} = output_func(u.u,beams,nodes,nodepos,x,i)

function reduction_func!(u,data,I)
    
    for ((∂beam,∂node,∂xforces),i) in zip(data,I)
        
        @inbounds u[1][:,i] .+= ∂xforces
        u[2] += ∂beam
        u[3] += ∂node
    end 
    u,false
end 

@generated function generate_tangent(x::T,primal) where{T<:Union{BeamElement,Boundary}}

    quote
        CRC.Tangent{$T}(;$CRC.backing(primal)...)  
    end

end 
generate_tangent(x::T,primal::ZeroTangent) where{T<:Union{BeamElement,Boundary}} = primal



@generated function generate_tangent(::Val{N}, x::NamedTuple{Nt,BN}, primals) where {N,Nt,BN<:NTuple{N,Union{BeamElement,Boundary}}}

    fields = Expr(:tuple)
    for i = 1:N
        push!(fields.args, :(Nt[$i] => $generate_tangent(x[$i],primals[$i])))
    end
    quote
        CRC.Tangent{NamedTuple{$Nt,$BN}}(;$fields...)  
    end
end

function u_init(x, beams,nodes,dbeams,dnodes)
   
    [x,
    generate_tangent(Val(length(beams)), beams, dbeams),
    generate_tangent(Val(length(nodes)), nodes, dnodes)
    ]
end 


function initialize_u0_vjp(x::AbstractVector{T},solforwardatend,beam::Beam) where{T}
    u0 = Vector{T}(undef,14)
    @inbounds u0[1:7] .= x # Primals 
    @inbounds u0[8:14] .= solforwardatend # sol at end of beam to diff backwards 
    return u0,SciMLBase.NullParameters()
end 

function initialize_u0_vjp(solforwardatend::AbstractArray{T,N},beam::Beam) where{T,N}
    u0 = zeros(T,14,3)
    for i in 1:3
        @inbounds u0[1+i,i] = one(T)
        @inbounds u0[8:14,i] .= solforwardatend # sol at end of beam to diff backwards 
    end
    return u0,SciMLBase.NullParameters()
end 

function initialize_u0_vjp(solforwardatend::AbstractArray{T,N},beam::Beam,::Val{true}) where{T,N}
    u0 = zeros(T,14,6)
    for i in 1:6
        @inbounds u0[i,i] = one(T)
        @inbounds u0[8:14,i] .= solforwardatend # sol at end of beam to diff backwards 
    end
    return u0,SciMLBase.NullParameters()
end 

function initialize_u0_vjp(x::AbstractVector{T},solforward::AbstractArray{T,N},beam::CurvedBeam{T}) where{T,N}
    u0 = Vector{T}(undef,13 + length(beam.κ0))
    fill!(u0,zero(T))
    @inbounds u0[1:7] .= x # Primals
                # u0[2:4] .= zero(T)
    @inbounds u0[end-6:end] .= solforward # sol at end of beam to diff backwards
    # @inbounds u0[7:end-7] .-= beam.κ0.*beam.l #curvature pars to diff backwards
    return u0,beam.κ0.*beam.l
end 

function make_vjp_func(∂sol,solforward::Array{T,3},beams::BT) where{BT,T}
    (prob,ctx) -> begin
        u0,p = initialize_u0_vjp(view(∂sol,:,2,ctx.sim_id),view(solforward,:,2,ctx.sim_id),beams[ctx.sim_id])
        remake(prob;u0 = u0,p = p)
    end
    
end

function make_vjp_func(∂sol,solforward::Array{T,3},beams::BT,v::Val{true}) where{BT,T}
    (prob,ctx) -> begin
        u0,p = initialize_u0_vjp(view(solforward,:,2,ctx.sim_id),beams[ctx.sim_id],v)
        remake(prob;u0 = u0,p = p)
    end
    
end

# Build six independent endpoint VJPs for every beam.
function make_vjp_func(solforward::Array{T,3},beams::BT,v::Val{true}) where{BT,T}
    (prob,ctx) -> begin
        u0,p = initialize_u0_vjp(view(solforward,:,2,ctx.sim_id),beams[ctx.sim_id],v)
        remake(prob;u0 = u0,p = p)
    end
end


function make_vjp_func(solforward::Array{T,3},beams::BT) where{BT,T}
    (prob,ctx) -> begin
        u0,p = initialize_u0_vjp(solforward[:,2,ctx.sim_id],beams[ctx.sim_id])
        remake(prob;u0 = u0,p = p)
    end
    
end

function make_output_func(beams::BT, nodes_::NT, nodepos,xforces) where{BT,NT}
    (sol,ctx) -> output_func(sol.u,beams,nodes_,nodepos,xforces,ctx.sim_id)
end

function CRC.rrule(str::Structure,x::AbstractArray{T,N},beams::NamedTuple{beamnames,BT},nodes::NamedTuple{nodenames,NT}) where{T,N,beamnames,BT,nodenames,NT}
    
    nodepos = getstartnodes(str)
    anz = count(x->canchangeposition(x),values(nodes))
    xpos = @view x[:,1:anz]
    xforces = @view x[:,anz+1:end]
    out = Array{T,3}(undef,7,2,length(beams))
    nodes_,change_pullback = CRC.rrule(addpositions,nodes,xpos)
    
    prob_func = make_prob_func(beams, nodes_, xforces, nodepos)

    ensprob = EnsembleProblem(prob;prob_func = prob_func,
                                output_func = output_function_,
                                reduction = reduction_funcF!,
                                u_init = out
                              )

    solve(ensprob,str.Solver,
                EnsembleThreads(),
                save_on = false,save_start=true,save_end = true,
                reltol = 1e-6,abstol = 1e-6,
                trajectories = length(beams),verbose=DEVerbosity(SciMLLogging.None()),
                )
 
    function back_ode(ȳ)
        @inbounds ∂sol,∂Beams,∂Nodes = ȳ
        dsol = CRC.unthunk(∂sol)
        ∂x = CRC.zero_tangent(x)

        ∂xpos = @view ∂x[:,1:anz] # = zeros(T,size(x,1), anz)

        ∂xforces = @view ∂x[:,anz+1:end] # similar(x, size(x,1), size(x,2) - anz) 
        for i in 1:length(beams)
            @inbounds ∂xforces[:,i] .= dsol[[1,5,6],1,i] .* normvector(beams[i])
        end

        prob_funcjvp = make_vjp_func(dsol,out,beams)
        output_func = make_output_func(beams, nodes_, nodepos, xforces)
        ensprobjvp  =  EnsembleProblem(vjpprob;prob_func = prob_funcjvp,
                                    output_func =output_func,
                                    reduction = (u,data,I) -> reduction_func!(u,data,I),
                                    u_init = u_init(∂xforces,beams,nodes_,∂Beams,∂Nodes),
                                    )

        solp = solve(ensprobjvp,str.Solver,
                    EnsembleThreads(),
                    save_on = false,save_start=true,save_end = true,
                    reltol = 1e-6,abstol = 1e-6,
                    verbose=DEVerbosity(SciMLLogging.None()),
                    trajectories = length(beams)
                    )
        
        @inbounds ∂xforces,dBeams,dNodes = solp.u
        # @show dNodes
        for i in 1:length(beams)
            nom = normfactor_m(beams[i])
            d = @view dsol[:,1,i]
            dNodes += Tangent{NamedTuple{nodenames,NT}}(;nodenames[nodepos[i]] => pullback_init_node(d[2:4],typeof(nodes[nodepos[i]]),beams[i]))
            dBeams += Tangent{NamedTuple{beamnames,BT}}(;beamnames[i] => pullback_init_beam(d,nodes_[nodepos[i]],beams[i],xforces[:,i]))
        end
        # @show ∂xpos
        change_pullback(dNodes,∂xpos)
        # add_startgrads!(∂x,∂sol[[3,4,2],1,:],bn.Beams,bn.Nodes,)
        @inbounds ∂x[:,1:anz] .= ∂xpos
        @inbounds ∂x[:,anz+1:end] .= ∂xforces
        
        return NoTangent(),∂x,dBeams,dNodes,ZeroTangent(),NoTangent()
    end
    (out,beams,nodes_),back_ode
end 

function Base.inv(x::Tangent{T,NT}) where{T<:Beam,NT}
    fields = fieldnames(T)
    CRC.StructuralTangent{T}((;map((f) -> f => Float32(inv(getproperty(x,f))), fields)...))
end
function Base.sqrt(x::Tangent{T,NT}) where{T<:Beam,NT}
    fields = fieldnames(T)
    CRC.StructuralTangent{T}((;map((f) -> f => Float32(sqrt(getproperty(x,f))), fields)...))
end
function Base.:*(x::Tangent{T},y::Tangent{T}) where{T}
    fields = fieldnames(T)
    CRC.StructuralTangent{T}((;map((f) -> f => Float32(getproperty(x,f) * getproperty(y,f)), fields)...))
end
function Statistics.realXcY(x::Tangent{T,NT},y::Tangent{T,NT}) where{T<:Beam,NT}
    x * y 
end

function CRC.rrule(str::GroundStructure,x::AbstractMatrix{T},beams::NamedTuple{beamnames,BT},nodes::NamedTuple{nodenames,NT},adj) where{T,BT,NT,nodenames,beamnames}
    
    nodepos = getstartnodes(adj)
    anz = count(x->canchangeposition(x),values(nodes))
    xpos = @view x[:,1:anz]
    xforces = @view x[:,anz+1:end]
    cbeams = size(adj,2) * (size(adj,2) - 1) ÷ 2
    out = Array{T,3}(undef,7,2,length(beams))
    
    nodes_,change_pullback = CRC.rrule(addpositions,nodes,xpos)
    
    prob_func = make_prob_func(beams, nodes_, xforces, nodepos)

    ensprob  =  EnsembleProblem(prob;prob_func = prob_func,
                                    output_func = output_function_,
                                    reduction = reduction_funcF!,
                                    u_init = out,
                                )

    sol = solve(ensprob,str.Solver,
                EnsembleThreads(),
                verbose=DEVerbosity(SciMLLogging.None()),
                reltol = 1e-6,abstol = 1e-6,
                save_on = false,save_start=true,save_end = true,
                trajectories = cbeams
                )   

    function back_groundstr(ȳ)
        @inbounds ∂sol,∂Beams,∂Nodes = ȳ
        dsol = CRC.unthunk(∂sol)
        ∂x = zero(x)
        ∂xpos = @view ∂x[:,1:anz]
        # ∂xforces .= ∂sol[[1,5,6],2,:]
        ∂xforces = @view ∂x[:,anz+1:end] # similar(x, size(x,1), size(x,2) - anz) 

        for i in 1:length(beams)
            @inbounds ∂xforces[:,i] .= dsol[[1,5,6],1,i] .* normvector(beams[i])
        end
        prob_func = make_vjp_func(dsol,out,beams)
        #integriere Rückwärtsproblem
        ensprob  =  EnsembleProblem(vjpprob;prob_func = prob_func,
                                            output_func = (sol,ctx) -> output_func(sol,beams,nodes_,nodepos,xforces,ctx.sim_id),
                                            reduction = (u,data,I) -> reduction_func!(u,data,I),
                                            u_init = u_init(∂xforces,beams,nodes,∂Beams,∂Nodes)
                                            )
        solp = solve(ensprob,str.Solver,
                    EnsembleThreads(),
                    reltol = 1e-6,abstol = 1e-6,
                    verbose=DEVerbosity(SciMLLogging.None()),
                    save_on = false,save_start=false,save_end = true,
                    trajectories = cbeams
                    )
        @inbounds ∂xforces,dBeams,dNodes = solp.u
        for i in 1:length(beams)
            d = @view dsol[:,1,i]
            dNodes += Tangent{NamedTuple{nodenames,NT}}(;nodenames[nodepos[i]] => pullback_init_node(d[2:4],typeof(nodes[nodepos[i]]),beams[i]))
            dBeams += Tangent{NamedTuple{beamnames,BT}}(;beamnames[i] => pullback_init_beam(d,nodes_[nodepos[i]],beams[i],xforces[:,i]))
        end
        ∂adj = ZeroTangent()
        change_pullback(dNodes,∂xpos)
        # @show ∂xpos
        @inbounds ∂x[:,1:anz] .= ∂xpos
        @inbounds ∂x[:,anz+1:end] .= ∂xforces

        return NoTangent(),∂x,dBeams,dNodes,∂adj,ZeroTangent()
    end
    (out,beams,nodes_),back_groundstr
end 


function CRC.rrule(::typeof(admittance_matrix),solfw::AbstractArray{T,N},adj,str,beams) where{T,N}
    
    idxs =getindices(size(adj,1))
    lensol = length(beams)
    prob_func = make_vjp_func(solfw,beams)
    #dadj Gradient der Steifigkeitsmatrix berechnen  
    ensprob2  =  EnsembleProblem(vjpprob;prob_func = prob_func,
                                output_func = (bsol,i) ->  output_func_admittance(bsol,i,solfw),
                                reduction = (u,data,I) -> reduction_func_admittance_!(u,data,idxs[I],solfw,adj,beams),
                                u_init = [zeros(eltype(adj),3 .* size(adj)...),[]]
                                )
    sol = solve(ensprob2,str.Solver,
                EnsembleThreads(),
                reltol = 1e-6,abstol = 1e-6,
                save_on = false,save_start=true,save_end = true,
                trajectories = lensol
                )

    ad,d_out = sol.u
    function admittance_back(ȳt)
        ȳ = CRC.unthunk(ȳt)
        
        ∂adj = zeros(T,size(adj)...)
        Δd = Matrix{eltype(adj)}(undef,3,3)
        for (id,beam,d0,sol) in zip(idxs,beams,d_out,eachslice(solfw,dims = 3))
            i_ = 3 * (id[1]-1)+1:3*id[1] 
            j_ = 3 * (id[2]-1)+1:3*id[2]
            x,y = (sol[3:4,2] .- sol[3:4,1]) .* beam.l

            Δd .=  -(view(ȳ,j_,i_)' + view(ȳ,i_,j_)) 

            scale = normvector(beam) .* [one(T) beam.l beam.l]#
            # Pullback der Transformationen von d
            fΔd =  copy(Δd[1, :]) 
            Δd[1, :] .*= -one(T)
            Δd[2, :] .-= y .* fΔd
            Δd[3,:]  .-= x .* fΔd
            Δd .+= (view(ȳ,i_,i_) + view(ȳ,j_,j_))
            # Pullback der elementweisen Multiplikation mit d0
            ∂adj[id] += sum(d0 .* transpose(Δd) .* scale)  
        end
        return NoTangent(),NoTangent(),∂adj,NoTangent(),NoTangent()
    end 
    ad,admittance_back
end 

function CRC.rrule(::typeof(admittance_matrix_all),solfw::AbstractArray{T,N},adj::AbstractMatrix{A},str,beams) where{T,N,A<:Real}
    
    idxs =getindices(size(adj,1))
    lensol = length(beams)
    prob_func = make_vjp_func(solfw,beams,Val(true))
    #dadj Gradient der Steifigkeitsmatrix berechnen  
    # Keep every selected VJP block at its original edge index for the pullback.
    function cache_reduction!(result,data,indices)
        reduction_func_admittance!(result[1],data,idxs[indices],solfw,adj,beams)
        for (index,block) in zip(indices,data)
            result[2][index] = block
        end
        result,false
    end
    ensprob2  =  EnsembleProblem(vjpprob;prob_func = prob_func,
                                output_func = (bsol,i) ->  (Array(bsol)[[1,5,6],2:4,2] ,false),
                                reduction = cache_reduction!,
                                u_init = [zeros(eltype(adj),3 .* size(adj)...),Vector{Matrix{T}}(undef,lensol)]
                                )
    sol = solve(ensprob2,str.Solver,
                EnsembleThreads(),
                reltol = 1e-6,abstol = 1e-6,
                save_on = false,save_start=true,save_end = true,
                trajectories = lensol
                )
    
    ad,d_out = sol.u
    project_adj = CRC.ProjectTo(adj)
    function admittance_back(ȳt)
        ȳ = CRC.unthunk(ȳt)
        ȳ isa CRC.AbstractZero && return (CRC.NoTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.NoTangent(),CRC.ZeroTangent())
        
        P = promote_type(T,A,eltype(ȳ))
        ∂adj = zeros(P,size(adj))
        Δd = Matrix{P}(undef,3,3)
        for (id,beam,d0,sol) in zip(idxs,beams,d_out,eachslice(solfw,dims = 3))
            i_ = 3 * (id[1]-1)+1:3*id[1] 
            j_ = 3 * (id[2]-1)+1:3*id[2]
            x,y = (sol[3:4,2] .- sol[3:4,1]) .* beam.l

            Δd .=  -(view(ȳ,j_,i_)' + view(ȳ,i_,j_)) 

            scale = normvector(beam) .* [one(T) beam.l beam.l]#
            # Pullback der Transformationen von d
            fΔd =  copy(Δd[1, :]) 
            Δd[1, :] .*= -one(T)
            Δd[2, :] .-= y .* fΔd
            Δd[3,:]  .-= x .* fΔd
            Δd .+= (view(ȳ,i_,i_) + view(ȳ,j_,j_))
            # Pullback der elementweisen Multiplikation mit d0
            ∂adj[id] += sum(d0 .* transpose(Δd) .* scale)  
        end
        return CRC.NoTangent(),CRC.ZeroTangent(),project_adj(∂adj),CRC.NoTangent(),CRC.ZeroTangent()
    end 
    ad,admittance_back
end 

# Partial adjacency pullback: states, beams and transfer blocks stay fixed.
function CRC.rrule(::typeof(assemble_tangent_system_full),sol::AbstractArray{T,3},adj::AbstractMatrix{A},beams,transfers) where {T,A<:Real}
    result,cache = _assemble_tangent_system_full(sol,adj,beams,transfers,Val(true))
    project_adj = CRC.ProjectTo(adj)

    function full_assembly_pullback(cotangent)
        dc = CRC.unthunk(cotangent)
        dc isa CRC.AbstractZero && return (CRC.NoTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent())
        dsystem = CRC.unthunk(first(dc))
        dsystem isa CRC.AbstractZero && return (CRC.NoTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent())
        dmatrix = CRC.unthunk(dsystem.matrix)
        dmatrix isa CRC.AbstractZero && return (CRC.NoTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent())

        dadj = zeros(promote_type(A,eltype(dmatrix)),size(adj))
        for item in cache
            (;id,endpoint,startpoint,forces,force_force,force_start) = item
            dadj[id] = -sum(diag(view(dmatrix,startpoint,forces))) +
                       sum(view(dmatrix,endpoint,forces) .* force_force) +
                       sum(view(dmatrix,endpoint,startpoint) .* force_start)
        end
        return CRC.NoTangent(),CRC.ZeroTangent(),project_adj(dadj),CRC.ZeroTangent(),CRC.ZeroTangent()
    end
    result,full_assembly_pullback
end

# Partial adjacency pullback: states, beams and transfer blocks stay fixed.
function CRC.rrule(::typeof(assemble_tangent_system),sol::AbstractArray{T,3},adj::AbstractMatrix{A},beams,transfers) where {T,A<:Real}
    result,cache = _assemble_tangent_system(sol,adj,beams,transfers,Val(true))
    project_adj = CRC.ProjectTo(adj)

    function assemble_pullback(cotangent)
        dc = CRC.unthunk(cotangent)
        dc isa CRC.AbstractZero && return (CRC.NoTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent())
        dsystem = CRC.unthunk(first(dc))
        dsystem isa CRC.AbstractZero && return (CRC.NoTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent())
        dmatrix = CRC.unthunk(dsystem.matrix)
        dmatrix isa CRC.AbstractZero && return (CRC.NoTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent())

        dadj = zeros(promote_type(A,eltype(dmatrix)),size(adj))
        for item in cache
            (;id,endpoint,startpoint,forces,geometric,force_transfer) = item
            dadj[id] = -sum(diag(view(dmatrix,startpoint,forces))) + sum(view(dmatrix,endpoint,forces) .* force_transfer) + sum(view(dmatrix,endpoint,endpoint) .* geometric) - sum(view(dmatrix,endpoint,startpoint) .* geometric)
        end
        return CRC.NoTangent(),CRC.ZeroTangent(),project_adj(dadj),CRC.ZeroTangent(),CRC.ZeroTangent()
    end
    return result,assemble_pullback
end

# Evaluate a zero edge's one-sided stiffness derivative using its full transfer.
function _inactive_full_mixed_weight_gradient(beam,block,index,primal,adjoint)
    i,j = Tuple(index)
    endpoint = 3(i-1)+1:3i
    startpoint = 3(j-1)+1:3j
    maps = physical_transfer_maps(beam,block)
    compliance = maps.position_force
    displacement = primal[endpoint] - maps.position_start*primal[startpoint]
    dualforce = -adjoint[startpoint] + transpose(maps.force_force)*adjoint[endpoint]
    decomposition = svd(compliance;full=true)
    singular = decomposition.S
    T = eltype(compliance)
    cutoff = maximum(singular;init=zero(T))*max(size(compliance)...)*eps(T)
    r = count(>(cutoff),singular)
    p = r == 0 ? zeros(T,3) : decomposition.V[:,1:r] * ((transpose(decomposition.U[:,1:r])*displacement) ./ singular[1:r])
    tol = sqrt(eps(T))
    norm(compliance*p-displacement) <= tol*max(one(T),norm(displacement)) || throw(ArgumentError("inactive beam cannot satisfy incremental compatibility; right adjacency derivative is not available"))
    nullspace = decomposition.V[:,r+1:end]
    norm(transpose(nullspace)*dualforce) <= tol*max(one(T),norm(dualforce)) || throw(ArgumentError("inactive beam force is nonunique in the selected response; right adjacency derivative is not available"))
    dot(dualforce,p) + dot(adjoint[endpoint],maps.force_start*primal[startpoint])
end

# The full-transfer scalar rule holds states and transfer blocks fixed.
function CRC.rrule(::typeof(mixed_tangent_stiffness_full),sol::Array{T,3},adj::AbstractMatrix{A},beams,dofs::Pair) where{T<:AbstractFloat,A<:Real}
    _mixed_stiffness_full_rrule(sol,adj,beams,dofs,nothing)
end

function CRC.rrule(::typeof(mixed_tangent_stiffness_full),sol::Array{T,3},adj::AbstractMatrix{A},beams,dofs::Pair,transfers) where{T<:AbstractFloat,A<:Real}
    value,back = _mixed_stiffness_full_rrule(sol,adj,beams,dofs,transfers)
    value, cotangent -> (back(cotangent)..., CRC.ZeroTangent())
end

function _mixed_stiffness_full_rrule(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair,transfers) where{T<:AbstractFloat}
    value,(system,blocks,ids,active,factor,uf) = isnothing(transfers) ?
        _mixed_tangent_stiffness_full_data(sol,adj,beams,dofs) :
        _mixed_tangent_stiffness_full_data(sol,adj,beams,dofs,transfers)
    _,assembly_back = CRC.rrule(assemble_tangent_system_full,sol,adj,beams,blocks)
    project_adj = CRC.ProjectTo(adj)
    function full_stiffness_pullback(cotangent)
        dc = CRC.unthunk(cotangent)
        (dc isa CRC.AbstractZero || iszero(dc)) && return (CRC.NoTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.NoTangent())
        _,_,_,kaf,loaded,free = _stiffness_system(system.matrix,dofs)
        ua = ones(T,length(loaded))
        v = dc .* ua
        lambda = _balanced_mixed_solve(factor,transpose(kaf)*v;transposed=true)
        matrix_bar = zeros(promote_type(T,typeof(dc)),size(system.matrix))
        matrix_bar[loaded,loaded] .= v*transpose(ua)
        matrix_bar[loaded,free] .= v*transpose(uf)
        matrix_bar[free,loaded] .= -lambda*transpose(ua)
        matrix_bar[free,free] .= -lambda*transpose(uf)
        system_bar = CRC.Tangent{typeof(system)}(;matrix=matrix_bar,node_dofs=CRC.NoTangent())
        _,_,adj_bar,_,_ = assembly_back((system_bar,CRC.NoTangent()))
        dadj = copy(adj_bar)
        inactive = setdiff(eachindex(ids),active)
        if !isempty(inactive)
            primal = zeros(T,size(system.matrix,1));primal[loaded] .= ua;primal[free] .= uf
            adjoint = zeros(promote_type(T,typeof(dc)),size(system.matrix,1))
            adjoint[loaded] .= v;adjoint[free] .= -lambda
            missing_ids = [e for e in inactive if isnothing(blocks[e])]
            missing = isempty(missing_ids) ? () : tangent_transfer_data(sol[:,:,missing_ids],Tuple(beams[e] for e in missing_ids))
            for e in inactive
                slot = findfirst(==(e),missing_ids)
                block = isnothing(slot) ? blocks[e] : missing[slot]
                dadj[ids[e]] = _inactive_full_mixed_weight_gradient(beams[e],block,ids[e],primal,adjoint)
            end
        end
        return CRC.NoTangent(),CRC.ZeroTangent(),project_adj(dadj),CRC.ZeroTangent(),CRC.NoTangent()
    end
    value,full_stiffness_pullback
end

function CRC.rrule(::typeof(effective_stiffness),k::AbstractMatrix{T}, dofs::Pair) where {T<:Real}
    kff, kfa, kaa, kaf, loaded, free = _stiffness_system(k, dofs)

    ua = ones(T, length(loaded))
    uf = -(kff \ (kfa * ua))
    reaction = kaa * ua + kaf * uf
    project_k = CRC.ProjectTo(k)

    function stiffness_pullback(cotangent)
        dc = CRC.unthunk(cotangent)
        dc isa CRC.AbstractZero &&
            return (CRC.NoTangent(), CRC.ZeroTangent(), CRC.NoTangent())

        # Rückführung durch die Aktuatorreaktion und freie Gleichgewichtslösung.
        v = dc .* ua
        λ = transpose(kff) \ (transpose(kaf) * v)

        dk = zeros(T, size(k))
        dk[loaded, loaded] .=  v * transpose(ua)
        dk[loaded, free]   .=  v * transpose(uf)
        dk[free, loaded]   .= -λ * transpose(ua)
        dk[free, free]     .= -λ * transpose(uf)

        return CRC.NoTangent(), project_k(dk), CRC.NoTangent()
    end

    return dot(ua, reaction), stiffness_pullback
end

# Find an inactive beam's force increment and test whether its scalar contribution is unique.
function _inactive_mixed_weight_gradient(sol,beam,block,index,primal,adjoint)
    i,j = Tuple(index)
    endpoint = 3(i-1)+1:3i
    startpoint = 3(j-1)+1:3j
    T = eltype(sol)
    up = reshape(T[1,beam.l,beam.l],1,3)
    down = reshape(T[1,inv(beam.l),inv(beam.l)],3,1)
    norms = reshape(collect(normvector(beam)),3,1)
    position_block = position_transfer_block(block)
    compliance = Matrix(transpose(norms .* view(position_block,1:3,:) .* up))
    transfer = transpose(down .* view(position_block,4:6,:) .* up)
    dx,dy = (sol[3:4,2] .- sol[3:4,1]) .* beam.l
    _,fx,fy = scaleforce(beam,sol[[1,5,6],1])
    geometric = T[0 -fy fx; 0 0 0; 0 0 0]
    force_transfer = T[1 dy -dx; 0 1 0; 0 0 1]
    displacement = primal[endpoint] - transfer * primal[startpoint]
    dualforce = -adjoint[startpoint] + transpose(force_transfer)*adjoint[endpoint]

    # A singular local compliance can be used only when both the imposed
    # increment and the scalar response are independent of its nullspace.
    decomposition = svd(compliance;full=true)
    singular = decomposition.S
    cutoff = maximum(singular;init=zero(T))*max(size(compliance)...)*eps(T)
    r = count(>(cutoff),singular)
    p = r == 0 ? zeros(T,3) : decomposition.V[:,1:r] * ((transpose(decomposition.U[:,1:r])*displacement) ./ singular[1:r])
    tol = sqrt(eps(T))
    norm(compliance*p-displacement) <= tol*max(one(T),norm(displacement)) || throw(ArgumentError("inactive beam cannot satisfy incremental compatibility; right adjacency derivative is not available"))
    nullspace = decomposition.V[:,r+1:end]
    norm(transpose(nullspace)*dualforce) <= tol*max(one(T),norm(dualforce)) || throw(ArgumentError("inactive beam force is nonunique in the selected response; right adjacency derivative is not available"))
    dot(dualforce,p) + dot(adjoint[endpoint],geometric*(primal[endpoint]-primal[startpoint]))
end

# Right derivative of the scalar mixed stiffness: inactive transfer solves are deferred to pullback.
function CRC.rrule(::typeof(mixed_tangent_stiffness),sol::Array{T,3},adj::AbstractMatrix{A},beams,dofs::Pair) where{T<:AbstractFloat,A<:Real}
    _mixed_stiffness_rrule(sol,adj,beams,dofs,nothing)
end

# Precomputed transfers are held fixed, as are states and geometry in the original rule.
function CRC.rrule(::typeof(mixed_tangent_stiffness),sol::Array{T,3},adj::AbstractMatrix{A},beams,dofs::Pair,transfers) where{T<:AbstractFloat,A<:Real}
    value,back = _mixed_stiffness_rrule(sol,adj,beams,dofs,transfers)
    value, cotangent -> (back(cotangent)..., CRC.ZeroTangent())
end

function _mixed_stiffness_rrule(sol::Array{T,3},adj::AbstractMatrix,beams,dofs::Pair,transfers) where{T<:AbstractFloat}
    value,(system,blocks,ids,active,factor,uf) = isnothing(transfers) ?
        _mixed_tangent_stiffness_data(sol,adj,beams,dofs) :
        _mixed_tangent_stiffness_data(sol,adj,beams,dofs,transfers)
    _,assembly_back = CRC.rrule(assemble_tangent_system,sol,adj,beams,blocks)
    project_adj = CRC.ProjectTo(adj)
    function mixed_stiffness_pullback(cotangent)
        dc = CRC.unthunk(cotangent)
        (dc isa CRC.AbstractZero || iszero(dc)) && return (CRC.NoTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.ZeroTangent(),CRC.NoTangent())
        _,_,_,kaf,loaded,free = _stiffness_system(system.matrix,dofs)
        ua = ones(T,length(loaded))
        v = dc .* ua
        lambda = _balanced_mixed_solve(factor,transpose(kaf)*v;transposed=true)
        matrix_bar = zeros(promote_type(T,typeof(dc)),size(system.matrix))
        matrix_bar[loaded,loaded] .= v*transpose(ua)
        matrix_bar[loaded,free] .= v*transpose(uf)
        matrix_bar[free,loaded] .= -lambda*transpose(ua)
        matrix_bar[free,free] .= -lambda*transpose(uf)
        system_bar = CRC.Tangent{typeof(system)}(;matrix=matrix_bar,node_dofs=CRC.NoTangent())
        _,_,adj_bar,_,_ = assembly_back((system_bar,CRC.NoTangent()))
        dadj = copy(adj_bar)
        inactive = setdiff(eachindex(ids),active)
        if !isempty(inactive)
            primal = zeros(T,size(system.matrix,1));primal[loaded] .= ua;primal[free] .= uf
            adjoint = zeros(promote_type(T,typeof(dc)),size(system.matrix,1))
            adjoint[loaded] .= v;adjoint[free] .= -lambda
            missing_ids = [e for e in inactive if isnothing(blocks[e])]
            missing = isempty(missing_ids) ? () : tangent_transfer_data(sol[:,:,missing_ids],Tuple(beams[e] for e in missing_ids))
            for e in inactive
                slot = findfirst(==(e),missing_ids)
                block = isnothing(slot) ? blocks[e] : missing[slot]
                dadj[ids[e]] = _inactive_mixed_weight_gradient(view(sol,:,:,e),beams[e],block,ids[e],primal,adjoint)
            end
        end
        return CRC.NoTangent(),CRC.ZeroTangent(),project_adj(dadj),CRC.ZeroTangent(),CRC.NoTangent()
    end
    value,mixed_stiffness_pullback
end

function CRC.rrule(::typeof(changenode),bn,nodes,nt)
    bn_out = changenode(bn,nodes,nt)
    function changenodeback(ȳ)
        return CRC.NoTangent(), ȳ, CRC.NoTangent(), CRC.NoTangent()
    end 
    return bn_out,changenodeback
end
