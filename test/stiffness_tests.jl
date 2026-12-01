using LinearAlgebra, Test, Printf
import BeamStructures as BS
# BLAS.set_num_threads(1)

# Three DOFs per node: rotation, x, y. Candidate edges follow getindices order.
function make_case(points)
    n=length(points)
    edges=[(i,j) for i in 1:n-1 for j in i+1:n]
    beams=map(edges) do (i,j)
        dx=points[j][1]-points[i][1]; dy=points[j][2]-points[i][2]
        turn=0.4; l=hypot(dx,dy)*turn/(2sin(turn/2)); theta=atan(dy,dx)
        BS.Beam(l,1.,1.,turn/l;E=100.,θs=theta-turn/2,θe=theta+turn/2)
    end
    names=Tuple(Symbol("b",i) for i in eachindex(beams))
    beamtuple=NamedTuple{names}(Tuple(beams))
    nodenames=Tuple(Symbol("n",i) for i in eachindex(points))
    nodes=NamedTuple{nodenames}(Tuple(BS.Clamp(p[1],p[2],0.,0.,0.,0.) for p in points))
    adjacency=ones(n,n)-I
    (;points,edges,beams,beamtuple,nodes,adjacency)
end

# Actual GroundStructure/VJP/assembly pipeline in the checked package.
function pipeline(case)
    n=length(case.points); m=length(case.edges)
    states,beams,_=BS.GroundStructure()(zeros(3,m),case.beamtuple,case.nodes,case.adjacency)
    transfer=BS.tangent_transfer_data(states,values(beams))
    system,active=BS.assemble_tangent_system(states,case.adjacency,values(beams),transfer)
    maximum_error=maximum(abs.([states[2,2,e]-case.beams[e].θe for e in 1:m]))
    for (e,(_,j)) in enumerate(case.edges)
        b=case.beams[e]
        maximum_error=max(maximum_error,abs(b.l*states[3,2,e]-case.points[j][1]),abs(b.l*states[4,2,e]-case.points[j][2]))
    end
    system,active,maximum_error
end

# Independent RK4 integration of the same model ODE in normalized coordinates.
function endpoint(b,z,p;steps=256)
    nv=BS.normvector(b)
    state=[p[1]*nv[1],z[1],z[2]/b.l,z[3]/b.l,p[2]*nv[2],p[3]*nv[3],b.κ0*b.l]
    k1=zeros(7);k2=zeros(7);k3=zeros(7);k4=zeros(7);tmp=zeros(7); dt=1/steps
    for step in 1:steps
        t=(step-1)*dt
        BS.ode!(k1,state,BS.SciMLBase.NullParameters(),t); @. tmp=state+dt/2*k1
        BS.ode!(k2,tmp,BS.SciMLBase.NullParameters(),t+dt/2); @. tmp=state+dt/2*k2
        BS.ode!(k3,tmp,BS.SciMLBase.NullParameters(),t+dt/2); @. tmp=state+dt*k3
        BS.ode!(k4,tmp,BS.SciMLBase.NullParameters(),t+dt)
        @. state=state+dt/6*(k1+2*k2+2*k3+k4)
    end
    [state[2],state[3]*b.l,state[4]*b.l,state[1]/nv[1],state[5]/nv[2],state[6]/nv[3]]
end

# Nonlinear nodal equilibrium plus beam endpoint compatibility; q includes free node DOFs and initial forces.
function reference_equations(case,free,loaded,u,q)
    n=length(case.points); m=length(case.edges); nf=length(free)
    moves=zeros(3n); moves[free].=q[1:nf]; moves[loaded].=u
    nodal=zeros(3n); compatibility=zeros(3m)
    for (e,(i,j)) in enumerate(case.edges)
        b=case.beams[e]; si=3i-2:3i; sj=3j-2:3j; sf=nf+3*e-2:nf+3*e
        p=q[sf]; zi=moves[si]; zj=moves[sj]
        start=[b.θs+zi[1],case.points[i][1]+zi[2],case.points[i][2]+zi[3]]
        target=[b.θe+zj[1],case.points[j][1]+zj[2],case.points[j][2]+zj[3]]
        result=endpoint(b,start,p)
        compatibility[3*e-2:3*e].=result[1:3]-target
        nodal[si].-=p; nodal[sj].+=result[4:6]
    end
    vcat(nodal[free],compatibility),sum(nodal[loaded])
end

# Central-difference Jacobian and Newton solve, with explicit convergence check.
function jacobian(f,x;h=1e-5)
    J=zeros(length(f(x)),length(x))
    for j in eachindex(x)
        d=zeros(length(x));d[j]=h
        J[:,j]=(f(x+d)-f(x-d))/(2h)
    end
    J
end
function reference_reaction(case,fixed,loaded,u)
    n=length(case.points);m=length(case.edges)
    free=setdiff(1:3n,union(fixed,loaded)); q=zeros(length(free)+3m)
    for iteration in 1:12
        r,f=reference_equations(case,free,loaded,u,q)
        norm(r)<1e-9 && return f,norm(r),iteration
        J=jacobian(x->first(reference_equations(case,free,loaded,u,x)),q)
        cond(J)<1e10 || error("Reference Jacobian is singular or ill-conditioned")
        d=-(J\r); old=norm(r); accepted=false
        for alpha in (1.,0.5,0.25,0.125)
            trial=q+alpha*d
            if norm(first(reference_equations(case,free,loaded,u,trial)))<old
                q=trial; accepted=true;break
            end
        end
        accepted || error("Reference Newton step failed at residual $old")
    end
    error("Reference Newton solve did not converge")
end

function verify_variant(case,system,fixed,loaded; h=1e-4)
    k=BS.effective_stiffness(system.matrix,fixed=>loaded)
    fm,rm,_=reference_reaction(case,fixed,loaded,-h)
    fp,rp,_=reference_reaction(case,fixed,loaded,h)
    slope=(fp-fm)/(2h)
    @printf("fixed=%s loaded=%s  k=% .9g  slope=% .9g  difference=% .3g  residual=%.3g\n",fixed,loaded,k,slope,k-slope,max(rm,rp))
    @test isfinite(k)
    @test max(rm,rp)<1e-9
    @test isapprox(k,slope;rtol=2e-3,atol=2e-5)
end

points2=[(0.,0.),(10.,0.)]
points3=[(0.,0.),(5.,2.),(10.,0.)]
points4=[(0.,0.),(4.,3.),(9.,2.),(12.,-1.)]
cases=[(points2,[([1,2,3,4,5],[6]),([1,2,3,4,6],[5])]),
       (points3,[([1,2,3,7,8],[9]),([1,2,3,7,9],[8]),([1,2,3],[8,9])]),
       (points4,[([1,2,3,10,11],[12]),([1,2,3,10,12],[11])]),
       (points4,[([1,2,3,10,11],[12]),([1,2,3,10,11],[12])]),
       (points4,[([1,2,3,10,11],[12]),([1,2,3,11,12],[10])]),
       (points4,[([1,2,3,10,11],[12]),([1,2,3,11],[10,12])]),
       (points4,[([1,2,3,10,11],[12]),([1,2,3],[10,11,12])])]
println("Julia ",VERSION,"; threads=",Threads.nthreads(),"; reference RK4=256; h=1e-4; relative tolerance=2e-3, absolute tolerance=2e-5")
@testset "GroundStructure mixed tangent pipeline" begin
    for (points,variants) in cases
        case=make_case(points);system,active,compat=pipeline(case)
        println("nodes=",length(points)," beams=",length(case.edges)," active=",length(active)," baseline compatibility=",compat)
        @test length(active)==length(case.edges)
        @test compat<1e-5
        for (fixed,loaded) in variants
            verify_variant(case,system,fixed,loaded)
        end
    end
end

# Return the full equilibrium state, including physical initial beam forces.
function solve_state(case,fixed,loaded,u;initial=nothing)
    n=length(case.points);m=length(case.edges)
    free=setdiff(1:3n,union(fixed,loaded))
    q=isnothing(initial) ? zeros(length(free)+3m) : copy(initial)
    for iteration in 1:15
        residual,force=reference_equations(case,free,loaded,u,q)
        norm(residual)<1e-10 && return q,force,norm(residual)
        J=jacobian(x->first(reference_equations(case,free,loaded,u,x)),q)
        cond(J)<1e10 || error("Reference Jacobian ill-conditioned")
        direction=-(J\residual);accepted=false
        for alpha in (1.,0.5,0.25,0.125)
            trial=q+alpha*direction
            if norm(first(reference_equations(case,free,loaded,u,trial)))<norm(residual)
                q=trial;accepted=true;break
            end
        end
        accepted || error("Reference Newton solve did not descend")
    end
    error("Reference Newton solve did not converge")
end

# Feed the equilibrated physical nodal positions and beam starting forces into GroundStructure.
function loaded_pipeline(case,fixed,loaded,u,q)
    n=length(case.points);m=length(case.edges)
    free=setdiff(1:3n,union(fixed,loaded));nf=length(free)
    moves=zeros(3n);moves[free].=q[1:nf];moves[loaded].=u
    nodenames=Tuple(Symbol("n",i) for i in 1:n)
    nodes=NamedTuple{nodenames}(Tuple(BS.Clamp(case.points[i][1]+moves[3i-1],case.points[i][2]+moves[3i],moves[3i-2],0.,0.,0.) for i in 1:n))
    forces=reshape(q[nf+1:end],3,m)
    states,beams,_=BS.GroundStructure()(forces,case.beamtuple,nodes,case.adjacency)
    blocks=BS.tangent_transfer_data(states,values(beams))
    system,active=BS.assemble_tangent_system(states,case.adjacency,values(beams),blocks)
    compatibility=0.
    for (e,(_,j)) in enumerate(case.edges)
        b=case.beams[e];target=[b.θe+moves[3j-2],case.points[j][1]+moves[3j-1],case.points[j][2]+moves[3j]]
        actual=[states[2,2,e],states[3,2,e]*b.l,states[4,2,e]*b.l]
        compatibility=max(compatibility,maximum(abs,actual-target))
    end
    system,active,compatibility,maximum(abs,forces)
end

case=make_case([(0.,0.),(5.,2.),(10.,0.)])
fixed=[1,2,3,7,8];loaded=[9]
println("Julia ",VERSION," triangle 3 beams, initial displacement u0, fixed=",fixed," loaded=",loaded," h=1e-4; RK4=256; threads=",Threads.nthreads()," BLAS=",BLAS.get_num_threads());flush(stdout)
@testset "Loaded equilibrium tangent pipeline" begin
    for u0 in (0.02,-0.02,0.05)
        q0,f0,r0=solve_state(case,fixed,loaded,u0)
        system,active,compat,maxforce=loaded_pipeline(case,fixed,loaded,u0,q0)
        k=BS.effective_stiffness(system.matrix,fixed=>loaded)
        println("BASE u0=",u0," F0=",f0," reference_residual=",r0," max_start_force=",maxforce," endpoint_compatibility=",compat);flush(stdout)
        @test length(active)==3
        @test r0<1e-10
        @test compat<1e-5
        @test maxforce>1e-6
        for h in (1e-3,1e-4)
            qm,fm,rm=solve_state(case,fixed,loaded,u0-h;initial=q0)
            qp,fp,rp=solve_state(case,fixed,loaded,u0+h;initial=q0)
            slope=(fp-fm)/(2h)
            println("h=",h," Fminus=",fm," Fplus=",fp," k=",k," slope=",slope," difference=",k-slope," residuals=",(rm,rp));flush(stdout)
            @test max(rm,rp)<1e-10
            @test isapprox(k,slope;rtol=2e-3,atol=2e-5)
        end
    end
end
