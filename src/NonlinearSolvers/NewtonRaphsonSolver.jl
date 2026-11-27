
# TODO: This should be called NewtonRaphsonSolver, but it would clash with Gridap. 
"""
    struct NewtonSolver <: Algebra.NonlinearSolver
  
  Newton-Raphson solver. Same as `NewtonRaphsonSolver` in Gridap, but with a couple addons: 
  - Better logging and verbosity control.
  - Better convergence criteria. 
  - Works with geometric LinearSolvers/Preconditioners. 
  - Inexact Newton: with `forcing` (i.e. `EisenstatWalker()`), the relative tolerance of the linear
    solver is updated at each iteration.
  - With `reuse_preconditioner=true`, the linear solver is only set up at the first iteration of
    each solve and then reused.
"""
struct NewtonSolver{F} <: Algebra.NonlinearSolver
  ls ::Algebra.LinearSolver
  log::ConvergenceLog{Float64}
  forcing::F
  reuse_preconditioner::Bool
end

function NewtonSolver(
  ls;maxiter=100,atol=1e-12,rtol=1.e-6,verbose=0,name="Newton-Raphson",
  forcing=nothing,reuse_preconditioner=false
)
  tols = SolverTolerances{Float64}(;maxiter=maxiter,atol=atol,rtol=rtol)
  log  = ConvergenceLog(name,tols;verbose=verbose)
  return NewtonSolver(ls,log,forcing,reuse_preconditioner)
end

"""
    EisenstatWalker(; rtol_0=0.3, rtol_max=0.9, γ=1.0, α=(1+√5)/2, threshold=0.1)

Eisenstat-Walker with forcing term

The first linear solve uses the relative tolerance `rtol_0`. After, the tolerance is
`η = γ(‖Fₖ‖/‖Fₖ₋₁‖)^α`, limited by `η = max(η, γηₖ₋₁^α)` whenever `γηₖ₋₁^α > threshold`.
It is capped at `rtol_max`.
"""
Base.@kwdef struct EisenstatWalker
  rtol_0::Float64    = 0.3
  rtol_max::Float64  = 0.9
  γ::Float64         = 1.0
  α::Float64         = (1+sqrt(5))/2
  threshold::Float64 = 0.1
end

function forcing_term(ew::EisenstatWalker,k,η_last,r,r_last)
  if k == 0
    η = ew.rtol_0
  else
    η = ew.γ*(r/r_last)^ew.α
    safeguard = ew.γ*η_last^ew.α
    (safeguard > ew.threshold) && (η = max(η,safeguard))
  end
  return min(η,ew.rtol_max)
end

AbstractTrees.children(s::NewtonSolver) = [s.ls]

struct NewtonCache
  A::AbstractMatrix
  b::AbstractVector
  dx::AbstractVector
  ns::NumericalSetup
end

function Algebra.solve!(x::AbstractVector,nls::NewtonSolver,op::NonlinearOperator,cache::Nothing)
  b  = residual(op, x)
  A  = jacobian(op, x)
  dx = allocate_in_domain(A); fill!(dx,zero(eltype(dx)))
  ss = symbolic_setup(nls.ls,A)
  ns = numerical_setup(ss,A,x)
  _solve_nr!(x,A,b,dx,ns,nls,op)
  return NewtonCache(A,b,dx,ns)
end

function Algebra.solve!(x::AbstractVector,nls::NewtonSolver,op::NonlinearOperator,cache::NewtonCache)
  A,b,dx,ns = cache.A, cache.b, cache.dx, cache.ns
  residual!(b, op, x)
  jacobian!(A, op, x)
  numerical_setup!(ns,A,x)
  _solve_nr!(x,A,b,dx,ns,nls,op)
  return cache
end

function _solve_nr!(x,A,b,dx,ns,nls,op)
  log = nls.log

  # Check for convergence on the initial residual
  res = norm(b)
  done = init!(log,res)
  η = 0.0 # forcing term for inexact Newton

  # Newton-like iterations
  while !done

    # Solve linearized problem
    if !isnothing(nls.forcing)
      k = log.num_iters
      η = forcing_term(nls.forcing,k,η,res,k == 0 ? res : log.residuals[k])
      get_solver_tolerances(nls.ls).rtol = η
      fill!(dx,zero(eltype(dx)))
    end
    rmul!(b,-1)
    solve!(dx,ns,b)
    x .+= dx

    # Check convergence for the current residual
    residual!(b, op, x)
    res  = norm(b)
    done = update!(log,res)

    if !done
      # Update jacobian and solver
      jacobian!(A, op, x)
      nls.reuse_preconditioner || numerical_setup!(ns,A,x)
    end

  end

  finalize!(log,res)
  return x
end
