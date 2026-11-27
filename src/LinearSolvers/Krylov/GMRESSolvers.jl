"""
    struct GMRESSolver <: LinearSolver 
      ...
    end

    GMRESSolver(m;Pr=nothing,Pl=nothing,restart=false,m_add=1,maxiter=100,atol=1e-12,rtol=1.e-6,zero_initial_guess=false,verbose=false,name="GMRES")

  GMRES solver, with optional right and left preconditioners `Pr` and `Pl`.

  The solver starts by allocating a basis of size `m`. Then: 

   - If `restart=true`, the basis size is fixed and restarted every `m` iterations.
   - If `restart=false`, the basis size is allowed to increase. When full, the solver 
     allocates `m_add` new basis vectors.

  If `zero_initial_guess=true`, the solver ignores the contents of `x` and starts from zero, which
  saves one matrix-vector product per solve.
"""
struct GMRESSolver{TR<:NothingOrSolver,TL<:NothingOrSolver} <: Gridap.Algebra.LinearSolver
  m       :: Int
  restart :: Bool
  m_add   :: Int
  Pr      :: TR
  Pl      :: TL
  log     :: ConvergenceLog{Float64}
  zero_initial_guess :: Bool
end

function GMRESSolver(m;Pr=nothing,Pl=nothing,restart=false,m_add=1,maxiter=100,atol=1e-12,rtol=1.e-6,zero_initial_guess=false,verbose=false,name="GMRES")
  tols = SolverTolerances{Float64}(maxiter=maxiter,atol=atol,rtol=rtol)
  log  = ConvergenceLog(name,tols,verbose=verbose)
  return GMRESSolver(m,restart,m_add,Pr,Pl,log,zero_initial_guess)
end

function restart(s::GMRESSolver,k::Int)
  if s.restart && (k > s.m)
    print_message(s.log,"Restarting Krylov basis.")
    return true
  end
  return false
end

AbstractTrees.children(s::GMRESSolver) = [s.Pr,s.Pl]

struct GMRESSymbolicSetup{A<:GMRESSolver} <: Gridap.Algebra.SymbolicSetup
  solver::A
end

function Gridap.Algebra.symbolic_setup(solver::GMRESSolver, A::AbstractMatrix)
  return GMRESSymbolicSetup(solver)
end

mutable struct GMRESNumericalSetup{A,B,C,D,E} <: Gridap.Algebra.NumericalSetup
  solver::A
  mat   ::B
  Pr_ns ::C
  Pl_ns ::D
  caches::E
end

function get_solver_caches(solver::GMRESSolver,A::AbstractMatrix)
  m, Pl, Pr = solver.m, solver.Pl, solver.Pr

  V  = [allocate_in_domain(A) for i in 1:m+1]
  zr = !isnothing(Pr) ? allocate_in_domain(A) : nothing
  zl = allocate_in_domain(A)

  H = zeros(m+1,m) # Hessenberg matrix
  g = zeros(m+1)   # Residual vector
  c = zeros(m)     # Gibens rotation cosines
  s = zeros(m)     # Gibens rotation sines
  return (V,zr,zl,H,g,c,s)
end

function krylov_cache_length(ns::GMRESNumericalSetup)
  V, _, _, _, _, _, _ = ns.caches
  return length(V) - 1
end

function expand_krylov_caches!(ns::GMRESNumericalSetup)
  V, zr, zl, H, g, c, s = ns.caches

  m = krylov_cache_length(ns)
  m_add = ns.solver.m_add
  m_new = m + m_add

  for _ in 1:m_add
    push!(V,allocate_in_domain(ns.mat))
  end
  H_new = zeros(eltype(H),m_new+1,m_new); H_new[1:m+1,1:m] .= H
  g_new = zeros(eltype(g),m_new+1); g_new[1:m+1] .= g
  c_new = zeros(eltype(c),m_new); c_new[1:m] .= c
  s_new = zeros(eltype(s),m_new); s_new[1:m] .= s
  ns.caches = (V,zr,zl,H_new,g_new,c_new,s_new)
  return H_new,g_new,c_new,s_new
end

function Gridap.Algebra.numerical_setup(ss::GMRESSymbolicSetup, A::AbstractMatrix)
  solver = ss.solver
  Pr_ns  = !isnothing(solver.Pr) ? numerical_setup(symbolic_setup(solver.Pr,A),A) : nothing
  Pl_ns  = !isnothing(solver.Pl) ? numerical_setup(symbolic_setup(solver.Pl,A),A) : nothing
  caches = get_solver_caches(solver,A)
  return GMRESNumericalSetup(solver,A,Pr_ns,Pl_ns,caches)
end

function Gridap.Algebra.numerical_setup(ss::GMRESSymbolicSetup, A::AbstractMatrix, x::AbstractVector)
  solver = ss.solver
  Pr_ns  = !isnothing(solver.Pr) ? numerical_setup(symbolic_setup(solver.Pr,A,x),A,x) : nothing
  Pl_ns  = !isnothing(solver.Pl) ? numerical_setup(symbolic_setup(solver.Pl,A,x),A,x) : nothing
  caches = get_solver_caches(solver,A)
  return GMRESNumericalSetup(solver,A,Pr_ns,Pl_ns,caches)
end

function Gridap.Algebra.numerical_setup!(ns::GMRESNumericalSetup, A::AbstractMatrix)
  if !isnothing(ns.Pr_ns)
    numerical_setup!(ns.Pr_ns,A)
  end
  if !isnothing(ns.Pl_ns)
    numerical_setup!(ns.Pl_ns,A)
  end
  ns.mat = A
  return ns
end

function Gridap.Algebra.numerical_setup!(ns::GMRESNumericalSetup, A::AbstractMatrix, x::AbstractVector)
  if !isa(ns.Pr_ns,Nothing)
    numerical_setup!(ns.Pr_ns,A,x)
  end
  if !isa(ns.Pl_ns,Nothing)
    numerical_setup!(ns.Pl_ns,A,x)
  end
  ns.mat = A
  return ns
end

function Gridap.Algebra.solve!(x::AbstractVector,ns::GMRESNumericalSetup,b::AbstractVector)
  solver, A, Pl, Pr, caches = ns.solver, ns.mat, ns.Pl_ns, ns.Pr_ns, ns.caches
  V, zr, zl, H, g, c, s = caches
  m   = krylov_cache_length(ns)
  log = solver.log

  fill!(V[1],zero(eltype(V[1])))
  !isnothing(zr) && fill!(zr,zero(eltype(zr)))
  fill!(zl,zero(eltype(zl)))

  # Initial residual
  krylov_initial_residual!(V[1],x,A,b,Pl,zl,solver.zero_initial_guess)
  β    = norm(V[1])
  done = init!(log,β)
  while !done
    # Arnoldi process
    j = 1
    V[1] ./= β
    fill!(H,0.0)
    fill!(g,0.0); g[1] = β
    while !done && !restart(solver,j)
      # Expand Krylov basis if needed
      if j > m  
        H, g, c, s = expand_krylov_caches!(ns)
        m = krylov_cache_length(ns)
      end

      # Arnoldi orthogonalization by Modified Gram-Schmidt
      fill!(V[j+1],zero(eltype(V[j+1])))
      krylov_mul!(V[j+1],A,V[j],Pr,Pl,zr,zl)
      for i in 1:j
        H[i,j] = dot(V[j+1],V[i])
        V[j+1] .= V[j+1] .- H[i,j] .* V[i]
      end
      H[j+1,j] = norm(V[j+1])
      V[j+1] ./= H[j+1,j]

      # Update QR
      for i in 1:j-1
        γ = c[i]*H[i,j] + s[i]*H[i+1,j]
        H[i+1,j] = -s[i]*H[i,j] + c[i]*H[i+1,j]
        H[i,j] = γ
      end

      # New Givens rotation, update QR and residual
      c[j], s[j], _ = LinearAlgebra.givensAlgorithm(H[j,j],H[j+1,j])
      H[j,j] = c[j]*H[j,j] + s[j]*H[j+1,j]; H[j+1,j] = 0.0
      g[j+1] = -s[j]*g[j]; g[j] = c[j]*g[j]

      β  = abs(g[j+1])
      j += 1
      done = update!(log,β)
    end
    j = j-1

    # Solve least squares problem Hy = g by backward substitution
    for i in j:-1:1
      g[i] = (g[i] - dot(H[i,i+1:j],g[i+1:j])) / H[i,i]
    end

    # Update solution & residual
    if isnothing(Pr)
      for i in 1:j
        x .+= g[i] .* V[i]
      end
    else
      fill!(zl,0.0)
      for i in 1:j
        zl .+= g[i] .* V[i]
      end
      solve!(zr,Pr,zl)
      x .+= zr
    end
    # The residual is only needed if we restart
    !done && krylov_residual!(V[1],x,A,b,Pl,zl)
  end

  finalize!(log,β)
  return x
end

SolverInterfaces.get_solver_tolerances(s::GMRESSolver) = s.log.tols # inexact-Newton requires this
