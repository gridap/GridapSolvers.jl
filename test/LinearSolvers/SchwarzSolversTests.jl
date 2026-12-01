module SchwarzSolversTests

using Test
using MPI
using Gridap, Gridap.Algebra
using LinearAlgebra, SparseArrays
using GridapDistributed
using PartitionedArrays

using GridapSolvers
using GridapSolvers.LinearSolvers

function main(distribute,np)
  sol(x) = x[1] + x[2]
  f(x)   = -Δ(sol)(x)

  parts = distribute(LinearIndices((prod(np),)))
  model = CartesianDiscreteModel(parts,np,(0,1,0,1),(8,8))

  order  = 1
  qorder = order*2 + 1
  reffe  = ReferenceFE(lagrangian,Float64,order)
  Vh     = TestFESpace(model,reffe;conformity=:H1,dirichlet_tags="boundary")
  Uh     = TrialFESpace(Vh,sol)
  u      = interpolate(sol,Uh)

  Ω      = Triangulation(model)
  dΩ     = Measure(Ω,qorder)
  a(u,v) = ∫(v⋅u)*dΩ
  l(v)   = ∫(v⋅sol)*dΩ

  op = AffineFEOperator(a,l,Uh,Vh)
  A, b = get_matrix(op), get_vector(op)

  P = SchwarzLinearSolver(LUSolver())
  solver = CGSolver(P;rtol=1.0e-8,verbose=i_am_main(parts))
  ns = numerical_setup(symbolic_setup(solver,A),A)
  x = allocate_in_domain(A); fill!(x,zero(eltype(x)))
  solve!(x,ns,b)

  u  = interpolate(sol,Uh)
  uh = FEFunction(Uh,x)
  eh = uh - u
  E  = sum(∫(eh*eh)*dΩ)
  if i_am_main(parts)
    println("L2 Error: ", E)
  end
  
  @test E < 1.e-8
end

# Gather a PSparseMatrix and a PVector into global arrays (DebugArray only)
function global_matrix(A)
  I, J, V = Int[], Int[], Float64[]
  map(partition(A),partition(axes(A,1)),partition(axes(A,2))) do a, rows, cols
    owner, l2g_rows, l2g_cols = local_to_owner(rows), local_to_global(rows), local_to_global(cols)
    for (i,j,v) in zip(findnz(a)...)
      if owner[i] == part_id(rows)
        push!(I,l2g_rows[i]); push!(J,l2g_cols[j]); push!(V,v)
      end
    end
  end
  n = length(axes(A,1))
  return sparse(I,J,V,n,n)
end

function global_vector(x)
  y = zeros(length(axes(x,1)))
  map((xo,ids) -> (y[own_to_global(ids)] .= xo),own_values(x),partition(axes(x,1)))
  return y
end

# Additive Schwarz on the global matrix, y = Σᵢ R̃ᵢᵀ Aᵢ⁻¹ Rᵢ b. R̃ᵢ = Rᵢ for `:basic`,
# R̃ᵢᵀ keeps only the rows of subdomain i for `:restrict`.
function schwarz_reference(G,b,subdomains,overlap;type)
  y = zeros(length(b))
  map(subdomains) do subs
    for sub in subs
      members = collect(sub)
      for _ in 1:overlap
        members = [members; setdiff(unique(findnz(G[members,:])[2]),members)]
      end
      z = Matrix(G[members,members]) \ b[members]
      if type == :restrict
        y[sub] = z[1:length(sub)]
      else
        y[members] += z
      end
    end
  end
  return y
end

# Subdomains of `n` consecutive owned rows
function row_blocks(A,n)
  map(partition(axes(A,1))) do rows
    own = collect(own_to_global(rows))
    [own[i:min(i+n-1,end)] for i in 1:n:length(own)]
  end
end

# Q2 system of `a` and `l` on a 16x16 mesh, with u = x + y on the boundary
function q2_system(parts,np,a,l)
  sol(x) = x[1] + x[2]
  model = CartesianDiscreteModel(parts,np,(0,1,0,1),(16,16))
  Vh = TestFESpace(model,ReferenceFE(lagrangian,Float64,2);conformity=:H1,dirichlet_tags="boundary")
  Uh = TrialFESpace(Vh,sol)
  dΩ = Measure(Triangulation(model),5)
  op = AffineFEOperator((u,v) -> a(u,v,dΩ),v -> l(v,dΩ),Uh,Vh)
  return get_matrix(op), get_vector(op), Uh, dΩ, interpolate(sol,Uh)
end

# Solves, checks the error, and checks that `numerical_setup!` gives the same iterations
function check_solve(solver,A,b,Uh,dΩ,u)
  ns = numerical_setup(symbolic_setup(solver,A),A)
  x = allocate_in_domain(A); fill!(x,zero(eltype(x)))
  solve!(x,ns,b)
  eh = FEFunction(Uh,x) - u
  @test sum(∫(eh*eh)*dΩ) < 1.e-10
  niters = solver.log.num_iters
  numerical_setup!(ns,A)
  fill!(x,zero(eltype(x)))
  solve!(x,ns,b)
  @test solver.log.num_iters == niters
  return niters
end

# Compares one application of `P` with `schwarz_reference` (DebugArray only)
function check_application(P,A,b,subdomains,overlap,type)
  isa(partition(A),DebugArray) || return nothing
  y = allocate_in_domain(A)
  solve!(y,numerical_setup(symbolic_setup(P,A),A),b)
  reference = schwarz_reference(global_matrix(A),global_vector(b),subdomains,overlap;type)
  @test norm(global_vector(y) - reference) <= 1.e-10*norm(reference)
  return global_vector(y)
end

# `numerical_setup!` with 2A halves the result
function check_inplace_setup(P,A,b)
  ns = numerical_setup(symbolic_setup(P,A),A)
  y1, y2 = allocate_in_domain(A), allocate_in_domain(A)
  solve!(y1,ns,b)
  map(a -> rmul!(nonzeros(a),2),partition(A))
  numerical_setup!(ns,A)
  solve!(y2,ns,b)
  map(a -> rmul!(nonzeros(a),0.5),partition(A))
  @test norm(y1 - 2*y2) <= 1.e-8*norm(y1)
end

# Restricted additive Schwarz with GMRES on a convection-diffusion problem
function main_restrict(distribute,np)
  parts = distribute(LinearIndices((prod(np),)))
  β = VectorValue(10.0,4.0)
  a(u,v,dΩ) = ∫(∇(v)⋅∇(u) + v*(β⋅∇(u)))*dΩ
  l(v,dΩ)   = ∫(v*(β⋅VectorValue(1.0,1.0)))*dΩ  # −Δu + β⋅∇u for u = x + y
  A, b, Uh, dΩ, u = q2_system(parts,np,a,l)

  subdomains = row_blocks(A,20)
  iterations = map((0,1,2)) do overlap
    P = AdditiveSchwarzSolver(subdomains;overlap,type=:restrict)
    check_application(P,A,b,subdomains,overlap,:restrict)
    solver = GMRESSolver(100;Pr=P,maxiter=100,atol=1.0e-14,rtol=1.0e-10,verbose=i_am_main(parts))
    check_solve(solver,A,b,Uh,dΩ,u)
  end
  i_am_main(parts) && println("Restricted additive Schwarz GMRES iterations (overlap 0, 1, 2): ", iterations)

  # LU and Krylov local solvers
  krylov = GMRESSolver(100;maxiter=200,atol=1.0e-14,rtol=1.0e-13)
  for local_solver in (LUSolver(),krylov)
    P = AdditiveSchwarzSolver(subdomains;overlap=1,type=:restrict,local_solver)
    check_application(P,A,b,subdomains,1,:restrict)
    check_inplace_setup(P,A,b)
  end
  @test iterations[2] < iterations[1] && iterations[3] <= iterations[2]
end

# Basic additive Schwarz with CG on a Poisson problem
function main_basic(distribute,np)
  parts = distribute(LinearIndices((prod(np),)))
  a(u,v,dΩ) = ∫(∇(v)⋅∇(u))*dΩ
  l(v,dΩ)   = ∫(0*v)*dΩ  # −Δu = 0 for u = x + y
  A, b, Uh, dΩ, u = q2_system(parts,np,a,l)

  subdomains = row_blocks(A,20)
  iterations = map((0,1,2)) do overlap
    P = AdditiveSchwarzSolver(subdomains;overlap,type=:basic)
    y = check_application(P,A,b,subdomains,overlap,:basic)

    # Without overlap, `:basic` and `:restrict` coincide
    if iszero(overlap) && !isnothing(y)
      R = AdditiveSchwarzSolver(subdomains;overlap,type=:restrict)
      @test check_application(R,A,b,subdomains,overlap,:restrict) == y
    end

    # Symmetry: v⋅(P w) = (P v)⋅w
    ns = numerical_setup(symbolic_setup(P,A),A)
    v, w = prandn(partition(axes(A,1))), prandn(partition(axes(A,1)))
    Pv, Pw = allocate_in_domain(A), allocate_in_domain(A)
    solve!(Pv,ns,v); solve!(Pw,ns,w)
    @test abs(dot(v,Pw) - dot(Pv,w)) <= 1.e-10*abs(dot(v,Pw))

    solver = CGSolver(P;maxiter=200,atol=1.0e-14,rtol=1.0e-10,verbose=i_am_main(parts))
    check_solve(solver,A,b,Uh,dΩ,u)
  end
  i_am_main(parts) && println("Basic additive Schwarz CG iterations (overlap 0, 1, 2): ", iterations)
  @test iterations[2] < iterations[1] && iterations[3] <= iterations[2]
end

end # module
