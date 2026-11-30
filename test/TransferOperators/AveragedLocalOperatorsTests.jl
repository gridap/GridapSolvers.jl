module AveragedLocalOperatorsTests

using Test
using LinearAlgebra, SparseArrays
using Gridap, Gridap.Arrays, Gridap.Geometry, Gridap.Adaptivity
using GridapSolvers.TransferOperators

poly(k) = x -> 1.0 + x[1]^k + 2*x[1]*x[end]^(k-1) + x[end]
lagrange(t, k; kw...) = FESpace(t, ReferenceFE(lagrangian, Float64, k); kw...)
dofs(q, V) = get_free_dof_values(interpolate(q, V))
err(a, b) = maximum(abs, a - b)

# L² projection matrix V_from → V_to on the measure dΩ (global mass solve)
function l2_projection(Vto, Vfrom, dΩ)
  M = assemble_matrix((u, v) -> ∫(u*v)dΩ, Vto, Vto)
  B = assemble_matrix((u, v) -> ∫(u*v)dΩ, Vfrom, Vto)
  return Matrix(M) \ Matrix(B)
end

function main(model, k; tol = 1e-10)
  D = num_cell_dims(model)
  q, q1 = poly(k), poly(k+1)
  A(args...; kw...) = averaged_local_operator(args...; kw...)
  cells, faces = Triangulation(model), Triangulation(ReferenceFE{D-1}, model)
  CG, CGd = lagrange(model, k), lagrange(model, k; dirichlet_tags = "boundary")
  DG, DG1 = lagrange(model, k; conformity = :L2), lagrange(model, k+1; conformity = :L2)
  FDG, FCG = lagrange(faces, k; conformity = :L2), lagrange(faces, k; conformity = :H1)
  stars = PatchTopology(ReferenceFE{0}, model)

  # Exact on P_k: cell patches, :measure weights, Dirichlet target, vertex stars, faces
  @test err(A(CG, DG; degree = 2k) * dofs(q, DG), dofs(q, CG)) < tol
  @test err(A(CG, DG; degree = 2k, weights = :measure) * dofs(q, DG), dofs(q, CG)) < tol
  @test err(A(CGd, DG; degree = 2k) * dofs(q, DG), dofs(q, CGd)) < tol
  @test err(A(CG, DG, stars; degree = 2k) * dofs(q, DG), dofs(q, CG)) < tol
  @test err(A(FDG, DG; degree = 2k) * dofs(q, DG), dofs(q, FDG)) < tol
  @test err(A(FCG, DG; degree = 2k) * dofs(q, DG), dofs(q, FCG)) < tol
  @test err(A(FDG, DG, stars; degree = 2k) * dofs(q, DG), dofs(q, FDG)) < tol
  @test err(A(FCG, DG, stars; degree = 2k) * dofs(q, DG), dofs(q, FCG)) < tol

  # Identity for source = target
  for V in (CG, DG, FDG, FCG)
    @test err(A(V, V; degree = 2k), I) < tol
  end

  # Higher-degree source: L² projections
  dΩ, dΓ = Measure(cells, 2k + 2), Measure(faces, 2k + 2)
  Π = l2_projection(DG, DG1, dΩ)
  @test err(A(DG, DG1; degree = 2k + 2), Π) < tol
  @test err(A(CG, DG1; degree = 2k + 2), A(CG, DG; degree = 2k) * Π) < tol
  FDG1 = lagrange(faces, k+1; conformity = :L2)
  @test err(A(FDG, DG1; degree = 2k + 2) * dofs(q1, DG1), l2_projection(FDG, FDG1, dΓ) * dofs(q1, FDG1)) < tol

  # Edges of 3D meshes: from the cells and from the faces (patches of faces)
  if D == 3
    edges = Triangulation(ReferenceFE{1}, model)
    EDG, ECG = lagrange(edges, k; conformity = :L2), lagrange(edges, k; conformity = :H1)
    @test err(A(EDG, DG; degree = 2k) * dofs(q, DG), dofs(q, EDG)) < tol
    @test err(A(ECG, DG; degree = 2k) * dofs(q, DG), dofs(q, ECG)) < tol
    @test err(A(ECG, DG, stars; degree = 2k) * dofs(q, DG), dofs(q, ECG)) < tol
    @test err(A(EDG, FDG; degree = 2k) * dofs(q, FDG), dofs(q, EDG)) < tol
    @test err(A(ECG, FCG; degree = 2k) * dofs(q, FCG), dofs(q, ECG)) < tol
  end

  # Coarse → refined cells through the glue
  fmodel = refine(model)
  glue = get_adaptivity_glue(fmodel)
  fCG, fDG = lagrange(fmodel, k), lagrange(fmodel, k; conformity = :L2)
  @test err(A(fCG, CG, glue; degree = 2k) * dofs(q, CG), dofs(q, fCG)) < tol
  @test err(A(fDG, DG, glue; degree = 2k) * dofs(q, DG), dofs(q, fDG)) < tol
  @test err(A(fCG, DG, glue; degree = 2k) * dofs(q, DG), dofs(q, fCG)) < tol

  # Groups of patches: one group per patch = no groups; fine cells grouped by coarse parent =
  # one patch per coarse cell (its fine cells), the source being exact on every fine cell
  ncells = num_cells(model)
  @test err(A(CG, DG; degree = 2k, groups = 1:ncells), A(CG, DG; degree = 2k)) < tol
  @test err(A(CG, DG; degree = 2k, groups = 1:ncells, weights = :measure), A(CG, DG; degree = 2k, weights = :measure)) < tol
  fcell_to_ccell = glue.n2o_faces_map[end]
  ccell_patches = PatchTopology(get_grid_topology(fmodel), Table(map(c -> Int32.(c), glue.o2n_faces_map)))
  ω = collect(1.0:ncells)
  for V in (fCG, fDG)
    Pc = A(V, DG, glue, ccell_patches; degree = 2k, weights = ω)
    @test err(A(V, DG, glue; degree = 2k, weights = ω, groups = fcell_to_ccell), Pc) < tol
    @test err(A(V, DG, glue; degree = 2k, weights = :measure, groups = fcell_to_ccell), A(V, DG, glue, ccell_patches; degree = 2k, weights = :measure)) < tol
  end

  # Trial spaces: same operator as the underlying test space (columns = free source dofs, the
  # Dirichlet values play no role), also moved through the glue
  U = TrialFESpace(CGd, q)
  @test err(A(CG, U; degree = 2k), A(CG, CGd; degree = 2k)) < tol
  @test err(A(fCG, U, glue; degree = 2k), A(fCG, CGd, glue; degree = 2k)) < tol
end

for k in 1:2
  main(CartesianDiscreteModel((0,1,0,1), (4,4)), k)
  main(simplexify(CartesianDiscreteModel((0,1,0,1), (4,4))), k)
end
main(CartesianDiscreteModel((0,1,0,1,0,1), (2,2,2)), 1)

end # module
