# Averaged local operators between FE spaces, built from two pieces:
#
#   values   patch_projection(target, source, dΓ)    per patch of dΓ, the local L² projection of the
#                                                    source basis onto the local target space
#   weights  patch_weights(target, dΓ; weights)      per patch, one weight per local target dof,
#                                                    a partition of unity on the target dofs
#
# combined into the triplet `([mats], [rows], [cols])` (Gridap's assembly data) by
# `averaged_local_operator_contributions`, and assembled by `averaged_local_operator`. Both entry
# points take
#
#   (target, source, dΓ::Measure)          everything explicit
#   (target, source, ptopo; degree)        measure built on the patches of `ptopo`
#   (target, source; degree)               one patch per cell of the source triangulation
#   (target, source, glue, args...)        the source lives on the coarse model of `glue`: it is
#                                          moved onto the fine model first (`move_space`)
#
# The weights are normalised per target dof, so the operator is the identity whenever the source,
# restricted to each patch, lies in the local target space. Examples: Oswald averaging (CG ← DG),
# L² projections (non-overlapping patches), traces (target on faces of the patches), transfers
# between nested meshes (glue).

"""
    patch_projection(target, source, dΓ::Measure) -> ([mats], [rows], [cols])

Per patch of the `PatchTriangulation` of `dΓ`, the local L² projection (on that triangulation) of
the source basis onto the target basis: rows = local target dofs (`generate_patch_dof_ids`),
columns = local free source dofs (`get_patch_assembly_ids`). Unweighted.
"""
function patch_projection(target, source, dΓ::Measure)
  Γ = get_triangulation(dΓ.quad)
  Π(u) = change_domain(u, Γ, DomainStyle(u))
  mass(u, v) = ∫(Π(u) * Π(v)) * dΓ
  P = LocalOperator(LocalSolveMap(), Γ.ptopo, FESpaces.FESpaceWithoutBCs(target), source, mass, mass)
  mats = lazy_map(P.local_map, P.weakform(get_trial_fe_basis(source)))
  rows = FESpaces.generate_patch_dof_ids(target, Γ.ptopo)
  cols = FESpaces.get_patch_assembly_ids(source, Γ.ptopo)
  return ([mats], [rows], [cols])
end

"""
    patch_weights(target, dΓ::Measure; weights = :uniform, groups = nothing) -> per patch weight vectors

A partition of unity on the target dofs, over the patches of the `PatchTriangulation` of `dΓ`
gathered in groups (`groups[p]`: the group of patch `p`, labels `1:ng`; default: one group per
patch). Weight of the local target dof `i` of patch `p` in group `g`:

    ω_g / (n_{g,i} Σ_{h ∋ i} ω_h)    (0 for Dirichlet dofs),

with `n_{g,i}` the number of patches of `g` containing `i`, i.e. each group around `i` gets
`ω_g / Σ_{h ∋ i} ω_h`, split evenly among its patches. Raw group weights `ω`:
  - `:uniform`: 1;
  - `:measure`: the measure of the patch triangulation, `∫(1)dΓ` on the patches of the group;
  - a vector: one value per group.
"""
function patch_weights(target, dΓ::Measure; weights = :uniform, groups = nothing)
  Γ = get_triangulation(dΓ.quad)
  np = Geometry.num_patches(Γ.ptopo)
  if isnothing(groups)
    groups = Base.OneTo(np)
  else
    @assert length(groups) == np "One group per patch expected"
  end
  ng = isempty(groups) ? 0 : Int(maximum(groups))

  if weights == :uniform
    ω = fill(1.0, ng)
  elseif weights == :measure
    ω = zeros(ng)
    for (p, m) in zip(Γ.glue.tface_to_patch, get_array(∫(1)dΓ))
      ω[groups[p]] += m
    end
  else
    @assert length(weights) == ng "One weight per group (per patch without groups) expected"
    ω = weights
  end

  # n_{g,i} and Σ_{h ∋ i} ω_h
  rows = FESpaces.generate_patch_dof_ids(target, Γ.ptopo)
  gs, is = Int[], Int[]
  for p in 1:np, i in dataview(rows, p)
    i > 0 && (push!(gs, groups[p]); push!(is, i))
  end
  n = sparse(gs, is, ones(Int, length(gs)), ng, num_free_dofs(target))
  ω_tot = zeros(num_free_dofs(target))
  for (g, i, _) in zip(findnz(n)...)
    ω_tot[i] += ω[g]
  end
  return lazy_map(rows, groups) do dofs, g
    map(i -> i > 0 ? ω[g] / (n[g, i] * ω_tot[i]) : 0.0, dofs)
  end
end

"""
    averaged_local_operator_contributions(target, source, dΓ::Measure; weights = :uniform, groups = nothing)
    averaged_local_operator_contributions(target, source, ptopo::PatchTopology; degree, weights = :uniform, groups = nothing)
    averaged_local_operator_contributions(target, source; degree, weights = :uniform, groups = nothing)
    averaged_local_operator_contributions(target, source, glue::AdaptivityGlue, args...; kwargs...)

The triplet `([mats], [rows], [cols])` of the averaged local operator `source → target`: the
patch projections (`patch_projection`) weighted by `patch_weights` (`weights`, `groups`). Rows:
target dofs, columns: free source dofs.

- With `ptopo`, the projection is on the faces of the patches of the dimension of `target`,
  which must be ≤ that of the patch cells (`PatchTriangulation` for the patch cells,
  `PatchFaceTriangulation` for lower-dimensional faces; quadrature of degree `degree`).
  Patches with cells where `source` is not defined are dropped (`filter`), together with their
  entries of `groups` (and of `weights` if given per patch).
- Without `ptopo`: one patch per cell of the source triangulation, in its order.
- With `glue`: `source` lives on the coarse model; it is moved onto the fine model first.

With `groups`, the patches of a group act as one patch for the averaging: when the source,
restricted to each patch, lies in the local target space, grouping patches is the same as
taking their union as a single patch, with cheaper local solves.
"""
function averaged_local_operator_contributions(target, source, dΓ::Measure; weights = :uniform, groups = nothing)
  (mats,), (rows,), (cols,) = patch_projection(target, source, dΓ)
  w = patch_weights(target, dΓ; weights, groups)
  return ([lazy_map((w, A) -> Diagonal(w) * A, w, mats)], [rows], [cols])
end

function averaged_local_operator_contributions(
  target, source, ptopo::PatchTopology; degree, weights = :uniform, groups = nothing
)
  model = get_background_model(get_triangulation(target))
  Dt = num_cell_dims(get_triangulation(target))
  Ds = num_cell_dims(get_triangulation(source))
  @assert Ds == num_cell_dims(ptopo) "The patch cells must have the dimension of the source"
  @assert Dt <= Ds "The target must live on faces of the patch cells"

  # Drop the patches with cells outside the source triangulation, and their per patch data
  in_source = falses(num_faces(model, Ds))
  in_source[get_glue(get_triangulation(source), Val(Ds)).tface_to_mface] .= true
  is_inside(cells) = all(c -> in_source[c], cells)
  patch_cells = Geometry.get_patch_cells(ptopo)
  kept = findall(p -> is_inside(dataview(patch_cells, p)), 1:length(patch_cells))
  if length(kept) < length(patch_cells)
    ptopo = filter(is_inside, ptopo)
    if !isnothing(groups)
      groups = groups[kept]
    elseif weights isa AbstractVector
      weights = weights[kept]
    end
  end

  if Dt == Ds
    Γ = PatchTriangulation(ReferenceFE{Dt}, model, ptopo) 
  else
    Γ = PatchFaceTriangulation(ReferenceFE{Dt}, model, ptopo)
  end
  return averaged_local_operator_contributions(target, source, Measure(Γ, degree); weights, groups)
end

function averaged_local_operator_contributions(target, source; kwargs...)
  trian = get_triangulation(source)
  d = num_cell_dims(trian)
  topo = GridTopology(Polytope{d}, get_grid_topology(get_background_model(trian)))
  cells = collect(Int32, get_glue(trian, Val(d)).tface_to_mface)
  ptopo = PatchTopology(topo, Table(cells, collect(Int32, 1:length(cells)+1)))
  return averaged_local_operator_contributions(target, source, ptopo; kwargs...)
end

function averaged_local_operator_contributions(target, source, glue::AdaptivityGlue, args...; kwargs...)
  model = get_background_model(get_triangulation(target))
  return averaged_local_operator_contributions(target, move_space(source, model, glue), args...; kwargs...)
end

"""
    averaged_local_operator(target, source, args...; kwargs...) -> sparse matrix

The assembled `averaged_local_operator_contributions(target, source, args...; kwargs...)`:
rows = free target dofs, columns = free source dofs.
"""
function averaged_local_operator(target, source, args...; kwargs...)
  data = averaged_local_operator_contributions(target, source, args...; kwargs...)
  return assemble_matrix(SparseMatrixAssembler(source, target), data)
end

"""
    move_space(space, trian, glue)
    move_space(space, model, glue)

`space`, on the d-faces of the coarse model of `glue`, moved onto the d-faces of `trian` (fine
model, each inside a coarse d-face), or onto all the d-faces of the fine `model` that lie inside
a coarse d-face: each fine face gets the basis (in physical coordinates) and the dof ids of its
coarse parent.
"""
function move_space(space, model::DiscreteModel, glue::AdaptivityGlue)
  d = num_cell_dims(get_triangulation(space))
  faces = findall(!iszero, glue.n2o_faces_map[d+1])

  if length(faces) == num_faces(model, d)
    trian = Triangulation(ReferenceFE{d}, model) 
  else
    trian = Triangulation(ReferenceFE{d}, model, faces)
  end
  return move_space(space, trian, glue)
end

function move_space(space, trian::Triangulation, glue::AdaptivityGlue)
  d = num_cell_dims(trian)
  ffaces = get_glue(trian, Val(d)).tface_to_mface
  cfaces = glue.n2o_faces_map[d+1][ffaces]
  parents = get_glue(get_triangulation(space), Val(d)).mface_to_tface[cfaces]
  @assert all(>(0), parents) "Every face of `trian` must lie in a face of the space"

  basis = get_fe_basis(space)
  shapefuns = CellData.get_data(basis)
  if DomainStyle(basis) isa ReferenceDomain # to physical coordinates
    shapefuns = lazy_map(Broadcasting(∘), shapefuns, lazy_map(inverse_map, get_cell_map(get_triangulation(space))))
  end
  fe_basis = FESpaces.SingleFieldFEBasis(lazy_map(Reindex(shapefuns), parents), trian, FESpaces.TestBasis(), PhysicalDomain())
  dof_ids = Table(lazy_map(Reindex(get_cell_dof_ids(space)), parents))
  is_dirichlet = map(ids -> any(<(0), ids), dof_ids)
  ndir = num_dirichlet_dofs(space)
  return FESpaces.PolytopalFESpace(
    get_vector_type(space), num_free_dofs(space), ndir, dof_ids, fe_basis,
    is_dirichlet, ones(Int8, ndir), Int32.(findall(is_dirichlet)), Int(ndir > 0), 0, 0, nothing
  )
end
