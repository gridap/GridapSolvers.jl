
using Gridap
using GridapDistributed
using PartitionedArrays

using LinearAlgebra
using SparseArrays
using BlockArrays

using Gridap.Arrays

using GridapSolvers

function mass(model)
  reffe = ReferenceFE(lagrangian, Float64, 1)
  V = FESpace(model, reffe)
  Ω = Triangulation(model)
  dΩ = Measure(Ω, 2)
  a(u,v) = ∫(u⋅v)dΩ
  A = assemble_matrix(a, V, V)
  return A, V
end

function hdiv(model,order=1)
  reffe = ReferenceFE(raviart_thomas, Float64, order-1)
  V = FESpace(model, reffe)
  Ω = Triangulation(model)
  dΩ = Measure(Ω, 2*order)
  a(u,v) = ∫(u⋅v + (∇⋅u)*(∇⋅v))dΩ
  A = assemble_matrix(a, V, V)
  return A, V
end

parts = (2, 1)
ranks = with_debug() do distribute
  distribute(LinearIndices((prod(parts),)))
end
#ranks = collect(LinearIndices((prod(parts),)))

model = CartesianDiscreteModel(ranks,parts,(0,1,0,1),(8,8))

A, V = hdiv(model,2)

# Fetch the ghost rows of the FE dofs (see GridapDistributed's PArraysExtras.jl)
new_rows = partition(get_free_dof_ids(V))
B = consistent(A, new_rows) |> fetch

A_main = centralize(A)
map(partition(B),partition(axes(B,1)),partition(axes(B,2))) do b, r, c
  b == A_main[local_to_global(r),local_to_global(c)]
end
