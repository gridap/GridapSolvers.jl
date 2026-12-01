
struct RedistributionOperator{A,B}
  indices_to   :: A
  indices_from :: B
  reverse      :: Bool
end

Base.reverse(op::RedistributionOperator) = RedistributionOperator(op.indices_from, op.indices_to, !op.reverse)

function RedistributionOperator(
  model_to, space_to, space_from, glue::RedistributeGlue, reverse::Bool
)
  T = isnothing(space_from) ? typeof(space_to) : typeof(space_from)
  RedistributionOperator(
    T, model_to, space_to, space_from, glue, reverse
  )
end

function RedistributionOperator(
  ::Union{Type{<:DistributedSingleFieldFESpace},Type{<:DistributedMultiFieldFESpace}}, 
  model_to, space_to, space_from, glue::RedistributeGlue, reverse::Bool
)
  if !isnothing(space_to)
    dof_ids_to = partition(get_free_dof_ids(space_to))
    to_cell_to_to_lid = _get_unified_cell_dof_ids(space_to)
  else
    dof_ids_to, to_cell_to_to_lid = nothing, nothing
  end
  if !isnothing(space_from)
    dof_ids_from = partition(get_free_dof_ids(space_from))
    from_cell_to_from_lid = _get_unified_cell_dof_ids(space_from)
  else
    dof_ids_from, from_cell_to_from_lid = nothing, nothing
  end
  indices_from, indices_to = GridapDistributed.redistribute_indices(
    dof_ids_from, from_cell_to_from_lid, to_cell_to_to_lid, model_to, glue; reverse,
  )
  return RedistributionOperator(indices_to, indices_from, reverse)
end

function RedistributionOperator(
  ::Type{<:DistributedMultiFieldFESpace{<:BlockMultiFieldStyle{NB}}}, 
  model_to, space_to, space_from, glue::RedistributeGlue, reverse::Bool
) where NB
  if !isnothing(space_to)
    blocks_to = blocks(space_to)
  else
    blocks_to = [nothing for i in 1:NB]
  end
  if !isnothing(space_from)
    blocks_from = blocks(space_from)
  else
    blocks_from = [nothing for i in 1:NB]
  end
  indices_from, indices_to = (), ()
  for i in 1:NB
    op_i = RedistributionOperator(
      model_to, blocks_to[i], blocks_from[i], glue, reverse
    )
    indices_from = (indices_from..., op_i.indices_from)
    indices_to = (indices_to..., op_i.indices_to)
  end
  return RedistributionOperator(indices_to, indices_from, reverse)
end

function _get_unified_cell_dof_ids(space::DistributedSingleFieldFESpace)
  get_cell_dof_ids(space)
end
function _get_unified_cell_dof_ids(space::DistributedMultiFieldFESpace)
  map(_get_unified_cell_dof_ids,local_views(space))
end
function _get_unified_cell_dof_ids(space::DistributedMultiFieldFESpace{<:BlockMultiFieldStyle})
  map(_get_unified_cell_dof_ids,blocks(space)) |> Tuple
end
function _get_unified_cell_dof_ids(space::MultiFieldFESpace)
  offsets = MultiField.compute_field_offsets(space) |> Tuple
  cell_dof_ids = map(get_cell_dof_ids,space) |> Tuple
  return Arrays.append_tables_locally(offsets, cell_dof_ids)
end

function RedistributionOperator(sh::FESpaceHierarchyLevel,reverse::Bool)
  if !reverse
    model_to = get_model(sh)
    space_to = get_fe_space(sh)
    space_from = get_fe_space_before_redist(sh)
  else
    model_to = get_model_before_redist(sh)
    space_to = get_fe_space_before_redist(sh)
    space_from = get_fe_space(sh)
  end
  glue = sh.mh_level.red_glue
  return RedistributionOperator(model_to, space_to, space_from, glue, reverse)
end

function change_parts_indices(indices, new_parts)
  ng = !isnothing(indices) ? map(global_length,indices) : nothing
  l2g = !isnothing(indices) ? map(local_to_global, indices) : nothing
  l2o = !isnothing(indices) ? map(local_to_owner, indices) : nothing

  ng = emit(change_parts(ng,new_parts;default=0))
  new_l2g = change_parts(l2g, new_parts; default=Int[])
  new_l2o = change_parts(l2o, new_parts; default=Int32[])
  return map(LocalIndices,ng, new_parts, new_l2g, new_l2o)
end

function redistribution_cache(x_to, x_from, indices_to, indices_from)
  parts = linear_indices(indices_to)
  x_ids_from = change_parts_indices(!isnothing(x_from) ? partition(axes(x_from,1)) : nothing, parts)
  if !matching_local_indices(PRange(x_ids_from), PRange(indices_from))
    @assert matching_own_indices(PRange(x_ids_from), PRange(indices_from))
    x_ids_to = GridapDistributed.reindex_partition(x_ids_from, indices_from, indices_to)
  else
    x_ids_to = indices_to
  end
  T = isnothing(x_from) ? eltype(x_to) : eltype(x_from)
  values_from = change_parts(partition, x_from, parts; default = T[])
  values_to = change_parts(partition, x_to, parts; default = T[])
  caches = GridapDistributed.p_vector_redistribution_cache(values_from, indices_from, indices_to)
  return (values_to, values_from), (x_ids_to, x_ids_from), (x_to, x_from), caches
end

function redistribution_cache(x_to, x_from, indices_to::Tuple, indices_from::Tuple)
  nb = length(indices_to)
  blocks_to = isnothing(x_to) ? [nothing for i in 1:nb] : blocks(x_to)
  blocks_from = isnothing(x_from) ? [nothing for i in 1:nb] : blocks(x_from)
  cache = map(blocks_to, blocks_from, [indices_to...], [indices_from...]) do block_to, block_from, indices_to_i, indices_from_i
    redistribution_cache(block_to, block_from, indices_to_i, indices_from_i)
  end
  return cache
end

function redistribution_cache(x_to, op::RedistributionOperator, x_from)
  return redistribution_cache(x_to, x_from, op.indices_to, op.indices_from)
end

function GridapDistributed.redistribute!(x_to,op::RedistributionOperator,x_from,cache)
  values, indices, owners, caches = cache
  @assert (x_to, x_from) == owners
  t = GridapDistributed.redistribute!(values..., indices..., caches)
  wait(t)
  return x_to
end

function GridapDistributed.redistribute!(x_to,op::RedistributionOperator,x_from,cache::Array)
  nb = length(cache)
  blocks_to = (isnothing(x_to) ? [nothing for i in 1:nb] : blocks(x_to)) |> Tuple
  blocks_from = (isnothing(x_from) ? [nothing for i in 1:nb] : blocks(x_from)) |> Tuple
  for i in 1:nb
    GridapDistributed.redistribute!(blocks_to[i], op, blocks_from[i], cache[i])
  end
  return x_to
end

function GridapDistributed.redistribute(x_to,op::RedistributionOperator,x_from)
  caches = redistribution_cache(x_to, op, x_from)
  return redistribute!(x_to,op,x_from,caches)
end

"""
"""
struct DistributedGridTransferOperator{T,R,M,A,B}
  sh     :: A
  cache  :: B

  function DistributedGridTransferOperator(
    op_type::Symbol,redist::Bool,restriction_method::Symbol,sh::FESpaceHierarchy,cache
  )
    T = typeof(Val(op_type))
    R = typeof(Val(redist))
    M = typeof(Val(restriction_method))
    A = typeof(sh)
    B = typeof(cache)
    new{T,R,M,A,B}(sh,cache)
  end
end

### Constructors

"""
"""
function RestrictionOperator(lev::Int,sh::FESpaceHierarchy,qdegree::Int;kwargs...)
  return DistributedGridTransferOperator(lev,sh,qdegree,:restriction;kwargs...)
end

"""
"""
function ProlongationOperator(lev::Int,sh::FESpaceHierarchy,qdegree::Int;kwargs...)
  return DistributedGridTransferOperator(lev,sh,qdegree,:prolongation;kwargs...)
end

function DistributedGridTransferOperator(
  lev::Int,sh::FESpaceHierarchy,qdegree::Int,op_type::Symbol;
  mode::Symbol=:solution,restriction_method::Symbol=:projection,
  solver=LUSolver()
)
  @check lev < num_levels(sh)
  @check op_type ∈ [:restriction, :prolongation]
  @check mode ∈ [:solution, :residual]
  @check restriction_method ∈ [:projection, :interpolation, :dof_mask]

  # Refinement
  if (op_type == :prolongation) || (restriction_method ∈ [:interpolation,:dof_mask])
    cache_refine = _get_interpolation_cache(lev,sh,qdegree,mode)
  elseif mode == :solution
    cache_refine = _get_projection_cache(lev,sh,qdegree,mode,solver)
  else
    cache_refine = _get_transpose_cache(lev,sh)
    if isnothing(cache_refine)
      cache_refine = _get_dual_projection_cache(lev,sh,qdegree,solver)
      restriction_method = :dual_projection
    else
      restriction_method = :transpose
    end
  end

  # Redistribution
  redist = has_redistribution(sh,lev)
  cache_redist = _get_redistribution_cache(lev,sh,mode,op_type,restriction_method,cache_refine)

  cache = cache_refine, cache_redist
  return DistributedGridTransferOperator(op_type,redist,restriction_method,sh,cache)
end

function _get_interpolation_cache(lev::Int,sh::FESpaceHierarchy,qdegree,mode::Symbol)
  cparts = get_level_parts(sh,lev+1)

  if i_am_in(cparts)
    model_h = get_model_before_redist(sh,lev)
    Uh   = get_fe_space_before_redist(sh,lev)
    fv_h = zero_free_values(Uh)
    dv_h = (mode == :solution) ? get_dirichlet_dof_values(Uh) : zero_dirichlet_values(Uh)

    UH   = get_fe_space(sh,lev+1)
    fv_H = zero_free_values(UH)
    dv_H = (mode == :solution) ? get_dirichlet_dof_values(UH) : zero_dirichlet_values(UH)

    matrices = interpolation_matrices(Uh,UH,model_h)
    cache_refine = model_h, Uh, fv_h, dv_h, UH, fv_H, dv_H, matrices
  else
    model_h = get_model_before_redist(sh,lev)
    Uh      = get_fe_space_before_redist(sh,lev)
    cache_refine = model_h, Uh, nothing, nothing, nothing, nothing, nothing, nothing
  end

  return cache_refine
end

# For each part, the matrices `(Pf,Pd,work)` that interpolate the coarse space `UH` into the fine
# space `Uh`: the owned free values of the interpolant are `Pf*xH + Pd*dH`, with `xH` the local free
# values and `dH` the Dirichlet values of `UH`. `work` is a buffer for the products. Returns
# `nothing` for the spaces excluded by `_has_interpolation_matrices`.
function interpolation_matrices(Uh,UH,model_h)
  _has_interpolation_matrices(Uh) || return nothing
  glues = map(get_adaptivity_glue,local_views(model_h))
  dofs = partition(get_free_dof_ids(Uh))
  return map(_local_interpolation_matrices,local_views(Uh),local_views(UH),glues,dofs)
end

# Spaces with linear constraints (hanging dofs) or with metadata (e.g. a zero mean, which shifts
# the free values in `FEFunction`) are interpolated with `interpolate!`
_has_interpolation_matrices(U) = false
_has_interpolation_matrices(U::DistributedSingleFieldFESpace{A,B,C,D,Nothing}) where {A,B,C,D} = !has_constraints(U)

# The entries of local coarse dof k are the interpolant of the coarse function equal to one at dof k
# of every coarse cell. It is built as in `interpolate!`, so that any change of basis (e.g. the
# Raviart-Thomas sign flips) is included. Entries below `droptol` are rounding errors.
function _local_interpolation_matrices(Uh,UH,glue,dofs)
  droptol = 100*eps()
  dof_basis = get_fe_dof_basis(Uh)
  trian_h = get_triangulation(dof_basis)
  rows, cols, parents = get_cell_dof_ids(Uh), get_cell_dof_ids(UH), glue.n2o_faces_map[end]
  ndofs_H = length(first(cols))
  @check all(ids -> length(ids) == ndofs_H, cols) "The cells of the coarse space must have the same number of dofs"
  local_to_own_dof = local_to_own(dofs)

  I, J, V = Int32[], Int32[], Float64[]    # Free coarse dofs
  Id, Jd, Vd = Int32[], Int32[], Float64[] # Dirichlet coarse dofs
  rows_cache, cols_cache = array_cache(rows), array_cache(cols)
  for k in 1:ndofs_H
    unit = zeros(ndofs_H); unit[k] = 1
    uH = CellField(UH,Fill(unit,length(cols)))
    cell_values = dof_basis(CellField(uH,trian_h,DomainStyle(dof_basis)))
    values_cache = array_cache(cell_values)
    for (c,parent) in enumerate(parents)
      col = getindex!(cols_cache,cols,parent)[k]
      values = getindex!(values_cache,cell_values,c)
      row_ids = getindex!(rows_cache,rows,c)
      for (i,row) in enumerate(row_ids)
        (row > 0 && abs(values[i]) > droptol) || continue
        row = local_to_own_dof[row]
        iszero(row) && continue
        if col > 0
          push!(I,row); push!(J,col); push!(V,values[i])
        else
          push!(Id,row); push!(Jd,-col); push!(Vd,values[i])
        end
      end
    end
  end
  # Fine dofs shared by several cells get the same value from each
  keep(a,b) = b
  n, m, md = own_length(dofs), num_free_dofs(UH), num_dirichlet_dofs(UH)
  return sparse(I,J,V,n,m,keep), sparse(Id,Jd,Vd,n,md,keep), zeros(n)
end

# Interpolates the coarse free values `fv_H` into `fv_h`. Ghosts are made consistent, as in `interpolate!`.
function _interpolate!(fv_h,matrices,fv_H,dv_H,Uh,UH)
  wait(consistent!(fv_H))
  map(own_values(fv_h),matrices,partition(fv_H),dv_H) do yh, (Pf,Pd,work), xH, dH
    mul!(work,Pf,xH)
    nnz(Pd) > 0 && mul!(work,Pd,dH,1,1)
    copyto!(yh,work)
  end
  wait(consistent!(fv_h))
  return fv_h
end

function _interpolate!(fv_h,::Nothing,fv_H,dv_H,Uh,UH)
  uH = FEFunction(UH,fv_H,dv_H)
  interpolate!(uH,fv_h,Uh)
  return fv_h
end

# For nested spaces, the restriction of a residual is the transpose of the interpolation. Each part
# applies the transpose of its owned rows, then the ghost contributions are assembled.
function _get_transpose_cache(lev::Int,sh::FESpaceHierarchy)
  Uh = get_fe_space_before_redist(sh,lev)
  _has_interpolation_matrices(Uh) || return nothing

  cparts = get_level_parts(sh,lev+1)
  model_h = get_model_before_redist(sh,lev)
  if i_am_in(cparts)
    UH = get_fe_space(sh,lev+1)
    matrices = interpolation_matrices(Uh,UH,model_h)
    transposes = map(((Pf,Pd,work),) -> (sparse(transpose(Pf)),similar(work)),matrices)
    cache_refine = model_h, Uh, zero_free_values(Uh), UH, zero_free_values(UH), transposes
  else
    cache_refine = model_h, Uh, nothing, nothing, nothing, nothing
  end
  return cache_refine
end

# Restriction `y` of the fine residual `x_h`
function _restrict_with_transposes!(y,fv_H,transposes,x_h)
  map(partition(fv_H),transposes,own_values(x_h)) do yH, (Pt,work), xh
    copyto!(work,xh)
    mul!(yH,Pt,work)
  end
  wait(assemble!(fv_H))
  copy!(y,fv_H)
  return y
end

function _get_projection_cache(lev::Int,sh::FESpaceHierarchy,qdegree,mode::Symbol,solver)
  cparts = get_level_parts(sh,lev+1)

  if i_am_in(cparts)
    model_h = get_model_before_redist(sh,lev)
    Uh   = get_fe_space_before_redist(sh,lev)
    Ωh   = Triangulation(model_h)
    fv_h = zero_free_values(Uh)
    dv_h = (mode == :solution) ? get_dirichlet_dof_values(Uh) : zero_dirichlet_values(Uh)

    model_H = get_model(sh,lev+1)
    UH   = get_fe_space(sh,lev+1)
    VH   = get_fe_space(sh,lev+1)
    ΩH   = Triangulation(model_H)
    dΩH  = Measure(ΩH,qdegree)
    dΩhH = Measure(ΩH,Ωh,qdegree)

    aH(u,v)  = ∫(v⋅u)*dΩH
    lH(v,uh) = ∫(v⋅uh)*dΩhH
    assem    = SparseMatrixAssembler(UH,VH)

    fv_H   = zero_free_values(UH)
    dv_H   = zero_dirichlet_values(UH)
    u0     = FEFunction(UH,fv_H)      # Zero at free dofs
    u00    = FEFunction(UH,fv_H,dv_H) # Zero everywhere

    u_dir  = (mode == :solution) ? u0 : u00
    u,v    = get_trial_fe_basis(UH), get_fe_basis(VH)
    data   = collect_cell_matrix_and_vector(UH,VH,aH(u,v),lH(v,u00),u_dir)
    AH,bH0 = assemble_matrix_and_vector(assem,data)
    AH_ns  = numerical_setup(symbolic_setup(solver,AH),AH)
    xH     = allocate_in_domain(AH); fill!(xH,zero(eltype(xH)))
    bH     = copy(bH0)

    cache_refine = model_h, Uh, fv_h, dv_h, VH, AH_ns, lH, xH, bH, bH0, assem
  else
    model_h = get_model_before_redist(sh,lev)
    Uh      = get_fe_space_before_redist(sh,lev)
    cache_refine = model_h, Uh, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing
  end

  return cache_refine
end

function _get_dual_projection_cache(lev::Int,sh::FESpaceHierarchy,qdegree,solver)
  cparts = get_level_parts(sh,lev+1)

  if i_am_in(cparts)
    model_h = get_model_before_redist(sh,lev)
    Uh   = get_fe_space_before_redist(sh,lev)
    Ωh   = Triangulation(model_h)
    dΩh  = Measure(Ωh,qdegree)
    uh   = FEFunction(Uh,zero_free_values(Uh),zero_dirichlet_values(Uh))

    model_H = get_model(sh,lev+1)
    UH   = get_fe_space(sh,lev+1)
    ΩH   = Triangulation(model_H)
    dΩhH = Measure(ΩH,Ωh,qdegree)

    Mh = assemble_matrix((u,v)->∫(v⋅u)*dΩh,Uh,Uh)
    Mh_ns = numerical_setup(symbolic_setup(solver,Mh),Mh)

    assem = SparseMatrixAssembler(UH,UH)
    rh = allocate_in_domain(Mh); fill!(rh,zero(eltype(rh)))
    cache_refine = model_h, Uh, UH, Mh_ns, rh, uh, assem, dΩhH
  else
    model_h = get_model_before_redist(sh,lev)
    Uh      = get_fe_space_before_redist(sh,lev)
    cache_refine = model_h, Uh, nothing, nothing, nothing, nothing, nothing, nothing
  end

  return cache_refine
end

function _get_redistribution_cache(lev::Int,sh::FESpaceHierarchy,mode::Symbol,op_type::Symbol,restriction_method::Symbol,cache_refine)
  redist = has_redistribution(sh,lev)
  if !redist 
    cache_redist = nothing
    return cache_redist
  end

  Uh_red   = get_fe_space(sh,lev)
  fv_h_red = zero_free_values(Uh_red)

  if (op_type == :prolongation)
    model_h, Uh, fv_h, dv_h, UH, fv_H, dv_H = cache_refine
    op = RedistributionOperator(sh[lev],false)
    cache_exchange = redistribution_cache(fv_h_red, op, fv_h)
  elseif restriction_method ∈ [:interpolation,:dof_mask]
    model_h, Uh, fv_h, dv_h, UH, fv_H, dv_H = cache_refine
    op = RedistributionOperator(sh[lev],true)
    cache_exchange = redistribution_cache(fv_h, op, fv_h_red)
  elseif restriction_method == :transpose
    model_h, Uh, fv_h, UH, fv_H, transposes = cache_refine
    op = RedistributionOperator(sh[lev],true)
    cache_exchange = redistribution_cache(fv_h, op, fv_h_red)
  elseif restriction_method == :projection
    model_h, Uh, fv_h, dv_h, VH, AH, lH, xH, bH, bH0, assem = cache_refine
    op = RedistributionOperator(sh[lev],true)
    cache_exchange = redistribution_cache(fv_h, op, fv_h_red)
  else
    model_h, Uh, UH, Mh, rh, uh, assem, dΩhH = cache_refine
    fv_h = isa(uh,Nothing) ? nothing : get_free_dof_values(uh)
    op = RedistributionOperator(sh[lev],true)
    cache_exchange = redistribution_cache(fv_h, op, fv_h_red)
  end

  cache_redist = fv_h_red, op, cache_exchange
  return cache_redist
end

# TODO: Please replace this type of functions by a map functionality over hierarchies
function setup_transfer_operators(sh::FESpaceHierarchy,qdegree;kwargs...)
  prolongations = setup_prolongation_operators(sh,qdegree;kwargs...)
  restrictions  = setup_restriction_operators(sh,qdegree;kwargs...)
  return restrictions, prolongations
end

function setup_prolongation_operators(sh::FESpaceHierarchy,qdegree::Integer;kwargs...)
  qdegrees = Fill(qdegree,num_levels(sh))
  return setup_prolongation_operators(sh,qdegrees;kwargs...)
end

function setup_prolongation_operators(sh::FESpaceHierarchy,qdegrees::AbstractArray{<:Integer};kwargs...)
  @check length(qdegrees) == num_levels(sh)
  map(view(linear_indices(sh),1:num_levels(sh)-1)) do lev
    qdegree = qdegrees[lev]
    ProlongationOperator(lev,sh,qdegree;kwargs...)
  end
end

function setup_restriction_operators(sh::FESpaceHierarchy,qdegree::Integer;kwargs...)
  qdegrees = Fill(qdegree,num_levels(sh))
  return setup_restriction_operators(sh,qdegrees;kwargs...)
end

function setup_restriction_operators(sh::FESpaceHierarchy,qdegrees::AbstractArray{<:Integer};kwargs...)
  @check length(qdegrees) == num_levels(sh)
  map(view(linear_indices(sh),1:num_levels(sh)-1)) do lev
    qdegree = qdegrees[lev]
    RestrictionOperator(lev,sh,qdegree;kwargs...)
  end
end

function update_transfer_operator!(
  op::DistributedGridTransferOperator,x::AbstractVector
)
  nothing
end

### Applying the operators:

# A) Prolongation, without redistribution
function LinearAlgebra.mul!(y::AbstractVector,A::DistributedGridTransferOperator{Val{:prolongation},Val{false}},x::AbstractVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, dv_h, UH, fv_H, dv_H, matrices = cache_refine

  copy!(fv_H,x) # Matrix layout -> FE layout
  _interpolate!(fv_h,matrices,fv_H,dv_H,Uh,UH)
  copy!(y,fv_h) # FE layout -> Matrix layout

  return y
end

# B.1) Restriction, without redistribution, by interpolation
function LinearAlgebra.mul!(y::AbstractVector,A::DistributedGridTransferOperator{Val{:restriction},Val{false},Val{:interpolation}},x::AbstractVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, dv_h, UH, fv_H, dv_H = cache_refine

  copy!(fv_h,x) # Matrix layout -> FE layout
  uh = FEFunction(Uh,fv_h,dv_h)
  uH = interpolate!(uh,fv_H,UH)
  copy!(y,fv_H) # FE layout -> Matrix layout

  return y
end

# B.2) Restriction, without redistribution, by projection
function LinearAlgebra.mul!(y::AbstractVector,A::DistributedGridTransferOperator{Val{:restriction},Val{false},Val{:projection}},x::AbstractVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, dv_h, VH, AH_ns, lH, xH, bH, bH0, assem = cache_refine

  copy!(fv_h,x) # Matrix layout -> FE layout
  uh = FEFunction(Uh,fv_h,dv_h)
  v  = get_fe_basis(VH)
  vec_data = collect_cell_vector(VH,lH(v,uh))
  assemble_vector!(bH,assem,vec_data) # Matrix layout
  bH .+= bH0
  solve!(xH,AH_ns,bH)
  copy!(y,xH)
  
  return y
end

# B.3) Restriction, without redistribution, by dof selection (only nodal dofs)
function LinearAlgebra.mul!(y::AbstractVector,A::DistributedGridTransferOperator{Val{:restriction},Val{false},Val{:dof_mask}},x::AbstractVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, dv_h, UH, fv_H, dv_H = cache_refine

  copy!(fv_h,x) # Matrix layout -> FE layout
  consistent!(fv_h) |> fetch
  restrict_dofs!(fv_H,fv_h,dv_h,Uh,UH,get_adaptivity_glue(model_h))
  copy!(y,fv_H) # FE layout -> Matrix layout

  return y
end

# C) Prolongation, with redistribution
function LinearAlgebra.mul!(y::PVector,A::DistributedGridTransferOperator{Val{:prolongation},Val{true}},x::Union{PVector,Nothing})
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, dv_h, UH, fv_H, dv_H, matrices = cache_refine
  fv_h_red, op_redist, cache_exchange = cache_redist

  # 1 - Interpolate in coarse partition
  if !isa(x,Nothing)
    copy!(fv_H,x) # Matrix layout -> FE layout
    _interpolate!(fv_h,matrices,fv_H,dv_H,Uh,UH)
  end

  # 2 - Redistribute from coarse partition to fine partition
  redistribute!(fv_h_red,op_redist,fv_h,cache_exchange)
  copy!(y,fv_h_red) # FE layout -> Matrix layout

  return y
end

# D.1) Restriction, with redistribution, by interpolation
function LinearAlgebra.mul!(y::Union{PVector,Nothing},A::DistributedGridTransferOperator{Val{:restriction},Val{true},Val{:interpolation}},x::PVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, dv_h, UH, fv_H, dv_H = cache_refine
  fv_h_red, op_redist, cache_exchange = cache_redist

  # 1 - Redistribute from fine partition to coarse partition
  copy!(fv_h_red,x)
  consistent!(fv_h_red) |> fetch
  redistribute!(fv_h,op_redist,fv_h_red,cache_exchange)

  # 2 - Interpolate in coarse partition
  if !isa(y,Nothing)
    uh = FEFunction(Uh,fv_h,dv_h)
    uH = interpolate!(uh,fv_H,UH)
    copy!(y,fv_H) # FE layout -> Matrix layout
  end

  return y
end

# D.2) Restriction, with redistribution, by projection
function LinearAlgebra.mul!(y::Union{PVector,Nothing},A::DistributedGridTransferOperator{Val{:restriction},Val{true},Val{:projection}},x::PVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, dv_h, VH, AH_ns, lH, xH, bH, bH0, assem = cache_refine
  fv_h_red, op_redist, cache_exchange = cache_redist

  # 1 - Redistribute from fine partition to coarse partition
  copy!(fv_h_red,x)
  consistent!(fv_h_red) |> fetch
  redistribute!(fv_h,op_redist,fv_h_red,cache_exchange)

  # 2 - Solve f2c projection coarse partition
  if !isa(y,Nothing)
    consistent!(fv_h) |> fetch
    uh = FEFunction(Uh,fv_h,dv_h)
    v  = get_fe_basis(VH)
    vec_data = collect_cell_vector(VH,lH(v,uh))
    copy!(bH,bH0)
    assemble_vector_add!(bH,assem,vec_data) # Matrix layout
    solve!(xH,AH_ns,bH)
    copy!(y,xH)
  end

  return y
end

# D.3) Restriction, with redistribution, by dof selection (only nodal dofs)
function LinearAlgebra.mul!(y::Union{PVector,Nothing},A::DistributedGridTransferOperator{Val{:restriction},Val{true},Val{:dof_mask}},x::PVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, dv_h, UH, fv_H, dv_H = cache_refine
  fv_h_red, op_redist, cache_exchange = cache_redist

  # 1 - Redistribute from fine partition to coarse partition
  copy!(fv_h_red,x)
  consistent!(fv_h_red) |> fetch
  redistribute!(fv_h,op_redist,fv_h_red,cache_exchange)

  # 2 - Interpolate in coarse partition
  if !isa(y,Nothing)
    consistent!(fv_h) |> fetch
    restrict_dofs!(fv_H,fv_h,dv_h,Uh,UH,get_adaptivity_glue(model_h))
    copy!(y,fv_H) # FE layout -> Matrix layout
  end

  return y 
end

###############################################################

# E.1) Restriction, without redistribution, by the transposed interpolation
function LinearAlgebra.mul!(y::AbstractVector,A::DistributedGridTransferOperator{Val{:restriction},Val{false},Val{:transpose}},x::AbstractVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, UH, fv_H, transposes = cache_refine
  return _restrict_with_transposes!(y,fv_H,transposes,x)
end

# E.2) Restriction, with redistribution, by the transposed interpolation
function LinearAlgebra.mul!(y::Union{PVector,Nothing},A::DistributedGridTransferOperator{Val{:restriction},Val{true},Val{:transpose}},x::PVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, fv_h, UH, fv_H, transposes = cache_refine
  fv_h_red, op_redist, cache_exchange = cache_redist

  # 1 - Redistribute from fine partition to coarse partition
  copy!(fv_h_red,x)
  consistent!(fv_h_red) |> fetch
  redistribute!(fv_h,op_redist,fv_h_red,cache_exchange)

  # 2 - Restrict in coarse partition
  if !isa(y,Nothing)
    _restrict_with_transposes!(y,fv_H,transposes,fv_h)
  end

  return y
end

###############################################################

function LinearAlgebra.mul!(y::AbstractVector,A::DistributedGridTransferOperator{Val{:restriction},Val{false},Val{:dual_projection}},x::AbstractVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, VH, Mh_ns, rh, uh, assem, dΩhH = cache_refine
  fv_h = get_free_dof_values(uh)

  solve!(rh,Mh_ns,x)
  copy!(fv_h,rh)
  v = get_fe_basis(VH)
  assemble_vector!(y,assem,collect_cell_vector(VH,∫(v⋅uh)*dΩhH))
  
  return y
end

function LinearAlgebra.mul!(y::PVector,A::DistributedGridTransferOperator{Val{:restriction},Val{false},Val{:dual_projection}},x::PVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, VH, Mh_ns, rh, uh, assem, dΩhH = cache_refine
  fv_h = get_free_dof_values(uh)

  solve!(rh,Mh_ns,x)
  copy!(fv_h,rh)
  consistent!(fv_h) |> fetch
  v = get_fe_basis(VH)
  assemble_vector!(y,assem,collect_cell_vector(VH,∫(v⋅uh)*dΩhH))
  
  return y
end

function LinearAlgebra.mul!(y::Union{PVector,Nothing},A::DistributedGridTransferOperator{Val{:restriction},Val{true},Val{:dual_projection}},x::PVector)
  cache_refine, cache_redist = A.cache
  model_h, Uh, VH, Mh_ns, rh, uh, assem, dΩhH = cache_refine
  fv_h_red, op_redist, cache_exchange = cache_redist
  fv_h = isa(uh,Nothing) ? nothing : get_free_dof_values(uh)

  # 1 - Redistribute from fine partition to coarse partition
  copy!(fv_h_red,x)
  consistent!(fv_h_red) |> fetch
  redistribute!(fv_h,op_redist,fv_h_red,cache_exchange)

  # 2 - Solve f2c projection coarse partition
  if !isa(y,Nothing)
    solve!(rh,Mh_ns,fv_h)
    copy!(fv_h,rh)
    consistent!(fv_h) |> fetch
    v = get_fe_basis(VH)
    assemble_vector!(y,assem,collect_cell_vector(VH,∫(v⋅uh)*dΩhH))
  end

  return y
end
