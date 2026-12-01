"""
    is_own_first(ids)

Whether the local ids of `ids` are the own ids first, then the ghost ids (i.e. the index
partition is not locally permuted). True on all parts for a `PRange`.
"""
is_own_first(ids::AbstractLocalIndices) = own_to_local(ids) == 1:own_length(ids)
is_own_first(ids::PRange) = reduce(&, map(is_own_first, partition(ids)); init = true)

"""
    check_local_layout(A::PSparseMatrix; own_first_rows = false, own_first_cols = false)

Solvers that work directly on the local matrices of `A` (block-Jacobi, Gauss-Seidel) support
CSC/CSR local matrices only, and some need own-first (un-permuted) rows and/or cols.
GridapDistributed's `Assembled()` and `LocallyAssembled()` matrices satisfy all of these.
"""
function check_local_layout(A::PSparseMatrix; own_first_rows = false, own_first_cols = false)
  @notimplementedif !(eltype(partition(A)) <: Union{SparseMatrixCSC,SparseMatrixCSR}) """
    Only CSC/CSR local matrices are supported, got $(eltype(partition(A))).
    For PartitionedArrays.psparse, use split_format = false.
    """
  @notimplementedif own_first_rows && !is_own_first(axes(A, 1)) """
    Only matrices with own-first (un-permuted) row partitions are supported.
    """
  @notimplementedif own_first_cols && !is_own_first(axes(A, 2)) """
    Only matrices with own-first (un-permuted) column partitions are supported
    (e.g. not GridapDistributed's SubAssembled() matrices).
    """
end
