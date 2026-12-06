
# TODO: 
# - Implement the multiplicative case
# - Add support for weights/averaging when aggregating the additive case?

"""
    SchwarzLinearSolver(local_solver; type=:additive)

  Schwarz preconditioner with one subdomain per part, for a `PSparseMatrix` with sub-assembled
  local matrices. Each local matrix is solved with `local_solver` (one for all parts, or one per
  part), and the local solutions are summed on the shared rows.

  For assembled matrices, use [`AdditiveSchwarzSolver`](@ref).
"""
struct SchwarzLinearSolver{T,S,A} <: Algebra.LinearSolver
  local_solvers::A
  function SchwarzLinearSolver(
    solver::Union{S,AbstractVector{<:S}};
    type = :additive
  ) where S <: Algebra.LinearSolver
    @check type in (:additive,:multiplicative)
    @notimplementedif type == :multiplicative # TODO
    A = typeof(solver)
    new{type,S,A}(solver)
  end
end

struct SchwarzSymbolicSetup{T,S,A,B} <: Algebra.SymbolicSetup
  solver::SchwarzLinearSolver{T,S,A}
  local_ss::B
end

function Algebra.symbolic_setup(s::SchwarzLinearSolver,mat::AbstractMatrix)
  # TODO: This is where we should compute the comm coloring for the multiplicative case
  expand(s) = map(m -> s,partition(mat))
  expand(s::AbstractVector) = s

  local_solvers = expand(s.local_solvers)
  local_ss = map(symbolic_setup,local_solvers,partition(mat))
  return SchwarzSymbolicSetup(s,local_ss)
end

struct SchwarzNumericalSetup{T,S,A,B} <: Algebra.NumericalSetup
  solver::SchwarzLinearSolver{T,S,A}
  local_ns::B
end

function Algebra.numerical_setup(ss::SchwarzSymbolicSetup,mat::PSparseMatrix)
  local_ns = map(numerical_setup,ss.local_ss,partition(mat))
  return SchwarzNumericalSetup(ss.solver,local_ns)
end

function Algebra.solve!(x::PVector,ns::SchwarzNumericalSetup{:additive},b::PVector)
  map(solve!,partition(x),ns.local_ns,partition(b))
  assemble!(x) |> wait
  consistent!(x) |> wait
  return x
end


# Additive Schwarz with overlapping subdomains

"""
    AdditiveSchwarzSolver(subdomains; overlap=1, type=:restrict, local_solver=LUSolver())

  Additive Schwarz preconditioner for `PSparseMatrix`.

  `subdomains` holds, for each part, a list of subdomains given as global ids of owned rows. They
  must cover each owned row exactly once. Each subdomain is extended by `overlap` layers of the
  matrix graph, including rows owned by other parts, and solved with `local_solver`.

  `type` selects how the local solutions are combined:

   - `:restrict`: restricted additive Schwarz. Each local solution is kept only on the rows of its
     subdomain without the overlap. Not symmetric for `overlap > 0`.
   - `:basic`: all rows of each local solution are added. Symmetric for symmetric matrices and
     local solvers, so it can be used with `CGSolver`.

  With `overlap=0`, both types are block Jacobi.

  The local matrices of `A` must be `SparseMatrixCSC`. The subdomain matrices are passed to
  `local_solver` as `SparseMatrixCSC{Float64,Int32}`.
"""
struct AdditiveSchwarzSolver{T,A,B} <: Algebra.LinearSolver
  subdomains   :: A
  overlap      :: Int
  local_solver :: B
  function AdditiveSchwarzSolver(subdomains;overlap::Integer=1,type::Symbol=:restrict,local_solver=LUSolver())
    @check overlap >= 0 "The overlap must be non-negative"
    @check type in (:restrict,:basic) "The type must be :restrict or :basic"
    A, B = typeof(subdomains), typeof(local_solver)
    new{type,A,B}(subdomains,overlap,local_solver)
  end
end

# Index maps of the subdomains of one part. Positive ids are local (owned entries of `b`, nonzeros
# of the local matrix), negative ids are positions in the data received from other parts.
struct SchwarzPattern
  row_ids                :: Vector{Vector{Int32}}     # rhs entry of each subdomain row
  nonoverlapping_lengths :: Vector{Int}               # rows without the overlap, the first of `row_ids[s]`
  colptr                 :: Vector{Vector{Int32}}     # CSC pattern of each subdomain matrix
  rowval                 :: Vector{Vector{Int32}}
  value_ids              :: Vector{Vector{Int32}}     # value of each subdomain nonzero
  interior               :: UnitRange{Int}            # subdomains with owned rows only
  boundary               :: UnitRange{Int}            # subdomains with received rows
  snd_value_ids          :: JaggedArray{Int32,Int32}  # nonzeros sent to each requesting part
  snd_row_ids            :: JaggedArray{Int32,Int32}  # owned rows sent to each requesting part
  rcv_value_ptrs         :: Vector{Int32}
  rcv_row_ptrs           :: Vector{Int32}
end

struct AdditiveSchwarzSymbolicSetup{A,B,C,D} <: Algebra.SymbolicSetup
  solver   :: A
  patterns :: B
  graph    :: C  # owners -> requesting parts
  ranges   :: D
end

# Transpose of `a`, with the position of each entry in `nonzeros(a)` as values (row-wise access)
function _schwarz_transpose(a::SparseMatrixCSC)
  sparse(transpose(SparseMatrixCSC(size(a)...,a.colptr,a.rowval,collect(Int32(1):Int32(nnz(a))))))
end

# Local indices of the rows reached by the subdomains of one part: the columns of the local
# matrix, then the rows beyond the ghost layer (only for `overlap > 1`).
struct SchwarzLocalIndices{A}
  local_to_global        :: Vector{Int}
  local_to_owner         :: Vector{Int32}
  local_to_row           :: Vector{Int32}    # local row if owned, else 0
  column_global_to_local :: A
  extra_global_to_local  :: Dict{Int,Int32}  # rows beyond the ghost layer
end

function SchwarzLocalIndices(rows,cols)
  own, lrow = global_to_own(rows), global_to_local(rows)
  gids = collect(Int,local_to_global(cols))
  rowids = Int32[iszero(own[g]) ? 0 : lrow[g] for g in gids]
  SchwarzLocalIndices(gids,collect(Int32,local_to_owner(cols)),rowids,global_to_local(cols),Dict{Int,Int32}())
end

# Local index of global id `g`, or 0
function _schwarz_global_to_local(r::SchwarzLocalIndices,g)
  i = r.column_global_to_local[g]
  return iszero(i) ? get(r.extra_global_to_local,g,Int32(0)) : Int32(i)
end

# Local index of global id `g`, added if missing
function _schwarz_add_global!(r::SchwarzLocalIndices,g,owner)
  i = _schwarz_global_to_local(r,g)
  if iszero(i)
    push!(r.local_to_global,g); push!(r.local_to_owner,owner); push!(r.local_to_row,0)
    i = r.extra_global_to_local[g] = Int32(length(r.local_to_global))
  end
  return i
end

# Extends `marker` to the new local indices
function _schwarz_grow_marker!(marker,r::SchwarzLocalIndices)
  append!(marker,zeros(Int,length(r.local_to_global)-length(marker)))
end

# Fetches the column ids and column owners of the `requested` rows from the parts that own them.
# Returns the exchange graph from owners to requesting parts, the requested rows by owner, the
# replies, and the rows requested from this part by each requesting part.
function _schwarz_request_rows(At,row_partition,col_partition,requested,reached)
  snd_ids, snd_rows = map(requested,reached) do requested, reached
    by_owner = Dict{Int32,Vector{Int}}()
    for c in requested
      push!(get!(by_owner,reached.local_to_owner[c],Int[]),reached.local_to_global[c])
    end
    ids = sort!(collect(keys(by_owner)))
    ids, JaggedArray([by_owner[o] for o in ids])
  end |> tuple_of_arrays
  graph = ExchangeGraph(snd_ids)
  rcv_rows = PartitionedArrays.exchange_fetch(snd_rows,graph)
  replies = map(At,row_partition,col_partition,rcv_rows) do At, rows, cols, rows_to_send
    lrow, gcol, cowner = global_to_local(rows), local_to_global(cols), local_to_owner(cols)
    function reply(gids)
      r = Int[]
      for g in gids
        ks = nzrange(At,lrow[g])
        push!(r,length(ks))
        append!(r,(gcol[At.rowval[k]] for k in ks))
        append!(r,(cowner[At.rowval[k]] for k in ks))
      end
      return r
    end
    JaggedArray(Vector{Int}[reply(gids) for gids in rows_to_send])
  end
  graph = reverse(graph)
  rcv_replies = PartitionedArrays.exchange_fetch(replies,graph)
  return graph, snd_rows, rcv_replies, rcv_rows
end

# The nonzeros of the local matrix and the owned ids of the rows requested by each requesting part
function _schwarz_send_ids(At,rows,rows_to_send)
  lrow, own = global_to_local(rows), global_to_own(rows)
  value_ids = JaggedArray(Vector{Int32}[Int32[At.nzval[k] for g in gids for k in nzrange(At,lrow[g])] for gids in rows_to_send])
  row_ids = JaggedArray(Vector{Int32}[Int32[own[g] for g in gids] for gids in rows_to_send])
  return value_ids, row_ids
end

# Calls `f(row, columns, column_owners)` for each row of `gids`, from the `reply` of their owner
function _schwarz_foreach_reply(f,gids,reply)
  p = 0
  for g in gids
    n = reply[p+1]
    f(g,view(reply,p+2:p+1+n),view(reply,p+2+n:p+1+2n))
    p += 1 + 2n
  end
end

function Algebra.symbolic_setup(s::AdditiveSchwarzSolver,A::PSparseMatrix)
  row_partition, col_partition = partition(axes(A,1)), partition(axes(A,2))
  At = map(_schwarz_transpose,partition(A))
  map(row_partition,s.subdomains) do rows, subdomains
    own, covered = global_to_own(rows), zeros(Int,own_length(rows))
    for sub in subdomains, g in sub
      @check !iszero(own[g]) "Subdomains can only contain rows owned by their part"
      covered[own[g]] += 1
    end
    @check all(isone,covered) "The subdomains must cover each owned row exactly once"
  end

  # Extend the subdomains layer by layer (breadth-first search on the matrix graph). The columns
  # of rows owned by other parts are requested from their owners.
  reached   = map(SchwarzLocalIndices,row_partition,col_partition)
  members   = map(s.subdomains,reached) do subdomains, r  # rows of each subdomain, overlap last
    [Int32[r.column_global_to_local[g] for g in sub] for sub in subdomains]
  end
  frontiers = map(m -> map(copy,m),members)                       # rows added in the last layer
  markers   = map(r -> zeros(Int,length(r.local_to_global)),reached)
  columns   = map(_ -> Dict{Int32,Vector{Int32}}(),row_partition)  # columns of the requested rows
  for layer in 1:s.overlap
    if layer > 1
      requested = map(frontiers,columns,reached) do frontiers, columns, r
        unique!(sort!([i for frontier in frontiers for i in frontier if iszero(r.local_to_row[i]) && !haskey(columns,i)]))
      end
      _, requested_rows, replies, _ = _schwarz_request_rows(At,row_partition,col_partition,requested,reached)
      map(requested_rows,replies,columns,reached) do requested_rows, replies, columns, r
        for (gids, reply) in zip(requested_rows,replies)
          _schwarz_foreach_reply(gids,reply) do g, gcols, owners
            columns[_schwarz_global_to_local(r,g)] = Int32[_schwarz_add_global!(r,c,o) for (c,o) in zip(gcols,owners)]
          end
        end
      end
    end
    map(At,members,frontiers,columns,reached,markers) do At, members, frontiers, columns, r, marker
      _schwarz_grow_marker!(marker,r)
      for (k, (member, frontier)) in enumerate(zip(members,frontiers))
        mark = (layer-1)*length(members) + k
        foreach(i -> (marker[i] = mark),member)
        next = Int32[]
        visit(i) = marker[i] == mark || (marker[i] = mark; push!(member,i); push!(next,i))
        for i in frontier
          if iszero(r.local_to_row[i])
            foreach(visit,columns[i])
          else
            foreach(p -> visit(At.rowval[p]),nzrange(At,r.local_to_row[i]))
          end
        end
        frontiers[k] = next
      end
    end
  end

  # Request all overlap rows owned by other parts, which sets up the exchange of values and rhs
  requested = map(members,reached) do members, r
    unique!(sort!([i for member in members for i in member if iszero(r.local_to_row[i])];by=i->r.local_to_global[i]))
  end
  graph, requested_rows, replies, rows_to_send = _schwarz_request_rows(At,row_partition,col_partition,requested,reached)
  snd_value_ids, snd_row_ids = map(_schwarz_send_ids,At,row_partition,rows_to_send) |> tuple_of_arrays
  patterns = map(At,row_partition,s.subdomains,members,requested_rows,replies,snd_value_ids,snd_row_ids,reached,markers) do At, rows,
      subdomains, members, requested_rows, replies, snd_value_ids, snd_row_ids, r, marker
    local_to_own_row = local_to_own(rows)

    # Received rows: local ids of the columns (0 if none), offset of the values, row position
    received = Dict{Int32,Tuple{Vector{Int32},Int,Int}}()
    rcv_value_ptrs, rcv_row_ptrs = Int32[1], Int32[1]
    nvalues, nrows = 0, 0
    for (gids, reply) in zip(requested_rows,replies)
      _schwarz_foreach_reply(gids,reply) do g, gcols, _
        nrows += 1
        received[_schwarz_global_to_local(r,g)] = (Int32[_schwarz_global_to_local(r,c) for c in gcols],nvalues,nrows)
        nvalues += length(gcols)
      end
      push!(rcv_value_ptrs,nvalues+1); push!(rcv_row_ptrs,nrows+1)
    end

    # Subdomain patterns: built in CSR with the value ids as values, then transposed to CSC
    _schwarz_grow_marker!(marker,r)
    subdomain_index = zeros(Int32,length(r.local_to_global))
    rowptr, colval, nzval = Int32[1], Int32[], Int32[]
    row_ids, colptr, rowval, value_ids = Vector{Int32}[], Vector{Int32}[], Vector{Int32}[], Vector{Int32}[]
    for (k, member) in enumerate(members)
      mark = s.overlap*length(members) + k
      for (n, i) in enumerate(member)
        marker[i], subdomain_index[i] = mark, n
      end
      resize!(rowptr,1); empty!(colval); empty!(nzval)
      ids = similar(member)
      for (n, i) in enumerate(member)
        if iszero(r.local_to_row[i])
          cols, before, position = received[i]
          ids[n] = -position
          for (p, j) in enumerate(cols)
            !iszero(j) && marker[j] == mark && (push!(colval,subdomain_index[j]); push!(nzval,-(before+p)))
          end
        else
          ids[n] = local_to_own_row[r.local_to_row[i]]
          for p in nzrange(At,r.local_to_row[i])
            j = At.rowval[p]
            marker[j] == mark && (push!(colval,subdomain_index[j]); push!(nzval,At.nzval[p]))
          end
        end
        push!(rowptr,length(colval)+1)
      end
      m = length(member)
      M = sparse(transpose(SparseMatrixCSC(m,m,rowptr,colval,nzval)))
      push!(row_ids,ids)
      push!(colptr,M.colptr); push!(rowval,M.rowval); push!(value_ids,M.nzval)
    end
    isinterior = map(ids -> all(>(0),ids),row_ids)
    order, ninterior = [findall(isinterior); findall(!,isinterior)], count(isinterior)
    SchwarzPattern(row_ids[order],map(length,subdomains)[order],colptr[order],rowval[order],value_ids[order],
      1:ninterior,ninterior+1:length(order),snd_value_ids,snd_row_ids,rcv_value_ptrs,rcv_row_ptrs)
  end
  return AdditiveSchwarzSymbolicSetup(s,patterns,graph,(axes(A,1),axes(A,2)))
end

struct AdditiveSchwarzNumericalSetup{A,B,C,D} <: Algebra.NumericalSetup
  symbolic   :: A
  setups     :: B
  snd_values :: C
  rcv_values :: C
  snd_rhs    :: C
  rcv_rhs    :: C
  snd_sol    :: C
  rcv_sol    :: C
  rhs        :: D
  sol        :: D
end

# Starts sending the values of the rows requested by other parts. Returns the exchange task.
function _schwarz_exchange_values!(snd,rcv,ss::AdditiveSchwarzSymbolicSetup,A::PSparseMatrix)
  map(snd,partition(A),ss.patterns) do snd, a, p
    stored = nonzeros(a)
    for (k,i) in enumerate(p.snd_value_ids.data)
      snd.data[k] = stored[i]
    end
  end
  return PartitionedArrays.exchange!(rcv,snd,ss.graph)
end

# Matrix of subdomain `s`
function _schwarz_matrix(p::SchwarzPattern,s,nzval,rcv_values)
  n = length(p.row_ids[s])
  values = [(i > 0) ? nzval[i] : rcv_values[-i] for i in p.value_ids[s]]
  return SparseMatrixCSC(n,n,p.colptr[s],p.rowval[s],values)
end

function Algebra.numerical_setup(ss::AdditiveSchwarzSymbolicSetup,A::PSparseMatrix)
  snd_buffers(ids)  = map(p -> JaggedArray(zeros(length(ids(p).data)),ids(p).ptrs),ss.patterns)
  rcv_buffers(ptrs) = map(p -> JaggedArray(zeros(ptrs(p)[end]-1),ptrs(p)),ss.patterns)
  snd_values, rcv_values = snd_buffers(p -> p.snd_value_ids), rcv_buffers(p -> p.rcv_value_ptrs)
  snd_rhs, rcv_rhs = snd_buffers(p -> p.snd_row_ids), rcv_buffers(p -> p.rcv_row_ptrs)
  snd_sol, rcv_sol = rcv_buffers(p -> p.rcv_row_ptrs), snd_buffers(p -> p.snd_row_ids)  # reversed exchange

  # Set up the interior subdomains while the overlap values are received
  received = _schwarz_exchange_values!(snd_values,rcv_values,ss,A)
  local_solver = ss.solver.local_solver
  function local_setup(p,s,a,rcv)
    m = _schwarz_matrix(p,s,nonzeros(a),rcv.data)
    numerical_setup(symbolic_setup(local_solver,m),m)
  end
  setups = map(partition(A),ss.patterns,rcv_values) do a, p, rcv
    [local_setup(p,s,a,rcv) for s in p.interior]
  end
  wait(received)
  map(setups,partition(A),ss.patterns,rcv_values) do setups, a, p, rcv
    append!(setups,(local_setup(p,s,a,rcv) for s in p.boundary))
  end
  rhs = map(p -> zeros(maximum(length,p.row_ids;init=0)),ss.patterns)
  sol = map(copy,rhs)
  return AdditiveSchwarzNumericalSetup(ss,setups,snd_values,rcv_values,snd_rhs,rcv_rhs,snd_sol,rcv_sol,rhs,sol)
end

function Algebra.numerical_setup!(ns::AdditiveSchwarzNumericalSetup,A::PSparseMatrix)
  ss = ns.symbolic
  received = _schwarz_exchange_values!(ns.snd_values,ns.rcv_values,ss,A)
  setup!(subdomains) = map(ns.setups,partition(A),ss.patterns,ns.rcv_values) do setups, a, p, rcv
    for s in subdomains(p)
      numerical_setup!(setups[s],_schwarz_matrix(p,s,nonzeros(a),rcv.data))
    end
  end
  setup!(p -> p.interior)
  wait(received)
  setup!(p -> p.boundary)
  return ns
end

# Prolongation of the local solution `z` of subdomain `s` into the owned values `xo`. `:restrict`
# keeps the rows without the overlap, `:basic` adds all rows, the ones owned by other parts into
# `snd_sol`.
function _schwarz_prolongate!(::AdditiveSchwarzSolver{:restrict},xo,snd_sol,p::SchwarzPattern,s,z)
  ids = p.row_ids[s]
  for i in 1:p.nonoverlapping_lengths[s]
    xo[ids[i]] = z[i]
  end
end

function _schwarz_prolongate!(::AdditiveSchwarzSolver{:basic},xo,snd_sol,p::SchwarzPattern,s,z)
  for (i,k) in enumerate(p.row_ids[s])
    if k > 0
      xo[k] += z[i]
    else
      snd_sol[-k] += z[i]
    end
  end
end

# `:basic` adds into `x` and `snd_sol`, so they are zeroed first
_schwarz_initialize!(::AdditiveSchwarzSolver{:restrict},x,ns) = x

function _schwarz_initialize!(::AdditiveSchwarzSolver{:basic},x,ns::AdditiveSchwarzNumericalSetup)
  map(xo -> fill!(xo,zero(eltype(xo))),own_values(x))
  map(snd -> fill!(snd.data,zero(eltype(snd.data))),ns.snd_sol)
  return x
end

# `:basic` sends the solution of the overlap rows back to their owners
_schwarz_add_remote_solutions!(::AdditiveSchwarzSolver{:restrict},x,ns) = x

function _schwarz_add_remote_solutions!(::AdditiveSchwarzSolver{:basic},x,ns::AdditiveSchwarzNumericalSetup)
  wait(PartitionedArrays.exchange!(ns.rcv_sol,ns.snd_sol,reverse(ns.symbolic.graph)))
  map(own_values(x),ns.rcv_sol,ns.symbolic.patterns) do xo, rcv, p
    for (k,i) in enumerate(p.snd_row_ids.data)
      xo[i] += rcv.data[k]
    end
  end
  return x
end

function Algebra.solve!(x::PVector,ns::AdditiveSchwarzNumericalSetup,b::PVector)
  ss = ns.symbolic
  solver = ss.solver
  rows, cols = ss.ranges
  @boundscheck @assert PartitionedArrays.matching_own_indices(axes(b,1),rows)
  @boundscheck @assert PartitionedArrays.matching_own_indices(axes(x,1),cols)

  # Solve the interior subdomains while the overlap rhs is received
  map(ns.snd_rhs,own_values(b),ss.patterns) do snd, bo, p
    for (k,i) in enumerate(p.snd_row_ids.data)
      snd.data[k] = bo[i]
    end
  end
  received = PartitionedArrays.exchange!(ns.rcv_rhs,ns.snd_rhs,ss.graph)
  _schwarz_initialize!(solver,x,ns)
  apply!(subdomains) = map(own_values(x),own_values(b),ss.patterns,ns.setups,ns.rhs,ns.sol,ns.rcv_rhs,ns.snd_sol) do xo, bo, p, setups, rhs, sol, rcv_rhs, snd_sol
    for s in subdomains(p)
      n = length(p.row_ids[s])
      r, z = view(rhs,1:n), view(sol,1:n)
      for (i,k) in enumerate(p.row_ids[s])
        r[i] = (k > 0) ? bo[k] : rcv_rhs.data[-k]
      end
      solve!(z,setups[s],r)
      _schwarz_prolongate!(solver,xo,snd_sol.data,p,s,z)
    end
  end
  apply!(p -> p.interior)
  wait(received)
  apply!(p -> p.boundary)
  return _schwarz_add_remote_solutions!(solver,x,ns)
end
