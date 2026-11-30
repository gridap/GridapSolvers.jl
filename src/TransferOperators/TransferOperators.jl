module TransferOperators

using LinearAlgebra, SparseArrays
using Gridap
using Gridap.Arrays, Gridap.Fields, Gridap.Geometry, Gridap.CellData, Gridap.FESpaces
using Gridap.ReferenceFEs, Gridap.Adaptivity

export patch_projection, patch_weights
export averaged_local_operator_contributions, averaged_local_operator
export move_space

include("AveragedLocalOperators.jl")

end # module
