using Test

@testset "LinearSolvers" begin

  include("KrylovTests.jl")
  include("IterativeSolversExtTests.jl")
  include("SmoothersTests.jl")
  include("CondensedBlockJacobiTests.jl")
  include("GMGTests.jl")
  include("RichardsonLinearTests.jl")
  include("SchwarzSolversTests.jl")
  include("PardisoExtTests.jl")

end
