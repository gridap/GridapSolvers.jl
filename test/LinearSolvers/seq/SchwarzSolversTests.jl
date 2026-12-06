module SchwarzSolversTestsSeq
using PartitionedArrays
include("../SchwarzSolversTests.jl")

with_debug() do distribute
  SchwarzSolversTests.main_restrict(distribute,(1,1))
  SchwarzSolversTests.main_restrict(distribute,(2,2))
  SchwarzSolversTests.main_restrict(distribute,(3,1))
  SchwarzSolversTests.main_basic(distribute,(1,1))
  SchwarzSolversTests.main_basic(distribute,(2,2))
  SchwarzSolversTests.main_basic(distribute,(3,1))
end

end
