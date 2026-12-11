# Runs the examples and writes, for each, its page of the documentation and a Jupyter notebook.
# From the root of the package:  julia --project=docs docs/literate.jl
using Literate

ENV["GKSwstype"] = "100"    # figures are written to files: no display needed

root     = joinpath(@__DIR__, "..")
examples = ["afrouzi_yang_2021", "mackowiak_wiederholt_2015", "mackowiak_wiederholt_2025"]

for name in examples
    source = joinpath(root, "examples", name, name * ".jl")
    Literate.markdown(source, joinpath(root, "docs", "src", "examples"); documenter = true, execute = true, codefence = "```julia" => "```")
    Literate.notebook(source, joinpath(root, "examples", name); documenter = true)
end
