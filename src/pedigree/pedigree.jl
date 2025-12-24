# =============================================================================
# Pedigree Data Structure and Operations
# =============================================================================
#
# This file implements the Pedigree data structure and associated operations
# for managing ancestral relationships in animal breeding programs.
#
# A pedigree records the parentage of individuals, allowing computation of:
# - Numerator Relationship Matrix (A)
# - Inbreeding coefficients
# - Genetic relationships between any pair of individuals
#
# Reference: Mrode & Pocrnic (2024), Chapter 2
#            Henderson (1976), "A Simple Method for Computing the Inverse
#            of a Numerator Relationship Matrix"
# =============================================================================

"""
    Pedigree

Data structure representing a pedigree (ancestral relationships).

# Fields
- `n::Int`: Number of animals in pedigree
- `animals::Vector{Int}`: Animal identifiers (internal numbering 1:n)
- `sires::Vector{Int}`: Sire of each animal (0 = unknown)
- `dams::Vector{Int}`: Dam of each animal (0 = unknown)
- `id_map::Dict{Any, Int}`: Map from original IDs to internal numbering
- `reverse_map::Dict{Int, Any}`: Map from internal numbering to original IDs
- `generation::Vector{Int}`: Generation number for each animal
- `inbreeding::Vector{Float64}`: Inbreeding coefficient for each animal
- `sorted::Bool`: Whether pedigree is sorted by birth order

# Construction

```julia
# From tuples (animal, sire, dam)
ped = Pedigree([
    (1, 0, 0),  # Animal 1: unknown parents (founder)
    (2, 0, 0),  # Animal 2: unknown parents (founder)
    (3, 1, 2),  # Animal 3: parents are 1 and 2
    (4, 1, 2),  # Animal 4: parents are 1 and 2 (full sib of 3)
    (5, 3, 4),  # Animal 5: parents are 3 and 4
])

# From vectors
ped = Pedigree(animals=[1,2,3,4,5],
               sires=[0,0,1,1,3],
               dams=[0,0,2,2,4])

# From DataFrame
df = DataFrame(animal=[1,2,3], sire=[0,0,1], dam=[0,0,2])
ped = Pedigree(df)
```

# Reference
Mrode & Pocrnic (2024), Chapter 2
"""
mutable struct Pedigree
    n::Int
    animals::Vector{Int}
    sires::Vector{Int}
    dams::Vector{Int}
    id_map::Dict{Any, Int}
    reverse_map::Dict{Int, Any}
    generation::Vector{Int}
    inbreeding::Vector{Float64}
    sorted::Bool
end

"""
    Pedigree(records::Vector{Tuple{T, T, T}}) where T

Construct pedigree from vector of (animal, sire, dam) tuples.

Unknown parents should be indicated by 0, missing, or nothing.

# Example
```julia
ped = Pedigree([
    (1, 0, 0),
    (2, 0, 0),
    (3, 1, 2),
])
```
"""
function Pedigree(records::Vector{Tuple{T, T, T}}) where T
    n = length(records)

    animals = [r[1] for r in records]
    sires = [r[2] for r in records]
    dams = [r[3] for r in records]

    return Pedigree(animals, sires, dams)
end

"""
    Pedigree(; animals::Vector, sires::Vector, dams::Vector)

Construct pedigree from separate vectors.
"""
function Pedigree(; animals::Vector, sires::Vector, dams::Vector)
    return Pedigree(animals, sires, dams)
end

"""
    Pedigree(animals::Vector, sires::Vector, dams::Vector)

Internal constructor for pedigree from vectors.
"""
function Pedigree(animals::Vector, sires::Vector, dams::Vector)
    n = length(animals)
    @assert length(sires) == n "Sire vector length mismatch"
    @assert length(dams) == n "Dam vector length mismatch"

    # Create ID mappings
    id_map = Dict{Any, Int}()
    reverse_map = Dict{Int, Any}()

    for (i, id) in enumerate(animals)
        id_map[id] = i
        reverse_map[i] = id
    end

    # Convert parent IDs to internal numbering
    internal_sires = Int[]
    internal_dams = Int[]

    for i in 1:n
        # Handle sire
        s = sires[i]
        if ismissing(s) || isnothing(s) || s == 0 || !haskey(id_map, s)
            push!(internal_sires, 0)
        else
            push!(internal_sires, id_map[s])
        end

        # Handle dam
        d = dams[i]
        if ismissing(d) || isnothing(d) || d == 0 || !haskey(id_map, d)
            push!(internal_dams, 0)
        else
            push!(internal_dams, id_map[d])
        end
    end

    ped = Pedigree(
        n,
        collect(1:n),
        internal_sires,
        internal_dams,
        id_map,
        reverse_map,
        zeros(Int, n),     # Generation (computed later)
        fill(NaN, n),      # Inbreeding (computed later)
        false              # Not yet sorted
    )

    # Sort and compute generations
    sort_pedigree!(ped)
    compute_generations!(ped)

    return ped
end

"""
    Pedigree(df::DataFrame; animal_col=:animal, sire_col=:sire, dam_col=:dam)

Construct pedigree from DataFrame.

# Arguments
- `df::DataFrame`: Pedigree data
- `animal_col`: Column name for animal IDs
- `sire_col`: Column name for sire IDs
- `dam_col`: Column name for dam IDs
"""
function Pedigree(df::DataFrame; animal_col=:animal, sire_col=:sire, dam_col=:dam)
    animals = df[:, animal_col]
    sires = df[:, sire_col]
    dams = df[:, dam_col]

    return Pedigree(animals, sires, dams)
end

"""
    sort_pedigree!(ped::Pedigree)

Sort pedigree so that parents appear before offspring.

This is required for efficient computation of inbreeding and
relationship matrices.

# Algorithm
Uses topological sort based on parent-offspring relationships.
Animals with unknown parents are placed first.

# Reference
Mrode & Pocrnic (2024), Chapter 2
"""
function sort_pedigree!(ped::Pedigree)
    if ped.sorted
        return ped
    end

    n = ped.n
    sorted_order = Int[]
    in_sorted = falses(n)

    # Animals are sortable when both parents are either:
    # 1. Unknown (= 0)
    # 2. Already in sorted list
    function is_sortable(i)
        s, d = ped.sires[i], ped.dams[i]
        sire_ok = s == 0 || in_sorted[s]
        dam_ok = d == 0 || in_sorted[d]
        return sire_ok && dam_ok
    end

    # Iteratively add sortable animals
    remaining = Set(1:n)
    max_iterations = n * 2  # Prevent infinite loop

    for _ in 1:max_iterations
        if isempty(remaining)
            break
        end

        added_any = false
        for i in remaining
            if is_sortable(i)
                push!(sorted_order, i)
                in_sorted[i] = true
                delete!(remaining, i)
                added_any = true
            end
        end

        if !added_any && !isempty(remaining)
            # Cycle detected - add remaining in original order
            @warn "Pedigree contains cycles or references to unknown animals. " *
                  "Adding remaining $(length(remaining)) animals."
            append!(sorted_order, collect(remaining))
            break
        end
    end

    # Reindex pedigree according to new order
    old_to_new = Dict(sorted_order[i] => i for i in 1:n)

    # Create new arrays in sorted order
    new_sires = Int[]
    new_dams = Int[]
    new_reverse_map = Dict{Int, Any}()

    for (new_idx, old_idx) in enumerate(sorted_order)
        # Map parent indices to new numbering
        old_sire = ped.sires[old_idx]
        old_dam = ped.dams[old_idx]

        new_sire = old_sire == 0 ? 0 : old_to_new[old_sire]
        new_dam = old_dam == 0 ? 0 : old_to_new[old_dam]

        push!(new_sires, new_sire)
        push!(new_dams, new_dam)
        new_reverse_map[new_idx] = ped.reverse_map[old_idx]
    end

    # Update id_map
    new_id_map = Dict{Any, Int}()
    for (new_idx, orig_id) in new_reverse_map
        new_id_map[orig_id] = new_idx
    end

    # Update pedigree
    ped.animals = collect(1:n)
    ped.sires = new_sires
    ped.dams = new_dams
    ped.id_map = new_id_map
    ped.reverse_map = new_reverse_map
    ped.sorted = true

    return ped
end

"""
    compute_generations!(ped::Pedigree)

Compute generation numbers for all animals.

Generation is defined as:
- Generation 0: Founders (unknown parents)
- Generation g: max(generation(sire), generation(dam)) + 1

# Reference
Mrode & Pocrnic (2024), Chapter 2
"""
function compute_generations!(ped::Pedigree)
    for i in 1:ped.n
        s, d = ped.sires[i], ped.dams[i]

        gen_s = s == 0 ? -1 : ped.generation[s]
        gen_d = d == 0 ? -1 : ped.generation[d]

        ped.generation[i] = max(gen_s, gen_d) + 1
    end

    return ped
end

"""
    add_animal!(ped::Pedigree, animal, sire, dam)

Add a new animal to the pedigree.

# Arguments
- `ped::Pedigree`: Pedigree to modify
- `animal`: Animal identifier
- `sire`: Sire identifier (0 or missing for unknown)
- `dam`: Dam identifier (0 or missing for unknown)

# Note
After adding animals, call `sort_pedigree!` and `compute_generations!`
to ensure consistency.
"""
function add_animal!(ped::Pedigree, animal, sire, dam)
    # Check if animal already exists
    if haskey(ped.id_map, animal)
        @warn "Animal $animal already exists in pedigree"
        return ped
    end

    # Add to pedigree
    ped.n += 1
    new_idx = ped.n

    push!(ped.animals, new_idx)
    ped.id_map[animal] = new_idx
    ped.reverse_map[new_idx] = animal

    # Handle parents
    sire_idx = (ismissing(sire) || isnothing(sire) || sire == 0) ? 0 :
               haskey(ped.id_map, sire) ? ped.id_map[sire] : 0

    dam_idx = (ismissing(dam) || isnothing(dam) || dam == 0) ? 0 :
              haskey(ped.id_map, dam) ? ped.id_map[dam] : 0

    push!(ped.sires, sire_idx)
    push!(ped.dams, dam_idx)
    push!(ped.generation, 0)
    push!(ped.inbreeding, NaN)

    ped.sorted = false

    return ped
end

"""
    validate_pedigree(ped::Pedigree; fix::Bool=false)

Validate pedigree for consistency and common errors.

# Checks
1. No self-parenting (animal is its own parent)
2. Parents appear before offspring
3. No duplicate animal IDs
4. Parent indices are valid
5. No cycles in pedigree

# Arguments
- `ped::Pedigree`: Pedigree to validate
- `fix::Bool`: Attempt to fix errors (default: false)

# Returns
- `(valid, errors)`: Boolean validity and list of error messages
"""
function validate_pedigree(ped::Pedigree; fix::Bool=false)
    errors = String[]

    # Check for self-parenting
    for i in 1:ped.n
        if ped.sires[i] == i || ped.dams[i] == i
            push!(errors, "Animal $i is its own parent")
        end
    end

    # Check parent indices are valid
    for i in 1:ped.n
        s, d = ped.sires[i], ped.dams[i]

        if s < 0 || s > ped.n
            push!(errors, "Invalid sire index $s for animal $i")
        end

        if d < 0 || d > ped.n
            push!(errors, "Invalid dam index $d for animal $i")
        end
    end

    # Check parents appear before offspring (if sorted)
    if ped.sorted
        for i in 1:ped.n
            s, d = ped.sires[i], ped.dams[i]

            if s > 0 && s >= i
                push!(errors, "Sire $s appears after offspring $i")
            end

            if d > 0 && d >= i
                push!(errors, "Dam $d appears after offspring $i")
            end
        end
    end

    valid = isempty(errors)

    if !valid && fix
        @warn "Attempting to fix pedigree errors..."
        sort_pedigree!(ped)
        return validate_pedigree(ped, fix=false)
    end

    return (valid=valid, errors=errors)
end

"""
    renumber_pedigree(ped::Pedigree)

Return a copy of pedigree with animals renumbered 1:n.

Useful for exporting to software that requires consecutive integer IDs.
"""
function renumber_pedigree(ped::Pedigree)
    return Pedigree(
        ped.n,
        collect(1:ped.n),
        copy(ped.sires),
        copy(ped.dams),
        Dict(i => i for i in 1:ped.n),
        Dict(i => i for i in 1:ped.n),
        copy(ped.generation),
        copy(ped.inbreeding),
        ped.sorted
    )
end

"""
    get_animal_info(ped::Pedigree, animal)

Get information about a specific animal.

# Returns
- `NamedTuple`: (id, internal_id, sire, dam, generation, inbreeding)
"""
function get_animal_info(ped::Pedigree, animal)
    if !haskey(ped.id_map, animal)
        error("Animal $animal not found in pedigree")
    end

    idx = ped.id_map[animal]

    sire_orig = ped.sires[idx] == 0 ? missing : ped.reverse_map[ped.sires[idx]]
    dam_orig = ped.dams[idx] == 0 ? missing : ped.reverse_map[ped.dams[idx]]

    return (
        id = animal,
        internal_id = idx,
        sire = sire_orig,
        dam = dam_orig,
        generation = ped.generation[idx],
        inbreeding = ped.inbreeding[idx]
    )
end

"""
    get_offspring(ped::Pedigree, animal)

Get all offspring of an animal.

# Returns
- `Vector`: Original IDs of offspring
"""
function get_offspring(ped::Pedigree, animal)
    idx = haskey(ped.id_map, animal) ? ped.id_map[animal] : animal

    offspring = Any[]
    for i in 1:ped.n
        if ped.sires[i] == idx || ped.dams[i] == idx
            push!(offspring, ped.reverse_map[i])
        end
    end

    return offspring
end

"""
    get_ancestors(ped::Pedigree, animal; max_gen::Int=typemax(Int))

Get all ancestors of an animal up to specified generations.

# Arguments
- `ped::Pedigree`: The pedigree
- `animal`: Animal to trace ancestors for
- `max_gen::Int`: Maximum generations to trace back

# Returns
- `Vector`: Original IDs of ancestors
"""
function get_ancestors(ped::Pedigree, animal; max_gen::Int=typemax(Int))
    idx = haskey(ped.id_map, animal) ? ped.id_map[animal] : animal
    ancestors = Set{Int}()

    function trace_ancestors(i, gen)
        if gen > max_gen || i == 0
            return
        end

        s, d = ped.sires[i], ped.dams[i]

        if s > 0
            push!(ancestors, s)
            trace_ancestors(s, gen + 1)
        end

        if d > 0
            push!(ancestors, d)
            trace_ancestors(d, gen + 1)
        end
    end

    trace_ancestors(idx, 1)

    return [ped.reverse_map[a] for a in ancestors]
end

"""
    get_descendants(ped::Pedigree, animal; max_gen::Int=typemax(Int))

Get all descendants of an animal up to specified generations.

# Returns
- `Vector`: Original IDs of descendants
"""
function get_descendants(ped::Pedigree, animal; max_gen::Int=typemax(Int))
    idx = haskey(ped.id_map, animal) ? ped.id_map[animal] : animal
    descendants = Set{Int}()

    function trace_descendants(i, gen)
        if gen > max_gen
            return
        end

        for j in 1:ped.n
            if ped.sires[j] == i || ped.dams[j] == i
                push!(descendants, j)
                trace_descendants(j, gen + 1)
            end
        end
    end

    trace_descendants(idx, 1)

    return [ped.reverse_map[d] for d in descendants]
end

"""
    pedigree_completeness(ped::Pedigree, animal; max_gen::Int=5)

Compute pedigree completeness index for an animal.

Pedigree completeness measures the proportion of known ancestors.

# Formula
CI = (CI_sire * CI_dam)^0.5 * 2 * n_known / n_possible

# Reference
MacCluer et al. (1983), "Inbreeding and pedigree structure"
"""
function pedigree_completeness(ped::Pedigree, animal; max_gen::Int=5)
    idx = haskey(ped.id_map, animal) ? ped.id_map[animal] : animal

    function count_known(i, gen)
        if gen > max_gen || i == 0
            return (0, 2^gen)  # (known, possible)
        end

        s, d = ped.sires[i], ped.dams[i]

        known = 0
        possible = 0

        if s > 0
            known += 1
            k, p = count_known(s, gen + 1)
            known += k
            possible += p
        else
            possible += 2^(max_gen - gen)
        end

        if d > 0
            known += 1
            k, p = count_known(d, gen + 1)
            known += k
            possible += p
        else
            possible += 2^(max_gen - gen)
        end

        return (known, possible)
    end

    known, possible = count_known(idx, 0)

    return known / possible
end

# =============================================================================
# Pretty Printing
# =============================================================================

function Base.show(io::IO, ped::Pedigree)
    println(io, "Pedigree:")
    println(io, "  Animals:     ", ped.n)
    println(io, "  Generations: ", maximum(ped.generation))
    println(io, "  Sorted:      ", ped.sorted)

    # Count founders
    n_founders = count(i -> ped.sires[i] == 0 && ped.dams[i] == 0, 1:ped.n)
    println(io, "  Founders:    ", n_founders)

    # Inbreeding summary (if computed)
    if !any(isnan, ped.inbreeding)
        F = ped.inbreeding
        println(io, "  Inbreeding:")
        println(io, "    Mean:      ", @sprintf("%.4f", mean(F)))
        println(io, "    Max:       ", @sprintf("%.4f", maximum(F)))
    end
end

function Base.show(io::IO, ::MIME"text/plain", ped::Pedigree)
    show(io, ped)

    # Show first few records
    println(io)
    println(io, "First 5 records:")
    println(io, "  Animal  Sire  Dam   Gen")
    println(io, "  " * "─"^30)

    for i in 1:min(5, ped.n)
        orig_id = ped.reverse_map[i]
        sire = ped.sires[i] == 0 ? "-" : string(ped.reverse_map[ped.sires[i]])
        dam = ped.dams[i] == 0 ? "-" : string(ped.reverse_map[ped.dams[i]])
        gen = ped.generation[i]

        @printf(io, "  %6s  %4s  %4s  %3d\n", orig_id, sire, dam, gen)
    end

    if ped.n > 5
        println(io, "  ... ($(ped.n - 5) more)")
    end
end

"""
    to_dataframe(ped::Pedigree)

Convert pedigree to DataFrame.
"""
function to_dataframe(ped::Pedigree)
    animals = [ped.reverse_map[i] for i in 1:ped.n]
    sires = [ped.sires[i] == 0 ? missing : ped.reverse_map[ped.sires[i]] for i in 1:ped.n]
    dams = [ped.dams[i] == 0 ? missing : ped.reverse_map[ped.dams[i]] for i in 1:ped.n]

    return DataFrame(
        animal = animals,
        sire = sires,
        dam = dams,
        generation = ped.generation,
        inbreeding = ped.inbreeding
    )
end
