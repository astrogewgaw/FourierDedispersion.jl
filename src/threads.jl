"""
    _tforeach(f, n, ntasks)

Calls `f(i, tid)` for `i = 1:n`, with dynamic scheduling over `ntasks` tasks.
`tid ∈ 1:ntasks` names the calling task, so `f` can use per-task scratch
without `threadid()`.
"""
function _tforeach(f::F, n::Integer, ntasks::Integer) where {F}
    n ≤ 0 && return nothing
    nt = clamp(ntasks, 1, n)
    if nt == 1
        for i in 1:n
            f(i, 1)
        end
        return nothing
    end
    next = Threads.Atomic{Int}(1)
    @sync for tid in 1:nt
        Threads.@spawn begin
            while true
                i = Threads.atomic_add!(next, 1)
                i > n && break
                f(i, tid)
            end
        end
    end
    return nothing
end
