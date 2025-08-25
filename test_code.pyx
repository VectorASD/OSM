cpdef int test(int x):
    cdef int y = 1
    cdef int i
    for i in range(2, x+1):
        y *= i
    return y
