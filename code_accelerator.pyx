class Error(Exception):
    """Base error type for this module."""
    pass
class _DecodeError(Error):
    """Exception raised when deserializing messages."""
    pass
class _EncodeError(Error):
    """Exception raised when serializing messages."""
    pass

"""
cdef class _VarintDecoderCallable:
    cdef unsigned long long _mask_c
    
    def __cinit__(self, unsigned long long mask):
        self._mask_c = mask

    cpdef call(self, memoryview buffer, Py_ssize_t pos):
        cdef unsigned long long result = 0
        cdef int shift = 0
        cdef unsigned char b_val
        #cdef const unsigned char* buf_ptr
        cdef Py_ssize_t buffer_len = len(buffer)

        #buf_ptr = <const unsigned char*> buffer

        while True:
            if pos >= buffer_len:
                raise _DecodeError('Unexpected end of buffer when decoding varint.')

            b_val = buffer[pos]
            pos += 1

            result |= (<unsigned long long>(b_val & 0x7f)) << shift

            if b_val & 0x80:
                shift += 7
                if shift >= 64:
                    raise _DecodeError('Too many bytes when decoding varint (shift >= 64).')
            else:
                result &= self._mask_c
                return result, pos

_DecodeVarint = _VarintDecoderCallable((1 << 64) - 1).call
_DecodeVarint32 = _VarintDecoderCallable((1 << 32) - 1).call
"""

cpdef _DecodeVarint(const unsigned char[:] buffer, Py_ssize_t pos):
    cdef unsigned long long result = 0
    cdef int shift = 0
    cdef unsigned char b_val
    cdef Py_ssize_t buffer_len = len(buffer)

    while True:
        if pos >= buffer_len:
            raise _DecodeError('Unexpected end of buffer when decoding varint.')

        b_val = buffer[pos]
        pos += 1

        result |= (<unsigned long long>(b_val & 0x7f)) << shift

        if b_val & 0x80:
            shift += 7
            if shift >= 64:
                raise _DecodeError('Too many bytes when decoding varint (shift >= 64).')
        else:
            return result, pos

cpdef _DecodeVarint32(const unsigned char[:] buffer, Py_ssize_t pos):
    cdef int result = 0
    cdef int shift = 0
    cdef unsigned char b_val
    cdef Py_ssize_t buffer_len = len(buffer)

    while True:
        if pos >= buffer_len:
            raise _DecodeError('Unexpected end of buffer when decoding varint.')

        b_val = buffer[pos]
        pos += 1

        result |= (<int>(b_val & 0x7f)) << shift

        if b_val & 0x80:
            shift += 7
            if shift >= 32:
                raise _DecodeError('Too many bytes when decoding varint (shift >= 32).')
        else:
            return result, pos
