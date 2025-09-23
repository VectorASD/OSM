from struct import unpack
from pprint import pprint
import numpy as np # pip install numpy
import os # stat, fstat
from time import time
from pickle import Pickler, Unpickler
# from pickle import _Pickler as Pickler, _Unpickler as Unpickler
import signal



from Cython.Build import cythonize # pip install cython
from distutils.core import setup
from importlib.util import find_spec
import sys

def load_pyx(module_name):
    module_path = find_spec(module_name)
    if module_path is not None:
        if os.stat(f"{module_name}.pyx").st_mtime < os.stat(module_path.origin).st_mtime:
            return __import__(module_name)

    orig = sys.argv
    sys.argv = orig[0], "build_ext", "--inplace"
    setup(ext_modules = cythonize(f"{module_name}.pyx", language_level = "3"))
    sys.argv = orig

    return __import__(module_name)

# test_code = load_pyx("test_code") # print(test_code.test(5)) # 1 * 2 * 3 * 4 * 5 = 120
accelerators = load_pyx("code_accelerator")
print(accelerators)
pprint(dir(accelerators))
mem = memoryview(b"\x80\x12")
print(accelerators._DecodeVarint(mem, 0))

_DecodeVarint = accelerators._DecodeVarint
_DecodeVarint32 = accelerators._DecodeVarint32
#exit()



class DelayedKeyboardInterrupt:
    def __enter__(self):
        self.signal_received = False
        self.old_handler = signal.signal(signal.SIGINT, self.handler)

    def handler(self, sig, frame):
        self.signal_received = (sig, frame)
        # logging.debug('SIGINT received. Delaying KeyboardInterrupt.')

    def __exit__(self, type, value, traceback):
        signal.signal(signal.SIGINT, self.old_handler)
        if self.signal_received:
            self.old_handler(*self.signal_received)



class Storage:
    def __init__(self, path):
        self.index = index = {}
        memo = {}

        try:
            with open(path, "rb") as file:
                unpickler = Unpickler(file)
                size = os.fstat(file.fileno()).st_size
                while file.tell() < size:
                    key, jump_pos, geometry = unpickler.load()
                    print(key)
                    index[key] = jump_pos, geometry
                memo = unpickler.memo
                if type(memo) is not dict: memo = memo.copy()
                memo = {id(v) : (k, v) for k, v in memo.items()}
        except FileNotFoundError: pass

        self.file = file = open(path, "ab")
        self.pickler = pickler = Pickler(file)
        if memo: pickler.memo = memo

    def add(self, key, jump_pos, geometry):
        self.index[key] = jump_pos, geometry
        with DelayedKeyboardInterrupt():
            self.pickler.dump((key, jump_pos, geometry))
            self.file.flush()

    def has(self, key):
        try: return self.index[key][0]
        except KeyError: pass

storage = Storage("base.pkl")



# from google.protobuf.message import DecodeError as _DecodeError, EncodeError as _EncodeError
class Error(Exception):
    """Base error type for this module."""
    pass
class _DecodeError(Error):
    """Exception raised when deserializing messages."""
    pass
class _EncodeError(Error):
    """Exception raised when serializing messages."""
    pass



# from google.protobuf.internal import wire_format
# UnpackTag = wire_format.UnpackTag
# def UnpackTag(tag): return (tag >> TAG_TYPE_BITS), (tag & TAG_TYPE_MASK)
def UnpackTag(tag): return tag >> 3, tag & 7
WIRETYPE_VARINT = 0 # wire_format.WIRETYPE_VARINT
WIRETYPE_FIXED64 = 1 # wire_format.WIRETYPE_FIXED64
WIRETYPE_LENGTH_DELIMITED = 2 # wire_format.WIRETYPE_LENGTH_DELIMITED
WIRETYPE_START_GROUP = 3 # wire_format.WIRETYPE_START_GROUP
WIRETYPE_END_GROUP = 4 # wire_format.WIRETYPE_END_GROUP
WIRETYPE_FIXED32 = 5 # wire_format.WIRETYPE_FIXED32

wiretype_names = ("VARINT", "FIXED64", "LENGTH_DELIMITED", "START_GROUP", "END_GROUP", "FIXED32")



# from google.protobuf.internal.decoder import ReadTag, _DecodeVarint

def ReadTag(buffer, pos):
    start = pos
    while buffer[pos] & 0x80:
        pos += 1
    pos += 1

    tag_bytes = buffer[start:pos] # .tobytes() смысла нет
    return tag_bytes, pos

"""
def _VarintDecoder(mask, result_type):
    def DecodeVarint(buffer, pos): # вырезан вариант с (pos is None)
        result = shift = 0
        while 1:
            b = buffer[pos]
            pos += 1
            result |= (b & 0x7f) << shift
            if b & 0x80:
                shift += 7
                if shift >= 64:
                    raise _DecodeError('Too many bytes when decoding varint.')
            else:
                result &= mask
                result = result_type(result)
                return result, pos
    return DecodeVarint

_DecodeVarint = _VarintDecoder((1 << 64) - 1, int)
_DecodeVarint32 = _VarintDecoder((1 << 32) - 1, int)
"""

signbit_64 = 1 << (64 - 1)
signbit_32 = 1 << (32 - 1)
# usage (разница между _SignedVarintDecoder и _SignedVarintDecoder): result = (result ^ signbit) - signbit

def _SignedVarintDecoder(bits, result_type):
    signbit = 1 << (bits - 1)
    mask = (1 << bits) - 1

    def DecodeVarint(buffer, pos):
        result = shift = 0
        while 1:
            b = buffer[pos]
            result |= (b & 0x7f) << shift
            pos += 1
            if b & 0x80:
                shift += 7
                if shift >= 64:
                    raise _DecodeError('Too many bytes when decoding varint.')
            else:
                result &= mask
                result = (result ^ signbit) - signbit
                result = result_type(result)
                return result, pos
    return DecodeVarint

_DecodeSignedVarint = _SignedVarintDecoder(64, int)
_DecodeSignedVarint32 = _SignedVarintDecoder(32, int)

def _DecodeFixed64(buffer, pos):
    new_pos = pos + 8
    return unpack('<Q', buffer[pos:new_pos])[0], new_pos

def _DecodeFixed32(buffer, pos):
    new_pos = pos + 4
    return unpack('<I', buffer[pos:new_pos])[0], new_pos



def Unpacker(fields, id, decode_value, ZigZag):
    value = []; append = value.append

    items = fields.pop(id, ())
    if type(items) not in (list, tuple): items = (items,)

    for T, data in items:
        assert T == WIRETYPE_LENGTH_DELIMITED

        pos = 0
        end = len(data)
        if ZigZag:
            while pos < end:
                element, pos = decode_value(data, pos)
                append(~(element >> 1) if element & 1 else element >> 1)
        else:
            while pos < end:
                element, pos = decode_value(data, pos)
                append(element)

        if pos > end:
            del value[-1] # Discard corrupt value.
            raise _DecodeError('Packed element was truncated.')

    # print("UNPACKED:", sum(len(data) for T, data in items), "b. ->", len(value), "items")
    return value



def DecodeUnknownFieldSet(buffer, pos, end_pos=None, current_depth=0, repeats = set()):
    # print("~~~")
    if end_pos is None: end_pos = len(buffer)
    result = {}
    while pos < end_pos:
        tag_bytes, pos = ReadTag(buffer, pos)
        tag = _DecodeVarint(tag_bytes, 0)[0] # skip pos
        field_number, wire_type = UnpackTag(tag)
        # print(f"\t{field_number} {wiretype_names[wire_type]} ({pos}/{len(buffer)} b.)")
        if wire_type == WIRETYPE_END_GROUP: break
        data, pos = DecodeUnknownField(
            buffer, pos, end_pos, field_number, wire_type, current_depth, repeats
        )
        item = wire_type, data
        if field_number in repeats:
            try: result[field_number].append(item)
            except KeyError: result[field_number] = [item]
        else: result[field_number] = item

        # if type(data) is memoryview:
        #     print(f"ITEM: <memory {len(data)} b.> ({pos}/{len(buffer)} b.)")
        # else: print(f"ITEM: {data} ({pos}/{len(buffer)} b.)")
    return result

def DecodeUnknownField(buffer, pos, end_pos, field_number, wire_type, current_depth=0, repeats = set()):
    if wire_type == WIRETYPE_VARINT:
        data, pos = _DecodeVarint(buffer, pos)
    elif wire_type == WIRETYPE_FIXED64:
        1/0 # unused
        data, pos = _DecodeFixed64(buffer, pos)
    elif wire_type == WIRETYPE_FIXED32:
        1/0 # unused
        data, pos = _DecodeFixed32(buffer, pos)
    elif wire_type == WIRETYPE_LENGTH_DELIMITED:
        size, pos = _DecodeVarint(buffer, pos)
        data = buffer[pos:pos+size] # .tobytes() # ускоряет многократно вложенные сообщения, но если это string или bytes, только тогда нужен tobytes
        pos += size
    elif wire_type == WIRETYPE_START_GROUP:
        1/0 # unused
        end_tag_bytes = encoder.TagBytes(
            field_number, wire_format.WIRETYPE_END_GROUP
        )
        current_depth += 1
        if current_depth >= _recursion_limit:
            raise _DecodeError('Error parsing message: too many levels of nesting.')
        data, pos = DecodeUnknownFieldSet(buffer, pos, end_pos, current_depth, repeats) # цикл внутри
        current_depth -= 1
        # Check end tag.
        if buffer[pos - len(end_tag_bytes) : pos] != end_tag_bytes:
            raise _DecodeError('Missing group end tag.')
    elif wire_type == WIRETYPE_END_GROUP:
        1/0 # unused
        return 0, -1
    else:
        raise _DecodeError('Wrong wire type in tag.')

    if pos > end_pos:
        raise _DecodeError('Truncated message.')

    return data, pos



class MessageError(Error): pass
"""
https://protobuf.dev/reference/protobuf/proto2-spec/

    Letters and Digits
letter = "A" ... "Z" | "a" ... "z"
capitalLetter =  "A" ... "Z"
decimalDigit = "0" ... "9"
octalDigit   = "0" ... "7"
hexDigit     = "0" ... "9" | "A" ... "F" | "a" ... "f"

    Identifiers
ident = letter { letter | decimalDigit | "_" }
groupName = capitalLetter { letter | decimalDigit | "_" }

    Integer Literals
intLit     = decimalLit | octalLit | hexLit
decimalLit = [-] ( "1" ... "9" ) { decimalDigit }
octalLit   = [-] "0" { octalDigit }
hexLit     = [-] "0" ( "x" | "X" ) hexDigit { hexDigit }

    Fields
label = "required" | "optional" | "repeated"
type = "double" | "float" | "int32" | "int64" | "uint32" | "uint64"
      | "sint32" | "sint64" | "fixed32" | "fixed64" | "sfixed32" | "sfixed64"
      | "bool" | "string" | "bytes" | messageType | enumType
fieldNumber = intLit;

    Normal field
field = [ label ] type fieldName "=" fieldNumber [ "[" fieldOptions "]" ] ";"
fieldOptions = fieldOption { ","  fieldOption }
fieldOption = optionName "=" constant
                            Examles:
        optional foo.bar nested_message = 2;
        repeated int32 samples = 4 [packed=true];

    Group field (in proto3 is deprecated)
group = label "group" groupName "=" fieldNumber messageBody
"""



class BlobHeaderError(MessageError): pass
"""
message BlobHeader {
  required string type = 1;
  optional bytes indexdata = 2;
  required int32 datasize = 3;
}
"""
def BlobHeader(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0)

    try: T, type = fields.pop(1)
    except KeyError: raise BlobHeaderError("required 'type' field")
    assert T == WIRETYPE_LENGTH_DELIMITED
    type = type.tobytes().decode("utf8")
    # почему utf8: https://github.com/protocolbuffers/protobuf/blob/623e36daecc4d7bfcb7954774ecbe5c04e60806c/python/google/protobuf/internal/decoder.py#L585

    try:
        T, indexdata = fields.pop(2)
        assert T == WIRETYPE_LENGTH_DELIMITED
        indexdata = indexdata.tobytes()
    except KeyError: indexdata = b""

    try: T, datasize = fields.pop(3)
    except KeyError: raise BlobHeaderError("required 'type' field")
    assert T == WIRETYPE_VARINT

    if fields: raise BlobHeaderError(f"extra data: {fields!r}")
    return type, indexdata, datasize



import zlib # 3
import lzma # 4
import bz2 # 5
try:
    import lz4.block # 6
except ImportError: lz4 = None # pip install lz4
try:
    import zstd # 7
except ImportError: zstd = None # pip install zstd
# print(zlib.decompress)
# print(lzma.decompress)
# print(bz2.decompress)
# print(lz4.block.decompress)
# print(zstd.decompress)
class BlobError(MessageError): pass
"""
message Blob {
  optional int32 raw_size = 2; // When compressed, the uncompressed size

  oneof data {
    bytes raw = 1; // No compression

    // Possible compressed versions of the data.
    bytes zlib_data = 3;

    // For LZMA compressed data (optional)
    bytes lzma_data = 4;

    // Formerly used for bzip2 compressed data. Deprecated in 2010.
    bytes OBSOLETE_bzip2_data = 5 [deprecated=true]; // Don't reuse this tag number.

    // For LZ4 compressed data (optional)
    bytes lz4_data = 6;

    // For ZSTD compressed data (optional)
    bytes zstd_data = 7;
  }
}
"""
def Blob(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0)

    try:
        T, raw_size = fields.pop(2)
        assert T == WIRETYPE_VARINT
    except KeyError: raw_size = None

    for i in (1, 3, 4, 5, 6, 7): # oneof логика
        try: T, data = fields.pop(i)
        except KeyError: continue
        assert T == WIRETYPE_LENGTH_DELIMITED

        compressed_size = len(data)
        match i:
            case 1: raw = data # уже memoryview
            case 3: raw = zlib.decompress(data)
            case 4: raw = lzma.decompress(data) # unchecked
            case 5: raw = bz2.decompress(data) # unchecked
            case 6:
                if lz4 is None: raise BlobError("please run 'pip install lz4' for decompress lz4-block")
                raw = lz4.block.decompress(data) # unchecked
            case 7:
                if zstd is None: raise BlobError("please run 'pip install zstd' for decompress zstd-block")
                raw = zstd.decompress(data) # unchecked

        if i != 1: raw = memoryview(raw)

        if raw_size is not None and len(raw) != raw_size:
            raise BlobError(f"real size ({len(raw)}) != actual size ({raw_size})")
        print("compression:", (None, "RAW", None, "ZLIB", "LZMA", "BZ2", "LZ4", "ZSTD")[i], f"({compressed_size} -> {len(raw)} b.)")
        break

    if fields: raise BlobError(f"extra data: {fields!r}")
    return raw # всегда mem



class HeaderBlockError(MessageError): pass
"""
message HeaderBlock {
  optional HeaderBBox bbox = 1;
  /* Additional tags to aid in parsing this dataset */
  repeated string required_features = 4;
  repeated string optional_features = 5;

  optional string writingprogram = 16;
  optional string source = 17; // From the bbox field.

  /* Tags that allow continuing an Osmosis replication */

  // replication timestamp, expressed in seconds since the epoch,
  // otherwise the same value as in the "timestamp=..." field
  // in the state.txt file used by Osmosis
  optional int64 osmosis_replication_timestamp = 32;

  // replication sequence number (sequenceNumber in state.txt)
  optional int64 osmosis_replication_sequence_number = 33;

  // replication base URL (from Osmosis's configuration.txt file)
  optional string osmosis_replication_base_url = 34;
}
"""
def HeaderBlock(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0, repeats = {4, 5})

    try:
        T, bbox = fields.pop(1)
        assert T == WIRETYPE_LENGTH_DELIMITED
    except KeyError: bbox = None
    if bbox is not None:
        bbox = HeaderBBox(bbox)

    data = fields.pop(4, ())
    for T, _ in data: assert T == WIRETYPE_LENGTH_DELIMITED
    required_features = tuple(item.tobytes().decode("utf-8") for _, item in data)

    data = fields.pop(5, ())
    for T, _ in data: assert T == WIRETYPE_LENGTH_DELIMITED
    optional_features = tuple(item.tobytes().decode("utf-8") for _, item in data)

    try:
        T, writingprogram = fields.pop(16)
        assert T == WIRETYPE_LENGTH_DELIMITED
        writingprogram = writingprogram.tobytes().decode("utf-8")
    except KeyError: writingprogram = ""

    try:
        T, source = fields.pop(17)
        assert T == WIRETYPE_LENGTH_DELIMITED
        source = source.tobytes().decode("utf-8")
    except KeyError: source = ""

    try:
        T, osmosis_replication_timestamp = fields.pop(32)
        assert T == WIRETYPE_VARINT
    except KeyError: osmosis_replication_timestamp = 0

    try:
        T, osmosis_replication_sequence_number = fields.pop(33)
        assert T == WIRETYPE_VARINT
    except KeyError: osmosis_replication_sequence_number = 0

    try:
        T, osmosis_replication_base_url = fields.pop(34)
        assert T == WIRETYPE_LENGTH_DELIMITED
        osmosis_replication_base_url = osmosis_replication_base_url.tobytes().decode("utf-8")
    except KeyError: osmosis_replication_base_url = ""

    if fields: raise HeaderBlockError(f"extra data: {fields!r}")
    osmosis = osmosis_replication_timestamp, osmosis_replication_sequence_number, osmosis_replication_base_url
    return bbox, required_features, optional_features, writingprogram, source, osmosis



class HeaderBBoxError(MessageError): pass
"""
message HeaderBBox {
   required sint64 left = 1;
   required sint64 right = 2;
   required sint64 top = 3;
   required sint64 bottom = 4;
}
"""
def HeaderBBox(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0)

    LRTB = [None] * 4
    for i in range(4):
        try: T, data = fields.pop(i + 1)
        except KeyError: raise HeaderBBoxError(f"required '{('left', 'right', 'top', 'bottom')[i]}' field")
        assert T == WIRETYPE_VARINT
        LRTB[i] = (data ^ signbit_64) - signbit_64

    if fields: raise HeaderBBoxError(f"extra data: {fields!r}")
    return LRTB



class PrimitiveBlockError(MessageError): pass
"""
message PrimitiveBlock {
  required StringTable stringtable = 1;
  repeated PrimitiveGroup primitivegroup = 2;

  // Granularity, units of nanodegrees, used to store coordinates in this block
  optional int32 granularity = 17 [default=100]; 

  // Offset value between the output coordinates coordinates and the granularity grid, in units of nanodegrees.
  optional int64 lat_offset = 19 [default=0];
  optional int64 lon_offset = 20 [default=0]; 

  // Granularity of dates, normally represented in units of milliseconds since the 1970 epoch.
  optional int32 date_granularity = 18 [default=1000]; 


  // Proposed extension:
  //optional BBox bbox = XX;
}
"""
def PrimitiveBlock(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0, repeats = {2})

    try: T, stringtable = fields.pop(1)
    except KeyError: raise PrimitiveBlockError("required 'stringtable' field")
    assert T == WIRETYPE_LENGTH_DELIMITED
    stringtable = StringTable(stringtable)
    print("STRINGS:", len(stringtable))

    data = fields.pop(2, ())
    for T, _ in data: assert T == WIRETYPE_LENGTH_DELIMITED
    primitivegroup = tuple(PrimitiveGroup(item) for _, item in data)

    try:
        T, granularity = fields.pop(17)
        assert T == WIRETYPE_VARINT
    except KeyError: granularity = 100

    try:
        T, lat_offset = fields.pop(19)
        assert T == WIRETYPE_VARINT
    except KeyError: lat_offset = 0

    try:
        T, lon_offset = fields.pop(20)
        assert T == WIRETYPE_VARINT
    except KeyError: lon_offset = 0

    try:
        T, date_granularity = fields.pop(18)
        assert T == WIRETYPE_VARINT
    except KeyError: date_granularity = 1000

    if fields: raise PrimitiveBlockError(f"extra data: {fields!r}")
    return stringtable, primitivegroup, granularity, lat_offset, lon_offset, date_granularity



class StringTableError(MessageError): pass
"""
message StringTable {
   repeated string s = 1;
}
"""
def StringTable(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0, repeats = {1})

    data = fields.pop(1, ())
    for T, _ in data: assert T == WIRETYPE_LENGTH_DELIMITED
    s = tuple(item.tobytes().decode("utf-8") for _, item in data)

    if fields: raise StringTableError(f"extra data: {fields!r}")
    return s



class PrimitiveGroupError(MessageError): pass
"""
message PrimitiveGroup {
  repeated Node     nodes = 1;
  optional DenseNodes dense = 2;
  repeated Way      ways = 3;
  repeated Relation relations = 4;
  repeated ChangeSet changesets = 5;
}
"""
def PrimitiveGroup(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0, repeats = {1, 3, 4, 5})

    # TODO: Node
    assert fields.pop(1, None) is None, "nodes (type Node) not supported"
    nodes = None

    try:
        T, dense = fields.pop(2)
        assert T == WIRETYPE_LENGTH_DELIMITED
    except KeyError: dense = None
    if dense is not None:
        dense = DenseNodes(dense)

    data = fields.pop(3, ())
    for T, _ in data: assert T == WIRETYPE_LENGTH_DELIMITED
    ways = tuple(Way(way) for _, way in data) if data else None

    data = fields.pop(4, ())
    for T, _ in data: assert T == WIRETYPE_LENGTH_DELIMITED
    relations = tuple(Relation(relation) for _, relation in data) if data else None

    # TODO: Relation
    assert fields.pop(5, None) is None, "changesets (type ChangeSet) not supported"
    changesets = None

    for k, v in fields.items():
        print("|><|", k, len(v))
    assert not fields
    return nodes, dense, ways, relations, changesets



class DenseNodesError(MessageError): pass
"""
message DenseNodes {
   repeated sint64 id = 1 [packed = true]; // DELTA coded

   //repeated Info info = 4;
   optional DenseInfo denseinfo = 5;

   repeated sint64 lat = 8 [packed = true]; // DELTA coded
   repeated sint64 lon = 9 [packed = true]; // DELTA coded

   // Special packing of keys and vals into one array. May be empty if all nodes in this block are tagless.
   repeated int32 keys_vals = 10 [packed = true];
}
"""
def DenseNodes(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0, repeats = {1, 8, 9, 10})

    ids = Unpacker(fields, 1, _DecodeVarint, True)

    try:
        T, denseinfo = fields.pop(5)
        assert T == WIRETYPE_LENGTH_DELIMITED
    except KeyError: denseinfo = None
    if denseinfo is not None:
        denseinfo = DenseInfo(denseinfo)

    lats = Unpacker(fields, 8, _DecodeVarint, True)
    lons = Unpacker(fields, 9, _DecodeVarint, True)
    keys_vals = Unpacker(fields, 10, _DecodeVarint32, False)

    if denseinfo is not None:
        size = len(denseinfo[0])
        assert size == len(ids) == len(lats) == len(lons)

    if fields: raise DenseNodesError(f"extra data: {fields!r}")
    return ids, denseinfo, lats, lons, keys_vals



class DenseInfoError(MessageError): pass
"""
message DenseInfo {
   repeated int32 version = 1 [packed = true];
   repeated sint64 timestamp = 2 [packed = true]; // DELTA coded
   repeated sint64 changeset = 3 [packed = true]; // DELTA coded
   repeated sint32 uid = 4 [packed = true]; // DELTA coded
   repeated sint32 user_sid = 5 [packed = true]; // String IDs for usernames. DELTA coded

   // The visible flag is used to store history information. It indicates that
   // the current object version has been created by a delete operation on the
   // OSM API.
   // When a writer sets this flag, it MUST add a required_features tag with
   // value "HistoricalInformation" to the HeaderBlock.
   // If this flag is not available for some object it MUST be assumed to be
   // true if the file has the required_features tag "HistoricalInformation"
   // set.
   // If visible is set to false, this element has been deleted.
   repeated bool visible = 6 [packed = true];
}
"""
def DenseInfo(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0, repeats = {1, 2, 3, 4, 5, 6})

    versions = Unpacker(fields, 1, _DecodeVarint32, False)
    timestamps = Unpacker(fields, 2, _DecodeVarint, True)
    changesets = Unpacker(fields, 3, _DecodeVarint, True)
    uids = Unpacker(fields, 4, _DecodeVarint32, True)
    user_sids = Unpacker(fields, 5, _DecodeVarint32, True)
    visibles = Unpacker(fields, 6, _DecodeVarint, True)

    assert len(versions) == len(timestamps) == len(changesets) == len(uids) == len(user_sids)
    if visibles: assert len(versions) == len(visibles)
    else: visibles = None

    if fields: raise DenseInfoError(f"extra data: {fields!r}")
    return versions, timestamps, changesets, uids, user_sids, visibles



class WayError(MessageError): pass
"""
message Way {
  required int64 id = 1;
  // Parallel arrays.
  repeated uint32 keys = 2 [packed = true];
  repeated uint32 vals = 3 [packed = true];

  optional Info info = 4;

  repeated sint64 refs = 8 [packed = true];  // DELTA coded

  // The following two fields are optional. They are only used in a special
  // format where node locations are also added to the ways. This makes the
  // files larger, but allows creating way geometries directly.
  //
  // If this is used, you MUST set the optional_features tag "LocationsOnWays"
  // and the number of values in refs, lat, and lon MUST be the same.
  repeated sint64 lat = 9 [packed = true]; // DELTA coded, optional
  repeated sint64 lon = 10 [packed = true]; // DELTA coded, optional
}
"""
def Way(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0, repeats = {2, 3, 8, 9, 10})

    try: T, id = fields.pop(1)
    except KeyError: raise WayError("required 'id' field")
    assert T == WIRETYPE_VARINT

    keys = Unpacker(fields, 2, _DecodeVarint32, False)
    vals = Unpacker(fields, 3, _DecodeVarint32, False)

    try:
        T, info = fields.pop(4)
        assert T == WIRETYPE_LENGTH_DELIMITED
    except KeyError: info = None
    if info is not None:
        info = Info(info)

    refs = Unpacker(fields, 8, _DecodeVarint, True)
    lats = Unpacker(fields, 9, _DecodeVarint, True)
    lons = Unpacker(fields, 10, _DecodeVarint, True)

    assert len(keys) == len(vals)
    assert len(lats) == len(lons)
    if lats: assert len(keys) == len(lats)
    else: lats = lons = None

    if fields: raise WayError(f"extra data: {fields!r}")
    return id, keys, vals, info, refs, lats, lons



class InfoError(MessageError): pass
"""
message Info {
   optional int32 version = 1 [default = -1];
   optional int32 timestamp = 2;
   optional int64 changeset = 3;
   optional int32 uid = 4;
   optional int32 user_sid = 5; // String IDs

   // The visible flag is used to store history information. It indicates that
   // the current object version has been created by a delete operation on the
   // OSM API.
   // When a writer sets this flag, it MUST add a required_features tag with
   // value "HistoricalInformation" to the HeaderBlock.
   // If this flag is not available for some object it MUST be assumed to be
   // true if the file has the required_features tag "HistoricalInformation"
   // set.
   // If visible is set to false, this element has been deleted.
   optional bool visible = 6;
}
"""
def Info(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0)

    try:
        T, version = fields.pop(1)
        assert T == WIRETYPE_VARINT
    except KeyError: version = -1

    try:
        T, timestamp = fields.pop(2)
        assert T == WIRETYPE_VARINT
    except KeyError: timestamp = 0

    try:
        T, changeset = fields.pop(3)
        assert T == WIRETYPE_VARINT
    except KeyError: changeset = 0

    try:
        T, uid = fields.pop(4)
        assert T == WIRETYPE_VARINT
    except KeyError: uid = 0

    try:
        T, user_sid = fields.pop(5)
        assert T == WIRETYPE_VARINT
    except KeyError: user_sid = 0

    try:
        T, visible = fields.pop(6)
        assert T == WIRETYPE_VARINT
        visible = bool(visible)
    except KeyError: visible = True

    if fields: raise InfoError(f"extra data: {fields!r}")
    return version, timestamp, changeset, uid, user_sid, visible



class RelationError(MessageError): pass
"""
message Relation {
  enum MemberType {
    NODE = 0;
    WAY = 1;
    RELATION = 2;
  }
   required int64 id = 1;

   // Parallel arrays.
   repeated uint32 keys = 2 [packed = true];
   repeated uint32 vals = 3 [packed = true];

   optional Info info = 4;

   // Parallel arrays
   repeated int32 roles_sid = 8 [packed = true];
   repeated sint64 memids = 9 [packed = true]; // DELTA encoded
   repeated MemberType types = 10 [packed = true];
}
"""
def Relation(buffer):
    fields = DecodeUnknownFieldSet(buffer, 0, repeats = {2, 3, 8, 9, 10})

    try: T, id = fields.pop(1)
    except KeyError: raise RelationError("required 'id' field")
    assert T == WIRETYPE_VARINT

    keys = Unpacker(fields, 2, _DecodeVarint32, False)
    vals = Unpacker(fields, 3, _DecodeVarint32, False)

    try:
        T, info = fields.pop(4)
        assert T == WIRETYPE_LENGTH_DELIMITED
    except KeyError: info = None
    if info is not None:
        info = Info(info)

    roles_sids = Unpacker(fields, 8, _DecodeVarint32, False)
    memids = Unpacker(fields, 9, _DecodeVarint, False)
    types = Unpacker(fields, 10, _DecodeSignedVarint32, False)

    assert len(keys) == len(vals)
    assert len(roles_sids) == len(memids) == len(types)

    if fields: raise RelationError(f"extra data: {fields!r}")
    return id, keys, vals, info, roles_sids, memids, types



"""
https://protobuf.dev/programming-guides/encoding/#structure

int32, int64, uint32, uint64, sint32, sint64, bool, enum -> WIRETYPE_VARINT (0)
fixed64, sfixed64, double -> WIRETYPE_FIXED64 (1)
string, bytes, embedded messages, packed repeated fields -> WIRETYPE_LENGTH_DELIMITED (2)
group start (deprecated) -> WIRETYPE_START_GROUP (3)
group end (deprecated) -> WIRETYPE_END_GROUP (4)
fixed32, sfixed32, float -> WIRETYPE_FIXED32 (5)
"""



def TagsHandler(keys_vals, stringtable):
    pos = 0
    end = len(keys_vals)
    result = []; append = result.append
    while pos < end:
        tags = {}
        while True:
            k = keys_vals[pos]
            if not k: break
            v = keys_vals[pos + 1]
            pos += 2
            tags[stringtable[k]] = stringtable[v]
        pos += 1
        append(tags if tags else None)
    return result

class GetItemChecker:
    def __init__(self, dict):
        self.dict = dict
        self.gettes = g = set()
        self.add = g.add
    def __getitem__(self, num):
        self.add(num)
        return self.dict[num]
    def __len__(self): return len(self.dict)

def TrueGen():
    while True: yield True # visible = True
TrueGen = TrueGen()

def BlockHandler(block, block_key, jump_pos, storage):
    stringtable, primitivegroup, granularity, lat_offset, lon_offset, date_granularity = block
    void_sids = set(i for i, s in enumerate(stringtable) if not s)
    stringtable = GetItemChecker(stringtable)

    nodes_arr = []
    ways_arr = []
    relations_arr = []

    for nodes, dense, ways, relations, changesets in primitivegroup:
        if dense is not None:
            ids, (versions, timestamps, changesets, uids, user_sids, visibles), lats, lons, keys_vals = dense
            # versions, timestamps, changesets, uids, user_sids, visibles = denseinfo

            ids = np.array(ids, dtype=np.int64).cumsum()
            versions = np.array(versions, dtype=np.int32)
            timestamps = ((np.array(timestamps, dtype=np.int64).cumsum() * date_granularity) / 1000).astype(int)
            changesets = np.array(changesets, dtype=np.int64).cumsum()
            uids = np.array(uids, dtype=np.int32).cumsum()
            user_sids = np.array(user_sids, dtype=np.int32).cumsum()
            visibles = np.array(visibles).astype(bool).tolist() if visibles else TrueGen
            lats = (np.array(lats, dtype=np.int64).cumsum() * granularity + lat_offset) / 1e9
            lons = (np.array(lons, dtype=np.int64).cumsum() * granularity + lon_offset) / 1e9
            tags = TagsHandler(keys_vals, stringtable)

            """
            if all(changesets == 0): changesets = None
            if all(uids == 0): uids = None
            if all(user_sids[0] in void_sids and user_sids == user_sids[0]):
                stringtable[user_sids[0]] # for GetItemChecker
                user_sids = None
            else:
            """
            no_user_sids = all(user_sids[0] in void_sids and user_sids == user_sids[0])
            user_sids = (stringtable[sid] for sid in user_sids)

            print(len(ids), len(versions), len(timestamps),
                  len(changesets) if all(changesets == 0) else "x",
                  len(uids) if all(uids == 0) else "x",
                  len(user_sids) if not no_user_sids else "x",
                  visibles == TrueGen, len(lats), len(lons), len(tags), f"({len(keys_vals)})")
            # print(len(set(ids)), len(set(versions)), len(set(timestamps)), len(set(changesets)), len(set(uids)), len(set(user_sids)), len(set(lats)), len(set(lons)))
            # print(changesets)
            # print(uids)
            # print(user_sids)

            assert len(tags) == len(ids)
            # print(ids, min(ids), max(ids))
            # print(timestamps, min(timestamps), max(timestamps))

            # dense_blocks.append((ids, versions, timestamps, changesets, uids, user_sids, visibles, lats, lons, tags))
            nodes = (zip(ids.tolist(), versions.tolist(), timestamps.tolist(), changesets.tolist(), uids.tolist(), user_sids, visibles, lats.tolist(), lons.tolist(), tags))
            nodes_arr.extend(nodes)
        if ways is not None:
            for way in ways:
                id, keys, vals, (version, timestamp, changeset, uid, user_sid, visible), refs, lats, lons = way
                # version, timestamp, changeset, uid, user_sid, visible = info

                tags = {stringtable[k]: stringtable[v] for k, v in zip(keys, vals)}
                user_sid = stringtable[user_sid]
                refs = np.array(refs, dtype=np.int64).cumsum()
                lats = (np.array(lats, dtype=np.int64).cumsum() * granularity + lat_offset) / 1e9 if lats else None
                lons = (np.array(lons, dtype=np.int64).cumsum() * granularity + lon_offset) / 1e9 if lons else None
                # print(id, len(tags), version, timestamp, changeset, uid, repr(user_sid), visible, len(refs), lats, lons)
                ways_arr.append((id, tags, version, timestamp, changeset, uid, user_sid, visible, refs, lats, lons))
            print("WAYS:", len(ways))
        if relations is not None:
            for relation in relations:
                id, keys, vals, (version, timestamp, changeset, uid, user_sid, visible), roles_sids, memids, types = relation
                # version, timestamp, changeset, uid, user_sid, visible = info

                tags = {stringtable[k]: stringtable[v] for k, v in zip(keys, vals)}
                user_sid = stringtable[user_sid]
                roles_sids = tuple(stringtable[sid] for sid in roles_sids)
                memids = np.array(memids, dtype=np.int64).cumsum()
                # print(id, tags, version, timestamp, changeset, uid, repr(user_sid), visible, roles_sids, memids, types)
                relations_arr.append((id, keys, tags, timestamp, changeset, uid, user_sid, visible, roles_sids, memids, types))
            print("RELS:", len(relations))

    geometry = nodes_arr, ways_arr, relations_arr
    storage.add(block_key, jump_pos, geometry)
    print(block_key)

    gettes = stringtable.gettes
    # print("GETTES:", len(gettes), len(stringtable), gettes)
    assert len(gettes) + 1 == len(stringtable)
    assert 0 not in gettes



def OSM_PBF_reader(file, storage):
    # print(os.fstat(file.fileno())) # всё сходится, но воть: st_ctime=1755800358
    # print(os.stat(file.name))     # всё сходится, но воть: st_ctime=1755799586
    filesize = os.fstat(file.fileno()).st_size

    size = unpack(">L", file.read(4))[0] # network byte order '!' эквивалентен Big Endian '>'
    type, indexdata, datasize = BlobHeader(memoryview(file.read(size)))
    assert type == "OSMHeader"
    print("indexdata:", indexdata)

    blob = Blob(memoryview(file.read(datasize)))
    bbox, required_features, optional_features, writingprogram, source, osmosis = HeaderBlock(blob)

    print("bbox:", bbox)
    print("required_features:", required_features)
    print("optional_features:", optional_features)
    print("writingprogram:", writingprogram)
    print("source:", source)
    print("osmosis:", osmosis)
    osmosis_time, osmosis_block, osmosis_href = osmosis
    file_key = f"{osmosis_href.rsplit('/', 1)[-1]}_{osmosis_block}"

    N = 1
    started = time()

    # file.seek(427208871); N = 12624
    # file.seek(559254842); N = 13402

    while True:
        print(f"\n\t{file.tell()}/{filesize} b. ({file.tell() / filesize * 100:.5}%)     {N}     runtime: {time() - started:.5} s.")

        block_key = f"{file_key}_{N}"
        jump_pos = storage.has(block_key)
        if jump_pos is not None:
            file.seek(jump_pos)
            N += 1
            continue

        buff = file.read(4)
        if not buff: break

        size = unpack(">L", buff)[0]
        type, indexdata, datasize = BlobHeader(memoryview(file.read(size)))
        assert type == "OSMData"

        if N >= 0:#12630:
            blob = Blob(memoryview(file.read(datasize)))
            block = PrimitiveBlock(blob)
            jump_pos = file.tell()
            BlockHandler(block, block_key, jump_pos, storage)
        else:
            file.seek(datasize, 1)
        N += 1



with open("siberian-fed-district-latest.osm.pbf", "rb") as file:
    OSM_PBF_reader(file, storage)
