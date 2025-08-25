from pickle import Pickler, Unpickler
from pprint import pformat
import collections.abc

class frozendict(collections.abc.Mapping):
    def __init__(self, *args, **kwargs):
        self._d = dict(*args, **kwargs)
        self._hash = None
    def __iter__(self):
        return iter(self._d)
    def __len__(self):
        return len(self._d)
    def __getitem__(self, key):
        return self._d[key]
    def __hash__(self):
        hash_ = self._hash
        if hash_ is None:
            hash_ = 0
            for pair in self.items(): hash_ ^= hash(pair)
            self._hash = hash_
        return hash_
# стало только хуже... reduce пошёл :/

def get_memo(pickler): # работает и с unpickler
    memo = pickler.memo
    if type(memo) is dict: return memo
    return memo.copy() # _pickle.PicklerMemoProxy to dict

_obj = (1, "woof", 2, 3, (123,), (321,), ("meow!",), "woof")

def id_hub():
    storage = {}
    def check(obj):
        key = type(obj), obj # защита от путаницы равных объектов с одинаковыми хешами, но разными типа (к примеру False и 0)
        try: return storage[key]
        except KeyError: storage[key] = obj
        return obj
    return check

check_obj = id_hub()



with open("test.pkl", "wb") as file:
    pickler = Pickler(file, 4)
    print("mem:", pformat(get_memo(pickler)))

    for i in range(2):
        print()
        pickler.dump(_obj)
        print("mem:", pformat(get_memo(pickler)))
        print("filesize:", file.tell())

print("~" * 77)

with open("test.pkl", "rb") as file:
    unpickler = Unpickler(file)
    print("mem:", pformat(get_memo(unpickler)))

    for i in range(2):
        obj = unpickler.load()
        print()
        print("obj:", obj, id(obj))
        print("mem:", pformat(get_memo(unpickler)))

print("~" * 77)

# memo = {id(v) : (k, v) for k, v in get_memo(unpickler).items()}
# print(pformat(memo)) УУПС! айдишники не сходятся

for k, v in get_memo(unpickler).items():
    print(k, v, id(v), check_obj(v))
