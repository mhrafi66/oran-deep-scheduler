"""Cache only pre-link-adaptation SINR from independently sampled RF layouts."""
from collections import OrderedDict
from dataclasses import fields, is_dataclass
import torch
from oran_scheduler.simulator.phase4_coupled_phy import decode_coupled_frozen_plans


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.untyped_storage().nbytes()
    if is_dataclass(value):
        return sum(tensor_bytes(getattr(value,f.name)) for f in fields(value))
    if isinstance(value, dict): return sum(map(tensor_bytes,value.values()))
    if isinstance(value,(list,tuple)): return sum(map(tensor_bytes,value))
    return 0


class PrefixSINRCache:
    def __init__(self,limit=32<<20):
        self.limit=limit
        self.bytes=0
        self.entries=OrderedDict()
        self.tape=None
        self.hits=self.misses=0

    def decoder(self,tape,particle):
        if tape is not self.tape:
            self.entries.clear()
            self.bytes=0
            self.tape=tape
        def decode(*,transmissions,current_h_freq,physical_tti):
            if (self.tape is not tape or transmissions is not tape.slots[physical_tti][1]
                    or current_h_freq.radio.seed!=particle):
                raise ValueError('Hypothetical prefix cache identity mismatch')
            key=particle,physical_tti
            if key in self.entries:
                self.hits+=1
                self.entries.move_to_end(key)
                return self.entries[key][0]
            self.misses+=1
            value=decode_coupled_frozen_plans(transmissions=transmissions,
                current_h_freq=current_h_freq,physical_tti=physical_tti)
            size=256+tensor_bytes(value)
            while self.entries and (self.bytes+size>self.limit or len(self.entries)>=4096):
                self.bytes-=self.entries.popitem(last=False)[1][1]
            if size<=self.limit:
                self.entries[key]=(value,size)
                self.bytes+=size
            return value
        return decode
