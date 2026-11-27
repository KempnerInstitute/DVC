"""Read numeric arrays in the authors' two archived session dictionaries without importing serialized classes.

Large numeric byte payloads are indexed by file position. Only requested arrays are read.
"""
import argparse
from dataclasses import dataclass
import io
import json
from pathlib import Path
import pickle
import struct

import fsspec
import numpy as np

FILES = {5: (49515417,10738910411), 6: (49514997,8564288623)}
ANIMALS = (3,4,7,11,12,13,14,15,17,18,19)


@dataclass(eq=False)
class Node:
    name: str
    args: tuple = ()
    state: object = None


@dataclass
class Payload:
    start: int
    size: int


class Index(pickle._Unpickler):
    def __init__(self, stream):
        super().__init__(stream)
        self.stream=stream

    def find_class(self, module, name):
        return Node(module+"."+name)

    def reduce(self):
        args=self.stack.pop()
        self.stack[-1]=Node("reduce",(self.stack[-1],args))

    def new(self):
        args=self.stack.pop()
        self.stack[-1]=Node("new",(self.stack[-1],args))

    def build(self):
        state=self.stack.pop()
        self.stack[-1].state=state

    def binary(self, width):
        size=int.from_bytes(self.read(width),"little")
        if size>=65536 and self._unframer.current_frame is None:
            start=self.stream.tell()
            self.stream.seek(size,1)
            self.append(Payload(start,size))
        else:
            self.append(self.read(size))

    def bytes4(self):
        self.binary(4)

    def bytes8(self):
        self.binary(8)

    def blocked(self):
        raise ValueError("Unsupported archived data operation")


Index.dispatch = pickle._Unpickler.dispatch.copy()
for opcode, handler in [(pickle.REDUCE,Index.reduce),(pickle.NEWOBJ,Index.new),(pickle.BUILD,Index.build),
                        (pickle.BINBYTES,Index.bytes4),(pickle.BINBYTES8,Index.bytes8)]:
    Index.dispatch[opcode[0]]=handler
for opcode in (pickle.EXT1,pickle.EXT2,pickle.EXT4,pickle.INST,pickle.OBJ,pickle.NEWOBJ_EX,
               pickle.PERSID,pickle.BINPERSID,pickle.NEXT_BUFFER):
    Index.dispatch[opcode[0]]=Index.blocked


def head(obj, depth=2):
    if isinstance(obj,Node):
        if depth==0:
            return obj.name
        return (obj.name,head(obj.args,depth-1),head(obj.state,depth-1))
    if isinstance(obj,dict):
        return ('dict',list(obj)[:16])
    if isinstance(obj,(tuple,list)):
        return (type(obj).__name__,len(obj),[head(v,depth-1) for v in obj[:5]]) if depth>0 else (type(obj).__name__,len(obj))
    if isinstance(obj,(Payload,bytes)):
        return ('bytes',obj.size if isinstance(obj,Payload) else len(obj))
    return str(obj)[:85]


def archive(day,local=None):
    fid,size=FILES[day]
    if local:
        f=Path(local).open('rb')
    else:
        f=fsspec.filesystem("http").open(f"https://ndownloader.figshare.com/files/{fid}",block_size=128*1024,
                                         cache_type="readahead",size=size)
    return f,Index(f).load()


def describe(day,local):
    f,d=archive(day,local)
    print('animals',list(d),flush=True)
    session=d['GCAMP11']['sess'].state
    print('session keys',list(session),flush=True)
    print('timeseries',[(k,head(v,3)) for k,v in session['timeseries'].items()][:14],flush=True)
    frame=session['vr_data'].state
    print('frame state',list(frame),flush=True)
    mgr=frame['_mgr']
    print('mgr',head(mgr,6),flush=True)
    print('start, teleport',head(session['trial_start_inds'],4),head(session['teleport_inds'],4) if 'teleport_inds' in session else '',flush=True)
    f.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("day",type=int)
    p.add_argument("--local")
    a=p.parse_args()
    describe(a.day,a.local)
