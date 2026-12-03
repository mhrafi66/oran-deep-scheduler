"""Physical-world clocks used by native learners. Only real transitions advance them."""
from dataclasses import dataclass
import torch


@dataclass
class MPOClock:
    collected:int=0
    updates:int=0
    warm:int=4096
    batch:int=32

    def append(self,entry,replay,trainer,duals,generator):
        if min(self.warm,self.batch)<1 or replay.capacity<self.warm:
            raise ValueError('Illegal MPO warm-fill or replay bound')
        replay.append(entry)
        self.collected+=1
        if self.collected<=self.warm or (self.collected-self.warm)%self.batch:
            return []
        results=[]
        for _ in range(self.batch):
            results.append(trainer.update(replay.sample(self.batch,generator),duals))
            self.updates+=1
        return results

    def validate(self):
        expected=max(0,self.collected-self.warm)//self.batch*self.batch
        if self.updates!=expected:raise ValueError('Inconsistent completed MPO clock')


def world_batches(count,batch_size,generator):
    if count<1 or batch_size<1:raise ValueError('Invalid physical world batch')
    order=torch.randperm(count,generator=generator).tolist()
    return [order[i:i+batch_size] for i in range(0,len(order),batch_size)]
