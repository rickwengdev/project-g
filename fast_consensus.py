"""Run the same six views with a shared upload and two CNN launches."""
import numpy as np
import torch
from consensus import Consensus


class FastConsensus(Consensus):
    def _forward(self,inputs):
        full,small=inputs.float().div_(127.5).sub_(1).unbind()
        early=torch.cat((full,full.flip(-1)))
        long=torch.cat((early,small,small.flip(-1)))
        out=self.model.net(long[:,None])
        other=self.early.net(early[:,None])
        result=torch.cat((out[:len(early)],other,out[len(early):]))
        result[...,0].sigmoid_()
        return result

    @torch.inference_mode()
    def forward_views(self,images,half):
        if not str(self.model.device).startswith('cuda'):
            return super().forward_views(images,half)
        inputs=torch.as_tensor(np.stack((images,half)),device=self.model.device)
        if len(images)==1:
            if not hasattr(self,'graph'):
                stream=torch.cuda.Stream(device=inputs.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._forward(inputs)
                torch.cuda.current_stream().wait_stream(stream)
                self.buffer=inputs
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    self.output=self._forward(self.buffer)
                self.graph=graph
            self.buffer.copy_(inputs)
            self.graph.replay()
            result=self.output
        else:
            result=self._forward(inputs)
        raw=result.cpu().numpy()
        if not np.isfinite(raw).all():
            raise ValueError('Non-finite output')
        return raw.reshape(6,len(images),-1,5)
