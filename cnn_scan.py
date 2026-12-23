"""Run the final scratch detector on one local photo."""
import argparse
import json
from pathlib import Path
import torch
from cnn_data import frame, ROOT
from cnn_train import FaceCNN, PLAN
from cnn_eval import decode
from dataset import decode as load
from app import draw, cv2


@torch.inference_mode()
def scan(photo, output=None, threshold=.5):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(ROOT/'face.pt',map_location='cpu',weights_only=True)
    if ck['epoch']!=PLAN['epochs'] or ck['plan']!=PLAN:
        raise ValueError('Need completed 112-epoch model')
    net = FaceCNN()
    net.load_state_dict(ck['model'])
    net.to(device).eval()
    raw = photo.read_bytes()
    im,t,_ = frame(raw)
    x = torch.tensor(im,device=device).float()/127.5-1
    row = net(x.permute(2,0,1).unsqueeze(0))[0]
    row[...,0].sigmoid_()
    results = []
    for x,y,w,h,score in decode(row.cpu().numpy(),t):
        if score>=threshold:
            results.append(dict(box_xyxy=list(map(round,[x,y,x+w,y+h])),detection=float(score)))
    if output:
        if output.exists() or output.suffix.lower() not in ('.png','.jpg','.jpeg'):
            raise ValueError('Choose a new .png or .jpg output path')
        canvas = draw(load(raw),results)
        ok, data = cv2.imencode(output.suffix,canvas)
        if not ok:
            raise ValueError('Cannot encode output')
        with output.open('xb') as f:
            f.write(data.tobytes())
    return results


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('photo',type=Path)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    print(json.dumps(scan(args.photo,args.out),indent=2))
