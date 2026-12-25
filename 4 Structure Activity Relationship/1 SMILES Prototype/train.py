import argparse
import json
from hashlib import sha256
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from descriptor import ROOT, dataset, parse, tensors, split
from net import GCNNet


def train(surface=None, device='cuda', epochs=200, *, by_id=False):
    df, path, out = dataset(surface, by_id=by_id)
    out.mkdir(parents=True, exist_ok=True)
    mols = [parse(s) for s in df.SMILES]
    parts = split(mols)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x, adj = tensors(mols, device)
    y = torch.tensor(df.target_eV.values, dtype=torch.float32, device=device)
    tr, val = (torch.as_tensor(parts[k], device=device) for k in ('train','val'))
    model = GCNNet(x.shape[2], y[tr].mean(), y[tr].std()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0001)
    history, best = [], float('inf')
    for epoch in range(1, epochs+1):
        model.train()
        losses = []
        for ids in tr[torch.randperm(len(tr), device=device)].split(64):
            opt.zero_grad(set_to_none=True)
            loss = (model(x[ids], adj[ids])-y[ids]).square().mean()
            loss.backward()
            opt.step()
            losses.append(loss.detach()*len(ids))
        schedule.step()
        model.eval()
        with torch.no_grad():
            score = (model(x[val], adj[val])-y[val]).square().mean().item()
        if not np.isfinite(score):
            raise ValueError('Non-finite validation MSE')
        history.append(dict(epoch=epoch, train_mse=float(sum(losses)/len(tr)), val_mse=score))
        if score < best:
            best = score
            state = dict(epoch=epoch, features=x.shape[2], weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                         surface=surface, source=path.relative_to(ROOT).as_posix(), sha256=sha256(path.read_bytes()).hexdigest(),
                         numbers=df.number.tolist())
    model.load_state_dict(state['weights'])
    with torch.no_grad():
        p = model(x, adj).cpu().numpy()
    torch.save(state, out/'best.pt')
    pd.DataFrame(history).to_csv(out/'history.csv', index=False)
    df['split'] = ''
    for k, ids in parts.items():
        df.loc[ids,'split'] = k
    df['gcn_eV'] = p
    df['target_source'] = 'Exp07_prediction' if surface else 'historical_unverified'
    df.to_csv(out/'predictions.csv', index=False)
    t = parts['test']
    err = p[t]-df.target_eV.values[t]
    metrics = dict(surface=surface or 'prototype', target_source=df.target_source.iloc[0], best_epoch=state['epoch'],
                   **{k:len(v) for k,v in parts.items()}, r2=r2_score(df.target_eV.values[t], p[t]),
                   mae=np.abs(err).mean(), rmse=np.mean(err**2)**.5)
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(metrics, flush=True)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    train(device=parser.parse_args().device)
