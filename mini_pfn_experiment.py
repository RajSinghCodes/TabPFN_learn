import argparse
import numpy as np
import torch
from torch import nn
from sklearn.tree import DecisionTreeClassifier

THRESHOLDS = torch.tensor([2, 4, 6, 8])

def make_tasks(batch, n, m=4, ood=False, generator=None):
    x = torch.randint(1, 11, (batch, n+m), generator=generator)
    if ood:
        flip = torch.randint(0, 2, (batch, 1), generator=generator)
        y = (x % 2) ^ flip
    else:
        t = THRESHOLDS[torch.randint(0, 4, (batch, 1), generator=generator)]
        y = (x > t).long()
    return x[:, :n], y[:, :n], x[:, n:], y[:, n:]

def exact_bayes(xc, yc, xq):
    fits = ((xc[..., None] > THRESHOLDS).long() == yc[..., None]).all(dim=1)
    votes = (xq[..., None] > THRESHOLDS).float()
    count = fits.sum(dim=-1, keepdim=True)
    p = (votes * fits[:, None, :]).sum(-1) / count.clamp_min(1)
    return p.masked_fill(count == 0, float('nan'))

class MiniPFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_encoder = nn.Linear(1, 32)
        self.y_encoder = nn.Embedding(2, 32)
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.decoder = nn.Linear(32, 1)

    def forward(self, xc, yc, xq):
        n, m = xc.shape[1], xq.shape[1]
        c = self.x_encoder((xc.float()/10).unsqueeze(-1)) + self.y_encoder(yc)
        q = self.x_encoder((xq.float()/10).unsqueeze(-1))
        mask = torch.zeros(n+m, n+m, dtype=torch.bool, device=xc.device)
        mask[:, n:] = True
        h = self.encoder(torch.cat([c, q], dim=1), mask=mask)
        return self.decoder(h[:, n:]).squeeze(-1)

def train(model, steps):
    rng = torch.Generator().manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    model.train()
    for step in range(1, steps+1):
        n = int(torch.randint(2, 9, (1,), generator=rng))
        xc, yc, xq, yq = make_tasks(64, n, generator=rng)
        loss = nn.functional.binary_cross_entropy_with_logits(model(xc, yc, xq), yq.float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in {1, steps} or step % 250 == 0:
            print(f'Step {step}: batch loss {loss.item():.4f}', flush=True)

def tree_predict(xc, yc, xq):
    out = []
    for x, y, q in zip(xc.numpy(), yc.numpy(), xq.numpy()):
        tree = DecisionTreeClassifier(random_state=0).fit(x[:, None], y)
        probs = tree.predict_proba(q[:, None])
        out.append(probs[:, list(tree.classes_).index(1)] if 1 in tree.classes_ else np.zeros(len(q)))
    return torch.tensor(np.array(out), dtype=torch.float32)

def metrics(p, y, ref=None):
    p, y = p.flatten(), y.float().flatten()
    clipped = p.clamp(1e-6, 1-1e-6)
    accuracy = ((p >= 0.5) == y.bool()).float().mean().item()
    brier = ((p-y)**2).mean().item()
    logloss = nn.functional.binary_cross_entropy(clipped, y).item()
    mae = None if ref is None else (p-ref.flatten()).abs().mean().item()
    return accuracy, brier, logloss, mae

@torch.no_grad()
def evaluate(model, ood=False):
    rng = torch.Generator().manual_seed(987 if not ood else 654)
    model.eval()
    xc, yc, xq, yq = make_tasks(1000, 4, generator=rng, ood=ood)
    bayes = exact_bayes(xc, yc, xq)
    pfn = model(xc, yc, xq).sigmoid()
    tree = tree_predict(xc, yc, xq)
    print('\n' + ('OOD: alternating labels' if ood else 'In-prior: threshold tasks'))
    print('Model         accuracy    Brier    logloss   MAE to Bayes')
    for name, p in [('Exact Bayes', bayes), ('Tree', tree), ('MiniPFN', pfn)]:
        if ood and name == 'Exact Bayes':
            print(f'Exact Bayes: undefined on {torch.isnan(bayes[:,0]).float().mean().item():.1%} of contexts; no aggregate score')
            continue
        a,b,l,e = metrics(p, yq, None if ood else bayes)
        print(f'{name:12}  {a:8.2%}  {b:7.4f}  {l:8.4f}  {e if e is not None else "n/a"}')
    if not ood:
        print('Example context: [1,3,9,10] -> [0,0,1,1], query 5')
        xc1=torch.tensor([[1,3,9,10]]); yc1=torch.tensor([[0,0,1,1]]); xq1=torch.tensor([[5]])
        print('Exact Bayes:', exact_bayes(xc1,yc1,xq1).item(), 'MiniPFN:', model(xc1,yc1,xq1).sigmoid().item())

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=1000)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model=MiniPFN()
    train(model,args.steps)
    evaluate(model)
    evaluate(model,ood=True)
