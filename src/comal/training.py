from itertools import product
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits


def fit_judge(model, features, preferences, splits, checkpoint, *,
              batch_size=64, lr=1e-3, weight_decay=1e-4, max_epochs=50, patience=5):
    """Fit on train prompts and restore the lowest validation BCE checkpoint."""
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    device = features.device
    train = torch.as_tensor(splits["train"], device=device)
    validation = torch.as_tensor(splits["validation"], device=device)
    i, j = torch.triu_indices(4, 4, offset=1, device=device)

    def run_epoch(indices, training):
        model.train(training)
        total = torch.zeros((), device=device)
        with torch.set_grad_enabled(training):
            for ids in indices.split(batch_size):
                logits = model(features[ids])[:, i, j]
                targets = preferences[ids][:, i, j]
                loss = binary_cross_entropy_with_logits(logits, targets)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                total += loss.detach() * len(ids)
        return total.item() / len(indices)

    history = {"train": [], "validation": []}
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        order = train[torch.randperm(len(train), device=device)]
        history["train"].append(run_epoch(order, training=True))
        val_loss = run_epoch(validation, training=False)
        history["validation"].append(val_loss)
        if val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best_epoch >= patience:
            break

    if not best_epoch:
        raise RuntimeError("No valid validation loss")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    return history


def search_judge(architecture, features, targets, splits, folder, widths, rates, seed=42, dropouts=(0.2,)):
    """Select by validation BCE only. Keep the best epoch of each trial."""
    trials = []
    for hidden, lr, dropout in product(widths, rates, dropouts):
        torch.manual_seed(seed)
        model = architecture(input_size=features.shape[-1], hidden=hidden, dropout=dropout).to(features.device)
        path = Path(folder) / f"{hidden[0]}_{hidden[1]}_lr{lr}_drop{dropout}.pt"
        history = fit_judge(model, features, targets, splits, path, lr=lr)
        loss = min(history["validation"])
        trials.append(dict(hidden=hidden, dropout=dropout, lr=lr, history=history, loss=loss, path=path))
    best = min(trials, key=lambda trial: trial["loss"])
    state = torch.load(best["path"], map_location="cpu", weights_only=True)
    checkpoint = dict(input_size=features.shape[-1], hidden=best["hidden"],
                      dropout=best["dropout"], lr=best["lr"], state=state)
    torch.save(checkpoint, Path(folder) / "best.pt")
    return trials


@torch.no_grad()
def policy_targets(log_policy, log_ref, preferences, eta, tau):
    """One regularized MWU update per prompt, with no gradient through targets."""
    rates = torch.einsum("nij,nj->ni", preferences, log_policy.exp())
    gradient = rates - tau * (log_policy - log_ref)
    return (log_policy + eta * gradient).softmax(dim=-1)


def fit_policy(model, features, preferences, K, *, steps=40, eta=0.3, tau=0.1,
               batch_size=256, lr=3e-4):
    """Yield the policy after each epoch. Both inputs contain only training rows."""
    if K < 1:
        raise ValueError("K must be positive")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for step in range(steps):
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(batch) for batch in features.split(batch_size)])
            log_policy = logits.log_softmax(dim=1)
            if step % K == 0:
                log_ref = log_policy
            targets = policy_targets(log_policy, log_ref, preferences, eta, tau)

        model.train()
        order = torch.randperm(len(features), device=features.device)
        for ids in order.split(batch_size):
            loss = torch.nn.functional.cross_entropy(model(features[ids]), targets[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        yield model


def search_policy(x_train, sources, x_val, validation_game, widths, rates, batches,
                  *, K=5, steps=40, eta=0.3, tau=0.1, seed=42):
    """Rank shared settings by the mean final validation gap across training sources."""
    from .policies import NeuralPolicy

    trials = []
    for hidden, lr, batch_size in product(widths, rates, batches):
        gaps = {}
        for name, targets in sources.items():
            torch.manual_seed(seed)
            policy = NeuralPolicy(x_train.shape[-1], hidden).to(x_train.device)
            for _ in fit_policy(policy, x_train, targets, K, steps=steps, eta=eta,
                                tau=tau, lr=lr, batch_size=batch_size):
                pass
            gaps[name] = float(validation_game.exploitability(policy.predict(x_val)))
        trials.append(dict(hidden=hidden, lr=lr, batch_size=batch_size, gaps=gaps,
                           mean=sum(gaps.values()) / len(gaps)))
    return sorted(trials, key=lambda trial: trial["mean"])
