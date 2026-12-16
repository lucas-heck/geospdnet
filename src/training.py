import random
import time

import numpy as np
import torch
from hydra.utils import instantiate


class CapturedBatch:
    """Keep inputs and gradients alive at the addresses used during capture."""

    def __init__(self, backward, parameters, x, y):
        self.x, self.y = torch.empty_like(x), torch.empty_like(y)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.loss = backward(self.x, self.y)
        self.grads = [(p, p.grad) for p in parameters]

    def replay(self, x, y, indices):
        torch.index_select(x, 0, indices, out=self.x)
        torch.index_select(y, 0, indices, out=self.y)
        # The final, smaller batch has its own graph and gradient storage.
        for parameter, grad in self.grads:
            parameter.grad = grad
        self.graph.replay()
        return self.loss


def seed_all(seed: int, deterministic: bool, num_threads: int) -> np.random.Generator:
    """Seed global RNGs and return the generator used for minibatch orders."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    torch.backends.cudnn.enabled = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = not deterministic
    torch.use_deterministic_algorithms(deterministic)
    return np.random.default_rng(seed)


def train_model(cfg, x, y, seed):
    """Train on aligned trials and return the fitted model and neural training time."""
    rng = seed_all(seed, cfg["deterministic"], cfg["num_threads"])
    model = instantiate(cfg["model"])
    if cfg["training"].get("method") == "classical":
        return model.fit(x.astype(np.float64), y), None
    if not cfg["cuda_graph"]:
        return train_neural(model, cfg, x, y, rng)

    import spdlearn_kernel as kernel

    # Warmup and capture must run on a side stream. Free graph pools between fits.
    stream = torch.cuda.Stream(device=cfg["device"])
    stream.wait_stream(torch.cuda.current_stream(cfg["device"]))
    with torch.cuda.stream(stream), kernel.use_backend():
        kernel.patch_model(model, force_cusolver_lu=True)
        model, elapsed = train_neural(model, cfg, x, y, rng, capture=True)
        stream.synchronize()
    torch.cuda.empty_cache()
    return model, elapsed


def train_neural(model, cfg, x, y, rng, capture=False):
    training, device = cfg["training"], cfg["device"]
    epochs, batch_size = training["epochs"], training["batch_size"]
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=training["scheduler_min_lr"]
    )
    orders = torch.as_tensor(
        np.stack([rng.permutation(len(y)) for _ in range(epochs)]), device=device
    )
    x_train = torch.as_tensor(x, device=device)
    y_train = torch.as_tensor(y, device=device)

    def backward(x, y):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip"])
        return loss

    graphs = {}
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for indices in orders[epoch].split(batch_size):
            # The first epoch warms up every batch shape with real training updates.
            if not capture or epoch == 0:
                loss = backward(x_train.index_select(0, indices), y_train.index_select(0, indices))
            else:
                size = len(indices)
                if size not in graphs:
                    graphs[size] = CapturedBatch(
                        backward, model.parameters(), x_train[:size], y_train[:size]
                    )
                loss = graphs[size].replay(x_train, y_train, indices)
            optimizer.step()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        scheduler.step()
    elapsed = time.perf_counter() - started

    if graphs:
        optimizer.zero_grad(set_to_none=True)
    return model.eval(), elapsed


@torch.no_grad()
def evaluate(model, alignment, test, cfg):
    """Predict before each unlabeled reference update."""

    def predict(x):
        if not isinstance(model, torch.nn.Module):
            return model.predict(x.astype(np.float64))
        batches = torch.as_tensor(x, device=cfg["device"]).split(cfg["training"]["batch_size"])
        return torch.cat([model(batch) for batch in batches]).argmax(1).cpu().numpy()

    eta = cfg["evaluation"]["alignment_eta"]
    online = []
    for trial in alignment.iter_online(test.x, test.sessions, eta):
        online.append(predict(trial[None])[0])
    fixed = predict(alignment.transform(test.x))
    return np.asarray(online), fixed
