"""Directed GraphSAGE and monthly event-driven TGN regressors.

GraphSAGE follows Hamilton et al. (arXiv:1706.02216). TGN follows Rossi et
al. (arXiv:2006.10637v3) and the architecture in twitter-research/tgn at
d55bbe678acabb9fc3879c408fd1f2e15919667c. Both use native PyTorch.
"""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F


NEIGHBOR_LIMIT = 10
CHECKPOINT_PROTOCOL = 1


def _mean_neighbors(x, sender, recipient, degree):
    aggregate = x.new_zeros(x.shape)
    aggregate.index_add_(0, recipient, x[sender])
    return aggregate / degree[:, None]


class DirectedSAGE(nn.Module):
    """Transform self, incoming citing papers, and outgoing references separately."""

    def __init__(self, inputs, width):
        super().__init__()
        self.combine = nn.Linear(3 * inputs, width)

    def forward(self, x, graph):
        source, target, in_degree, out_degree = graph
        incoming = _mean_neighbors(x, source, target, in_degree)
        outgoing = _mean_neighbors(x, target, source, out_degree)
        return self.combine(torch.cat((x, incoming, outgoing), dim=1))


class GraphSAGE(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.layer1 = DirectedSAGE(inputs, width)
        self.layer2 = DirectedSAGE(width, width)
        self.readout = nn.Linear(width, 1)
        nn.init.constant_(self.readout.bias, -1.5)

    def forward(self, x, graph):
        hidden = F.dropout(F.relu(self.layer1(x, graph)), p=0.1, training=self.training)
        hidden = F.relu(self.layer2(hidden, graph))
        return F.softplus(self.readout(hidden).squeeze(-1))


class TimeEncoder(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.frequency = nn.Parameter(10.0 ** torch.linspace(0.0, -9.0, dimension))
        self.phase = nn.Parameter(torch.zeros(dimension))

    def forward(self, delta):
        return torch.cos(delta[:, None] * self.frequency + self.phase)


@dataclass(frozen=True)
class Events:
    source: torch.Tensor
    target: torch.Tensor
    touched: torch.Tensor
    recipient_index: torch.Tensor
    event_count: torch.Tensor


@dataclass(frozen=True)
class Neighbors:
    recipient: torch.Tensor
    sender: torch.Tensor
    age: torch.Tensor
    direction: torch.Tensor


class TGN(nn.Module):
    """Learnable memory messages, GRU updates, time encoding, and temporal attention."""

    def __init__(self, inputs, width):
        super().__init__()
        self.width = width
        time_dim = 16
        self.time = TimeEncoder(time_dim)
        self.message = nn.Sequential(
            nn.Linear(2 * width + time_dim + 1, width), nn.Tanh()
        )
        self.update = nn.GRUCell(width, width)
        self.query = nn.Linear(width + time_dim, width)
        self.key = nn.Linear(width + time_dim + 1, width)
        self.value = nn.Linear(width + time_dim + 1, width)
        self.embed = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(inputs + width, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.constant_(self.readout[-1].bias, -1.5)

    def reset(self, nodes, device):
        memory = torch.zeros((nodes, self.width), device=device)
        last = torch.full((nodes,), -1, dtype=torch.long, device=device)
        return memory, last

    def observe(self, state, events, month):
        memory, last = state
        if len(events.source) == 0:
            return state

        recipients = torch.cat((events.source, events.target))
        actors = torch.cat((events.target, events.source))
        elapsed = month - last[recipients]
        elapsed = torch.where(last[recipients] < 0, 0, elapsed).to(memory.dtype)
        direction = torch.cat((memory.new_ones(len(events.source)), -memory.new_ones(len(events.source))))
        contents = torch.cat(
            (memory[recipients], memory[actors], self.time(elapsed), direction[:, None]), dim=1
        )
        messages = self.message(contents)
        # Every event in the month reads pre-update memory. The node updates
        # are committed jointly after commutative mean aggregation.
        average = messages.new_zeros((len(events.touched), self.width))
        average.index_add_(0, events.recipient_index, messages)
        average = average / events.event_count[:, None]
        memory = memory.index_copy(0, events.touched, self.update(average, memory[events.touched]))
        return memory, last.index_fill(0, events.touched, month)

    def forward(self, x, state, neighbors):
        memory = state[0]
        current = memory[: len(x)]
        aggregate = torch.zeros_like(current)
        if len(neighbors.sender):
            current_time = self.time(current.new_zeros(len(current)))
            query = self.query(torch.cat((current, current_time), dim=1))
            features = torch.cat(
                (memory[neighbors.sender], self.time(neighbors.age), neighbors.direction[:, None]),
                dim=1,
            )
            keys = self.key(features)
            values = self.value(features)
            recipient = neighbors.recipient
            logits = (query[recipient] * keys).sum(dim=1) / (self.width**0.5)
            # The max is a numerical shift and may be treated as constant in backprop.
            top = logits.new_full((len(x),), -torch.inf)
            top.scatter_reduce_(0, recipient, logits.detach(), reduce="amax")
            weight = torch.exp(logits - top[recipient])
            total = weight.new_zeros(len(x))
            total.index_add_(0, recipient, weight)
            normalized = weight / total[recipient]
            aggregate.index_add_(0, recipient, normalized[:, None] * values)
        embedded = self.embed(torch.cat((current, aggregate), dim=1))
        return F.softplus(self.readout(torch.cat((x, embedded), dim=1)).squeeze(-1))


def _event_key(dataset, month, id_sender, id_recipient, direction):
    """Fixed label-independent sampling key for neighbors tied on time."""
    key = json.dumps([0, "tgn", dataset, month, id_sender, id_recipient, direction], separators=(",", ":"))
    return sha256(key.encode("utf-8")).digest()


class NeuralInputs:
    def __init__(self, data, method, device):
        self.data = data
        self.device = device
        self.features = {}
        self.labels = {}
        self.graphs = {}
        self.events = []
        self.neighbors = {}
        if method == "TGN":
            self._prepare_events()

    def _tensor(self, value, dtype=torch.long):
        return torch.as_tensor(value, dtype=dtype, device=self.device)

    def x(self, origin):
        if origin not in self.features:
            self.features[origin] = self._tensor(self.data.features(origin), torch.float32)
        return self.features[origin]

    def z(self, origin):
        if origin not in (*self.data.train, *self.data.val):
            raise ValueError("test labels must not be loaded by a neural model")
        if origin not in self.labels:
            self.labels[origin] = self._tensor(np.log1p(self.data.labels(origin)[1]), torch.float32)
        return self.labels[origin]

    def graph(self, origin):
        if origin not in self.graphs:
            source, target = self.data.edges(origin)
            size = int(self.data.counts[origin])
            in_degree = np.maximum(1, np.bincount(target, minlength=size))
            out_degree = np.maximum(1, np.bincount(source, minlength=size))
            self.graphs[origin] = (
                self._tensor(source),
                self._tensor(target),
                self._tensor(in_degree, torch.float32),
                self._tensor(out_degree, torch.float32),
            )
        return self.graphs[origin]

    def _prepare_events(self):
        origins = set(self.data.train) | set(self.data.val) | set(self.data.test)
        last_origin = max(origins)
        self.nodes = int(self.data.counts[last_origin])
        source, target = self.data.edges(last_origin)
        try:
            visible_ids = self.data.ids[:self.nodes].tolist()
        except AttributeError:
            visible_ids = list(self.data.ids[:self.nodes])
        end_by_month = np.searchsorted(self.data.birth[source], np.arange(last_origin + 1), side="right")
        history = [deque(maxlen=NEIGHBOR_LIMIT) for _ in range(self.nodes)]
        previous = 0
        for month, end in enumerate(end_by_month):
            month_source = source[previous:end]
            month_target = target[previous:end]
            order = np.lexsort((month_target, month_source))
            month_source = month_source[order]
            month_target = month_target[order]
            recipients = np.concatenate((month_source, month_target))
            touched, inverse, event_count = np.unique(
                recipients, return_inverse=True, return_counts=True
            )
            self.events.append(Events(
                self._tensor(month_source),
                self._tensor(month_target),
                self._tensor(touched),
                self._tensor(inverse),
                self._tensor(event_count, torch.float32),
            ))
            tied = []
            for citing, cited in zip(month_source.tolist(), month_target.tolist()):
                for actor, recipient, direction in ((cited, citing, 1), (citing, cited, -1)):
                    key = _event_key(
                        self.data.dataset, month, visible_ids[actor], visible_ids[recipient], direction
                    )
                    tied.append((key, actor, recipient, direction))
            # New months displace old months. At a tie, the lowest hashes are
            # appended last, so they survive rightward truncation of the deque.
            for _, actor, recipient, direction in sorted(tied, reverse=True):
                history[recipient].append((actor, month, direction))
            if month in origins:
                query_size = int(self.data.counts[month])
                outward = [
                    (node, actor, month - observed, direction)
                    for node in range(query_size)
                    for actor, observed, direction in history[node]
                ]
                array = np.asarray(outward, dtype=np.int64).reshape(-1, 4)
                self.neighbors[month] = Neighbors(
                    self._tensor(array[:, 0]),
                    self._tensor(array[:, 1]),
                    self._tensor(array[:, 2], torch.float32),
                    self._tensor(array[:, 3], torch.float32),
                )
            previous = end


def _outputs(model, method, inputs, origins):
    if method == "GraphSAGE":
        for origin in origins:
            yield origin, model(inputs.x(origin), inputs.graph(origin))
        return

    requested = set(origins)
    # State exists only inside a replay and starts at the first observed month.
    state = model.reset(inputs.nodes, inputs.device)
    for month in range(max(requested) + 1):
        if month in requested:
            state = model.observe(state, inputs.events[month], month)
            yield month, model(inputs.x(month), state, inputs.neighbors[month])
        else:
            with torch.no_grad():
                state = model.observe(state, inputs.events[month], month)
        # Backpropagate through the supervised month's messages and memory
        # updates, with month-boundary truncated backpropagation.
        state = (state[0].detach(), state[1])


def _save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _checkpoint(model):
    return {name: parameter.detach().cpu().clone() for name, parameter in model.state_dict().items()}


def _epoch(model, method, inputs, data, optimizer):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    count = len(data.train)
    losses = []
    for origin, prediction in _outputs(model, method, inputs, sorted(data.train)):
        loss = F.mse_loss(prediction, inputs.z(origin))
        (loss / count).backward()
        losses.append(loss.detach())
    optimizer.step()
    return torch.stack(losses).mean().item()


@torch.no_grad()
def _validation_mse(model, method, data, inputs):
    model.eval()
    losses = [
        F.mse_loss(prediction, inputs.z(origin))
        for origin, prediction in _outputs(model, method, inputs, sorted(data.val))
    ]
    return torch.stack(losses).mean().item()


def _spec(cfg):
    if cfg["profile"] == "local_quick":
        return [(32, 0.001)], 30, 5
    selected = cfg.get("neural_selected")
    if selected is not None:
        return [(selected["width"], selected["lr"])], 100, 10
    return [(width, rate) for width in (32, 64) for rate in (0.001, 0.003)], 100, 10


def _resource_info(device):
    return {
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "cuda_peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
        ),
    }


def run(method, data, cfg, seed, output: Path, check, profile_only=False):
    """Fit or resume a neural method. Return per-origin predictions on the Y scale."""
    if method not in {"GraphSAGE", "TGN"}:
        raise ValueError(f"unsupported neural method: {method}")
    if not data.train or not data.val or not data.test:
        raise ValueError("neural training requires eligible training, validation, and test origins")
    check()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.get("device", "cpu"))
    torch.set_num_threads(cfg.get("threads", 4))
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    architectures = {"GraphSAGE": GraphSAGE, "TGN": TGN}
    before_inputs = perf_counter()
    inputs = NeuralInputs(data, method, device)
    input_width = inputs.x(data.train[0]).shape[1]
    _sync(device)
    prepare_seconds = perf_counter() - before_inputs
    candidates, max_epochs, patience = _spec(cfg)
    searches = []
    winning = None
    best_global = float("inf")

    for width, rate in candidates:
        check()
        torch.manual_seed(seed)
        model = architectures[method](input_width, width).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=rate)
        path = output / f"width{width}_lr{rate:g}.pt"
        scope = {
            "protocol": CHECKPOINT_PROTOCOL,
            "method": method,
            "dataset": data.dataset,
            "profile": cfg["profile"],
            "L": cfg["L"],
            "H": cfg["H"],
            "graph_gamma": cfg["graph_gamma"],
            "seed": seed,
            "train": list(map(int, data.train)),
            "validation": list(map(int, data.val)),
            "test": list(map(int, data.test)),
            "width": width,
            "lr": rate,
            "device": str(device),
        }
        history = []
        best_state = None
        stale = 0
        best = float("inf")
        best_epoch = 0
        if path.is_file():
            progress = torch.load(path, weights_only=True, map_location="cpu")
            if progress["scope"] != scope:
                raise ValueError(f"checkpoint configuration differs from current run: {path}")
            model.load_state_dict(progress["model"])
            optimizer.load_state_dict(progress["optimizer"])
            history, best_state = progress["history"], progress["best_state"]
            stale, best, best_epoch = progress["stale"], progress["best"], progress["best_epoch"]

        limit = 1 if profile_only else max_epochs
        for epoch in range(len(history) + 1, limit + 1):
            if stale >= patience:
                break
            check()
            # Seed dropout from the epoch so interruption does not alter the run.
            torch.manual_seed(seed + epoch)
            before = perf_counter()
            train_loss = _epoch(model, method, inputs, data, optimizer)
            _sync(device)
            train_seconds = perf_counter() - before
            before = perf_counter()
            validation_loss = _validation_mse(model, method, data, inputs)
            _sync(device)
            validation_seconds = perf_counter() - before
            if not np.isfinite(train_loss) or not np.isfinite(validation_loss):
                raise ArithmeticError(f"{method} produced non-finite training or validation loss")
            if validation_loss < best:
                best, best_epoch = validation_loss, epoch
                best_state = _checkpoint(model)
                stale = 0
            else:
                stale += 1
            history.append({
                "epoch": epoch,
                "train_MSE": train_loss,
                "validation_MSE": validation_loss,
                "train_seconds": train_seconds,
                "validation_seconds": validation_seconds,
                **_resource_info(device),
            })
            _save(path, {
                "scope": scope,
                "model": _checkpoint(model),
                "optimizer": optimizer.state_dict(),
                "best_state": best_state,
                "history": history,
                "best": best,
                "best_epoch": best_epoch,
                "stale": stale,
            })

        entry = {"width": width, "lr": rate, "validation_MSE": best, "best_epoch": best_epoch}
        if profile_only:
            measured = history[0]
            epoch_seconds = measured["train_seconds"] + measured["validation_seconds"]
            result = {
                "method": method,
                "device": str(device),
                "prepare_seconds": prepare_seconds,
                "representative_epoch": measured,
                "estimated_remaining_fit_seconds_range": [
                    epoch_seconds * max(0, patience - 1),
                    epoch_seconds * (max_epochs - 1),
                ],
                "estimate_excludes": ["reporting", "other methods", "test inference", "checkpoint I/O"],
                "reused_checkpoint": str(path),
                **entry,
            }
            _json(output / "timing_gate.json", result)
            return result

        searches.append({**entry, "epochs": history, "checkpoint": path.name})
        if best < best_global:
            winning = (entry, best_state)
            best_global = best
        print(f"{data.dataset} {method} seed={seed} width={width} lr={rate} epochs={len(history)} val_mse={best:.6g}", flush=True)

    check()
    selected, weights = winning
    model = architectures[method](input_width, selected["width"]).to(device)
    model.load_state_dict(weights)
    model.eval()
    before = perf_counter()
    predictions = {}
    with torch.no_grad():
        for origin, z_hat in _outputs(model, method, inputs, sorted(data.test)):
            predictions[origin] = np.expm1(z_hat.cpu().numpy().astype(np.float64))
    _sync(device)
    inference_seconds = perf_counter() - before
    _json(output / "search.json", {
        "selected": selected,
        "search": searches,
        "selection_metric": "equal-origin validation MSE in log1p(Y) space",
        "readout": "softplus log-future-importance",
        "optimizer": "Adam with exact equal-origin mean gradient and one step per epoch",
        "method": method,
        "max_epochs": max_epochs,
        "patience": patience,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "prepare_seconds": prepare_seconds,
        "inference_seconds": inference_seconds,
        "tgn_neighbor_limit": NEIGHBOR_LIMIT if method == "TGN" else None,
        "tgn_reference_commit": (
            "d55bbe678acabb9fc3879c408fd1f2e15919667c" if method == "TGN" else None
        ),
        **_resource_info(device),
    })
    return predictions
