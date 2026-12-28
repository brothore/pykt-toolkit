import json

import numpy as np
import torch
from torch import nn

from prepare import digest


class Questions(nn.Module):
    def __init__(self, d, folder, mode, hidden, freeze=False):
        super().__init__()
        n = len(json.loads((d / "map.json").read_text()))
        self.random = nn.Embedding(n, hidden)
        self.semantic = None
        if mode == "id":
            if freeze or folder is not None:
                raise ValueError("invalid ID configuration")
            return
        meta = json.loads((folder / "manifest.json").read_text())
        path = folder / "question_embeddings_overall.npy"
        if (
            meta["mode"] != mode
            or meta["map_hash"] != digest(d / "map.json")
            or meta["items_hash"] != digest(d / "items.json")
            or meta["sha256"] != digest(path)
        ):
            raise ValueError("semantic provenance mismatch")
        missing = json.loads((folder / "data/no_q.json").read_text())
        array = np.load(path, allow_pickle=False)
        if (
            array.shape != (n, 1024)
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError("invalid semantic table")
        expected = [
            q["id"]
            for q in json.loads((d / "items.json").read_text())
            if q.get("invalid")
        ]
        if (
            missing != expected
            or missing != np.flatnonzero(~array.any(1)).tolist()
            or len(missing) >= n
        ):
            raise ValueError("coverage mismatch")
        print("semantic coverage", n - len(missing), n, meta["qa"])
        self.register_buffer("missing", torch.from_numpy(~array.any(1)))
        self.semantic = nn.Embedding.from_pretrained(
            torch.from_numpy(array), freeze=freeze
        )
        self.proj = nn.Linear(1024, hidden)
        if "graph" in meta:
            graph = folder / "neighbors.npy"
            if freeze or digest(graph) != meta["graph"]:
                raise ValueError("invalid transfer setup")
            ids = np.load(graph, allow_pickle=False)
            if ids.shape != (n, 4) or ids.dtype != np.int64:
                raise ValueError("expected four neighbors")
            valid = array.any(1)
            links = ids[valid]
            if (
                np.any(ids[~valid] != -1)
                or np.any(links < 0)
                or np.any(links >= n)
                or not valid[links].all()
                or np.any(np.diff(np.sort(links, axis=1), axis=1) == 0)
                or np.any(links == np.flatnonzero(valid)[:, None])
            ):
                raise ValueError("invalid links")
            self.register_buffer(
                "neighbors", torch.from_numpy(ids.clip(min=0)), persistent=False
            )
            self.register_buffer(
                "initial", self.semantic.weight.detach().clone(), persistent=False
            )

    def representation(self, q):
        value = self.semantic(q)
        if hasattr(self, "neighbors"):
            # Only transfer updates. At initialization this term is identically zero.
            delta = self.semantic.weight - self.initial
            transfer = nn.functional.embedding(self.neighbors[q], delta).mean(-2)
            value = value + 0.5 * transfer
        return value

    def forward(self, q):
        if self.semantic is None:
            return self.random(q)
        return torch.where(
            self.missing[q, None], self.random(q), self.proj(self.representation(q))
        )


class Opera(nn.Module):
    def __init__(self, questions, name="dkt", h=64, drop=0.2, fusion="concat"):
        super().__init__()
        self.questions = questions
        self.name = name
        self.response = nn.Embedding(2, h)
        self.concat = fusion == "concat"
        if fusion not in ("concat", "add"):
            raise ValueError(fusion)
        self.adapter = (
            nn.Linear(2 * h, h) if self.concat and name != "dkt" else nn.Identity()
        )
        if name == "dkt":
            self.net = nn.LSTM(2 * h if self.concat else h, h, batch_first=True)
        elif name == "dkvmn":
            from pykt.models.dkvmn import DKVMN

            self.net = DKVMN(1, h, 32, drop)
            del self.net.k_emb_layer, self.net.v_emb_layer, self.net.p_layer
        elif name == "sakt":
            from pykt.models.sakt import Blocks

            self.net = Blocks(h, 4, drop)
            self.pos = nn.Embedding(200, h)
        elif name in ("akt", "simplekt"):
            if name == "akt":
                from pykt.models.akt import Architecture
            else:
                from pykt.models.simplekt import Architecture
            self.net = Architecture(
                1, 1, h, h // 4, h, 4, drop, 1, name, "qid" if name == "akt" else 200
            )
        else:
            raise ValueError(name)
        self.head = nn.Sequential(
            nn.Linear(2 * h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1)
        )

    def forward(self, q, r):
        k = self.questions(q)
        ans = self.response(r)
        x = self.adapter(torch.cat((k, ans), -1) if self.concat else k + ans)
        target = k[:, 1:]
        if self.name == "dkt":
            state = self.net(x[:, :-1])[0]
        elif self.name == "dkvmn":
            m = self.net
            weights = (k @ m.Mk.T).softmax(-1)
            mem = m.Mv0.unsqueeze(0)
            erase = m.e_layer(x).sigmoid()
            add = m.a_layer(x).tanh()
            reads = []
            for t in range(x.size(1) - 1):
                w = weights[:, t, :, None]
                mem = mem * (1 - w * erase[:, t, None]) + w * add[:, t, None]
                reads.append((mem * weights[:, t + 1, :, None]).sum(1))
            state = m.f_layer(torch.cat((torch.stack(reads, 1), target), -1)).tanh()
        elif self.name == "sakt":
            hist = x[:, :-1] + self.pos(torch.arange(q.shape[1] - 1, device=q.device))
            state = self.net(target, hist, hist)
        else:
            state = (self.net(k, x, None) if self.name == "akt" else self.net(k, x))[
                :, 1:
            ]
        return self.head(torch.cat((state, target), -1)).squeeze(-1)
