"""Online masked image reconstruction. The observer never loads learner weights."""

from collections import deque
from pathlib import Path
import queue
import threading

import cv2
import torch
from torch import nn


def network():
    return nn.Sequential(
        nn.Conv2d(4, 16, 5, 2, 2),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.ReLU(),
        nn.ConvTranspose2d(32, 16, 4, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(16, 3, 4, 2, 1),
        nn.Sigmoid(),
    )


class Learner:
    def __init__(self, path, game_id, demo, device, resume=False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.game_id, self.demo, self.device = game_id, demo, device
        self.pending = queue.Queue(8)
        self.buffer = deque(maxlen=128)
        self.last = -float("inf")
        self.stats = dict(
            training_steps=0, training_samples=0, training_drops=0, masked_loss=None
        )
        self.done = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.run, name="masked-training")
        if resume:
            self.saved = torch.load(self.path, map_location="cpu", weights_only=True)
            if self.saved["format"] != "masked-v1" or self.saved["demo"] != demo:
                raise ValueError("Incompatible checkpoint or mixed demo and real data")
            self.stats.update(
                training_steps=self.saved["steps"],
                training_samples=self.saved["samples"],
            )
        else:
            if self.path.exists():
                raise FileExistsError(self.path)
            self.saved = None

    def offer(self, image, now):
        if now - self.last < 0.5:
            return
        self.last = now
        try:
            self.pending.put_nowait(
                cv2.resize(image, (160, 96), interpolation=cv2.INTER_AREA)
            )
        except queue.Full:
            self.stats["training_drops"] += 1

    def save(self):
        temp = self.path.with_name(self.path.name + ".partial")
        torch.save(
            dict(
                format="masked-v1",
                demo=self.demo,
                games=self.games,
                steps=self.stats["training_steps"],
                samples=self.stats["training_samples"],
                model=self.model.state_dict(),
                optimizer=self.optimizer.state_dict(),
            ),
            temp,
        )
        temp.replace(self.path)

    def run(self):
        try:
            self.model = network().to(self.device)
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
            self.games = []
            if self.saved:
                self.model.load_state_dict(self.saved["model"])
                self.optimizer.load_state_dict(self.saved["optimizer"])
                self.games = self.saved["games"]
            if self.game_id not in self.games:
                self.games.append(self.game_id)
            while not self.done.is_set() or not self.pending.empty():
                try:
                    image = self.pending.get(timeout=0.1)
                except queue.Empty:
                    continue
                self.buffer.append(torch.from_numpy(image).permute(2, 0, 1))
                indices = torch.randperm(len(self.buffer))[:3].tolist()
                batch = torch.stack(
                    [self.buffer[-1]]
                    + [self.buffer[i] for i in indices if i != len(self.buffer) - 1]
                )
                x = batch.to(self.device, dtype=torch.float32) / 255
                mask = (torch.rand(len(x), 1, 12, 20, device=self.device) < 0.4).float()
                mask = nn.functional.interpolate(mask, scale_factor=8)
                prediction = self.model(torch.cat([x * (1 - mask), mask], dim=1))
                loss = ((prediction - x).square() * mask).sum() / (
                    3 * mask.sum().clamp_min(1)
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                self.stats["masked_loss"] = loss.item()
                self.stats["training_samples"] += 1
                self.stats["training_steps"] += 1
                if self.stats["training_steps"] % 30 == 1:
                    self.save()
            if self.buffer:
                self.save()
        except Exception as exc:
            self.error = exc

    def close(self):
        self.done.set()
        self.thread.join()
        if self.error:
            raise RuntimeError("Online training failed") from self.error
