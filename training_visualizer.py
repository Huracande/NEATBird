from __future__ import annotations

import csv
import time
from typing import Dict, Optional
from threading import Lock

try:
    # neat-python 0.92
    from neat.reporting import BaseReporter
except Exception:
    # Fallback: allow importing this module even if neat isn't installed yet.
    BaseReporter = object  # type: ignore


class CSVReporter(BaseReporter):
    def __init__(self, csv_path: str = "neat_training.csv"):
        super().__init__()
        self.csv_path = csv_path
        self._lock = Lock()
        self.current_generation: int = 0
        self._t0 = time.time()
        self.latest: Dict[str, float] = {
            "gen": 0,
            "pop_size": 0,
            "species": 0,
            "best_fitness": float("nan"),
            "avg_fitness": float("nan"),
            "stdev_fitness": float("nan"),
            "elapsed_sec": 0.0,
        }
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["gen", "pop_size", "species", "best_fitness", "avg_fitness", "stdev_fitness", "elapsed_sec"])

    def start_generation(self, generation: int) -> None:
        with self._lock:
            self.current_generation = generation
            self.latest["gen"] = generation

    def post_evaluate(self, config, population, species, best_genome) -> None:  # type: ignore[override]
        # Compute stats from the just-evaluated population.
        fits = [g.fitness for _, g in population.items() if g.fitness is not None]
        pop_size = len(population)
        species_count = len(species.species) if hasattr(species, "species") else len(species)
        if fits:
            avg = sum(fits) / len(fits)
            mean = avg
            var = sum((x - mean) ** 2 for x in fits) / len(fits)
            stdev = var ** 0.5
            best = max(fits)
        else:
            avg = float("nan")
            stdev = float("nan")
            best = float("nan")

        elapsed = time.time() - self._t0
        row = [self.current_generation, pop_size, species_count, best, avg, stdev, elapsed]

        with self._lock:
            self.latest.update({
                "pop_size": pop_size,
                "species": species_count,
                "best_fitness": best,
                "avg_fitness": avg,
                "stdev_fitness": stdev,
                "elapsed_sec": elapsed,
            })
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)


class Overlay:
    def __init__(self, reporter: CSVReporter, font_name: Optional[str] = None, font_size: int = 22, margin: int = 10):
        self.reporter = reporter
        self.font_name = font_name
        self.font_size = font_size
        self.margin = margin
        self._alive = 0

        self._pygame = None

    def set_alive(self, n_alive: int) -> None:
        self._alive = int(n_alive)

    def _get_font(self):
        if self._pygame is None:
            import pygame  # lazy import
            self._pygame = pygame
        pygame = self._pygame
        if not pygame.font.get_init():
            pygame.font.init()
        return pygame.font.SysFont(self.font_name, self.font_size)

    def draw(self, surface) -> None:
        """
        Render a small translucent box with a few key stats.
        """
        if self._pygame is None:
            import pygame  # lazy import
            self._pygame = pygame
        pygame = self._pygame

        latest = dict(self.reporter.latest)

        lines = [
            f"Gen:        {int(latest.get('gen', 0))}",
            f"Alive:      {self._alive}",
            f"Best fit:   {latest.get('best_fitness', float('nan')):.3f}" if latest.get('best_fitness') == latest.get('best_fitness') else "Best fit:   -",
            f"Avg fit:    {latest.get('avg_fitness', float('nan')):.3f}" if latest.get('avg_fitness') == latest.get('avg_fitness') else "Avg fit:    -",
            f"Species:    {int(latest.get('species', 0))}",
            f"Pop size:   {int(latest.get('pop_size', 0))}",
        ]

        font = self._get_font()
        padding = 8
        text_surfs = [font.render(t, True, (255, 255, 255)) for t in lines]
        w = max(s.get_width() for s in text_surfs) + padding * 2
        h = sum(s.get_height() for s in text_surfs) + padding * (len(text_surfs) + 1)

        box = pygame.Surface((w, h), pygame.SRCALPHA)
        box.fill((0, 0, 0, 120))
        y = padding
        for s in text_surfs:
            box.blit(s, (padding, y))
            y += s.get_height() + padding

        surface.blit(box, (self.margin, self.margin))
