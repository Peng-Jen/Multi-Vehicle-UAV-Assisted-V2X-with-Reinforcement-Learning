from dataclasses import dataclass
import random

@dataclass
class Node:
    """Network node: BS or UAV."""
    x: float
    y: float
    z: float = 0.0  # BS: z=0, UAV: z>0

@dataclass
class Vehicle:
    """Vehicle moving along x-axis highway."""
    x: float
    y: float = 0.0
    speed: float = 20.0

    def step(self, dt: float, road_length: float):
        """Move forward; wrap around when exceeding road_length."""
        self.x += self.speed * dt
        if self.x > road_length:
            self.x -= road_length

    @staticmethod
    def random_vehicle(road_length: float, speed_min: float, speed_max: float, y: float = 0.0):
        x = random.uniform(0.0, road_length)
        speed = random.uniform(speed_min, speed_max)
        return Vehicle(x=x, y=y, speed=speed)
