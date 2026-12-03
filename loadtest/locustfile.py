"""Locust user: request recommendations for random known users, with 2% unknown (cold-start) ids."""
import os
import random

from locust import FastHttpUser, constant, task

N_USERS = int(os.environ.get("N_USERS", "6040"))


class Recommender(FastHttpUser):
    wait_time = constant(0)  # closed loop: each simulated user sends its next request immediately

    @task
    def recommend(self):
        uid = random.randrange(N_USERS) if random.random() > 0.02 else N_USERS + random.randrange(1000)
        self.client.get(f"/recommend/{uid}?n=10", name="/recommend/[user_id]")
