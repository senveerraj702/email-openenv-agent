from models import Observation, Action, Reward
from tasks import tasks

class EmailEnv:
    def __init__(self, difficulty="easy"):
        self.data = tasks[difficulty]
        self.index = 0

    def reset(self):
        self.index = 0
        return Observation(email=self.data[self.index][0])

    def step(self, action: Action):
        correct = self.data[self.index][1]

        score = 0.0

        # Label scoring (70%)
        if action.label == correct:
            score += 0.7
        elif action.label in correct:
            score += 0.3

        # Response scoring (30%)
        if action.response and len(action.response) > 5:
            score += 0.3

        if score > 1.0:
            score = 1.0

        reward = Reward(score=score)

        self.index += 1
        done = self.index >= len(self.data)

        obs = None if done else Observation(email=self.data[self.index][0])

        return obs, reward, done, {}

    def state(self):
        return {"index": self.index}