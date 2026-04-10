from pydantic import BaseModel

class Observation(BaseModel):
    email: str

class Action(BaseModel):
    label: str      # spam / important / urgent
    response: str   # suggested reply

class Reward(BaseModel):
    score: float