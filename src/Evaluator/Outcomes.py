from dataclasses import dataclass
from enum import Enum
import gymnasium as gym


class OutcomeKind(str, Enum): #Describes the final outcome of an episode
    COMPLETED = "completed"
    CRASH = "crash"
    OFFROAD = "offroad"
    TIMEOUT = "timeout"
    OTHER_TERMINATION = "other_termination"


class TaskType(str, Enum): #What the agent is supposed to accomplish in order to be successful //// should distinction be does reaching goal give a reward?
    SURVIVAL = "survival" #highway,roundabout?, racetrack?, two-way, u-turn
    GOAL = "goal" #merge, parking, intersection, exit
    UNSPECIFIED = "unspecified" 


@dataclass(frozen=True) # Immutable
class EpisodeOutcome: #An object that stores the result
    kind: OutcomeKind
    success: bool | None
    terminated: bool
    truncated: bool
    goal_reached: bool = False


def default_task_type(env_name: str) -> TaskType: #Determines the task type based on the environment name
    if env_name.startswith(("highway-", "roundabout-", "racetrack-", "two-way", "u-turn")):
        return TaskType.SURVIVAL
    if env_name.startswith(("merge-", "intersection-", "parking-", "exit-")):
        return TaskType.GOAL
    return TaskType.UNSPECIFIED # for future maybe, custom envs? idk


class OutcomeClassifier: #Determines the final outcome and success of an episode
    def __init__(self, env_name: str):
        self.env_name = env_name
        self.task_type = default_task_type(env_name)

    @staticmethod
    def _vehicle(env: gym.Env): #Retrieves the controlled vehicle from the original environment
        return getattr(env.unwrapped, "vehicle", None)

    def is_goal_reached(self, env: gym.Env, info: dict) -> bool: #Checks whether the agent has reached its goal using the environment's own success indicators
        # Parking and exit
        reported = info.get("is_success")
        if reported is not None:
            return bool(reported)

        # Intersection
        if self.env_name.startswith("intersection-"):
            vehicle = self._vehicle(env)
            if vehicle is not None:
                return bool(env.unwrapped.has_arrived(vehicle))
        return False

    def classify(self, env: gym.Env, terminated: bool, truncated: bool, info: dict, goal_reached: bool = False) -> EpisodeOutcome:
        if not (terminated or truncated):
            raise ValueError("An episode cannot be classified before it finishes")

        vehicle = self._vehicle(env)

        crashed = (
            bool(info.get("crashed", False)) 
            or bool(getattr(vehicle, "crashed", False)) # fallback, maybe unneccesary, worthwhile for custom envs?
            )
        offroad = (
            not self.env_name.startswith("parking-")
            and vehicle is not None 
            and not bool(getattr(vehicle, "on_road", True)))
        
        goal_reached = bool(goal_reached or self.is_goal_reached(env, info))
        
        if (self.task_type is TaskType.GOAL 
            and self.env_name.startswith("merge-") 
            and terminated 
            and not crashed and not offroad):
            goal_reached = True

        if crashed:
            kind = OutcomeKind.CRASH
            success = False
        elif offroad:
            kind = OutcomeKind.OFFROAD
            success = False
        elif terminated and goal_reached:
            kind = OutcomeKind.COMPLETED
            success = True
        elif truncated:
            kind = OutcomeKind.TIMEOUT
            if goal_reached or self.task_type is TaskType.SURVIVAL:
                success = True
            elif self.task_type is TaskType.GOAL or info.get("is_success") is not None:
                success = False
            else:
                success = None
        else:
            kind = OutcomeKind.OTHER_TERMINATION
            if (self.task_type is not TaskType.UNSPECIFIED
                or info.get("is_success") is not None):
                success = False
            else:
                success = None

        return EpisodeOutcome(kind=kind, success=success,terminated=bool(terminated), truncated=bool(truncated), goal_reached=goal_reached)