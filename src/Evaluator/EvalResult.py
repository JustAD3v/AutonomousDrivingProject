from Utils.Results import Results
from Evaluator.Outcomes import EpisodeOutcome, OutcomeKind

class EvalResult(Results):

    def __init__(self, nb_episodes, name="Evaluation", config=None, timer=None,
                 model=None, attack=None, attack_bound=0.0, seed=None):
        super().__init__(name=name, config=config, timer=timer)
        self.nb_episodes = nb_episodes
        self.model = model
        self.attack = attack
        self.attack_bound = attack_bound
        self.seed = seed
        self.outcomes = []

    def add_episode(self, length, episode_return, outcome: EpisodeOutcome, details=""):
        super().add_episode(length, episode_return)
        self.outcomes.append(outcome)
        self.report_episode(details)

    def success_count(self):
        return sum(outcome.success is True for outcome in self.outcomes)

    def crash_count(self):
        return sum(outcome.kind == OutcomeKind.CRASH for outcome in self.outcomes)

    def timeout_count(self):
        return sum(outcome.kind == OutcomeKind.TIMEOUT for outcome in self.outcomes)

    def offroad_count(self):
        return sum(outcome.kind == OutcomeKind.OFFROAD for outcome in self.outcomes)

    def completed_count(self):
        return sum(outcome.kind == OutcomeKind.COMPLETED for outcome in self.outcomes)

    def other_termination_count(self):
        return sum(outcome.kind == OutcomeKind.OTHER_TERMINATION for outcome in self.outcomes)

    def unknown_success_count(self):
        return sum(outcome.success is None for outcome in self.outcomes)

    def add_choices(self, choices):
        self.choices_summary = choices

    def summary(self):
        data = super().summary()
        data["model"] = self.model
        data["attack"] = self.attack
        data["attack_bound"] = self.attack_bound
        data["seed"] = self.seed
        data["planned_episodes"] = self.nb_episodes
        
        data["successes"] = self.success_count()
        data["crashes"] = self.crash_count()
        data["timeouts"] = self.timeout_count()
        data["offroad"] = self.offroad_count()
        data["completed"] = self.completed_count()
        data["other_terminations"] = self.other_termination_count()
        data["unknown_successes"] = self.unknown_success_count()

        data["success_rate"] = self.success_count()/self.episode_count if self.episode_count else float("nan")
        data["choices"] = self.choices_summary
        return data

    def report_episode(self, details=""):
        outcome = self.outcomes[-1]

        if outcome.success is True:
            marker = "[+]"
            message = "Episode ended with success !"
        elif outcome.success is False:
            marker = "[-]"
            message = "Driving failed :("
        else:
            marker = "[?]"
            message = "Success undetermined"

        print(f"{marker} {message} - ({self.episode_count}/{self.nb_episodes})"
            f" - outcome={outcome.kind.value}"
            f" - return={self.episode_returns[-1]:.3f}"
            f" - steps={self.episode_lengths[-1]}"
            f"{' - ' + details if details else ''}")

    def report_lines(self, data):
        lines = super().report_lines(data)
        lines[0] += f"/{data['planned_episodes']}"
        lines.append(f"Success = {data['successes']}"
                     f" | Success rate = {data['success_rate']*100:.1f}%")
        
        lines.append(f"Completed = {data['completed']}"
                 f" | Crash = {data['crashes']}"
                 f" | Timeout = {data['timeouts']}"
                 f" | Offroad = {data['offroad']}")

        lines.append(f"Other terminations = {data['other_terminations']}"
                 f" | Unknown success = {data['unknown_successes']}")
        
        lines.append(f"Model = {data['model']}")
        if data['attack'] != "NeutralAdversarial":
            lines.append(f"Attack = {data['attack']} | Attack bound = {data['attack_bound']}")
        lines.append(f"Action choices : {data['choices']}")
        return lines
