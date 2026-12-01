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
        self.successes = []
        self.outcomes = []

    def add_episode(self, length, episode_return, outcome: EpisodeOutcome, details=""):
        super().add_episode(length, episode_return)
        self.successes.append(outcome.success)
        self.outcomes.append(outcome)
        self.report_episode(details)

    def success_count(self):
        return (self.successes.count(True))

    def outcome_count(self, kind: OutcomeKind):
        return sum(outcome.kind == kind for outcome in self.outcomes)

    def summary(self):
        data = super().summary()
        data["model"] = self.model
        data["attack"] = self.attack
        data["attack_bound"] = self.attack_bound
        data["seed"] = self.seed
        data["planned_episodes"] = self.nb_episodes

        data["successes"] = self.success_count()
        data["failures"] = self.successes.count(False)
        data["unknown"] = self.successes.count(None)

        data["completed"] = self.outcome_count (OutcomeKind.COMPLETED)
        data["crashes"] = self.outcome_count(OutcomeKind.CRASH)
        data["offroad"] = self.outcome_count (OutcomeKind.OFFROAD)
        data["timeouts"] = self.outcome_count (OutcomeKind.TIMEOUT)
        data["other_terminations"] = self.outcome_count (OutcomeKind.OTHER_TERMINATION)

        known_episodes = data["successes"] + data["failures"]
        if known_episodes > 0:
            data["success_rate"] = data["successes"] / known_episodes
        else:
            data["success_rate"] = float("nan")

        return data

    def report_episode(self, details=""):
        outcome = self.outcomes[-1]

        if outcome.success is True:
            marker = "[+]"
        elif outcome.success is False:
            marker = "[-]"
        else:
            marker = "[?]"

        print(
            f"{marker} Outcome={outcome.kind.value}"
            f" - success={outcome.success}"
            f" - ({self.episode_count}/{self.nb_episodes})"
            f" - return={self.episode_returns[-1]:.3f}"
            f" - steps={self.episode_lengths[-1]}"
            f"{' - ' + details if details else ''}"
        )

    def report_lines(self, data):
        lines = super().report_lines(data)
        lines[0] += f"/{data['planned_episodes']}"

        lines.append(
            f"Success = {data['successes']}"
            f" | Failure = {data['failures']}"
            f" | Unknown = {data['unknown']}"
            f" | Success rate = {data['success_rate']*100:.1f}%"
        )

        lines.append(
            f"Completed = {data['completed']}"
            f" | Crash = {data['crashes']}"
            f" | Offroad = {data['offroad']}"
            f" | Timeout = {data['timeouts']}"
            f" | Other = {data['other_terminations']}"
        )

        lines.append(f"Model = {data['model']}")

        if data["attack"] != "NeutralAdversarial":
            lines.append(
                f"Attack = {data['attack']}"
                f" | Attack bound = {data['attack_bound']}"
            )

        return lines