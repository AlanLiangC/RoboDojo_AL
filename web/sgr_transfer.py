"""Web-only replay of the FastWAM transfer experiment with native observations."""

from collections import deque

from XPolicyLab.policy.SGR_WAM.model import Model


class Transfer(Model):
    """Keep the original 24-step chunks until the first failed lift."""

    def __init__(self, model_cfg):
        from XPolicyLab.policy.FastWAM.model import Model as FastWAM

        self.reference = None
        super().__init__(model_cfg)
        if self.fault != "none":
            raise ValueError("The FastWAM transfer experiment uses natural episodes only")
        self.reference = FastWAM(model_cfg["fastwam"])

    def reset(self):
        super().reset()
        self.chunks = {}
        if self.reference is not None:
            self.reference.reset()

    def _act(self, index, obs):
        if obs is None:
            raise RuntimeError("Call update_obs before requesting an action")
        if index not in self.agents:
            # The SGR adapter above resolves the sibling SGR_ROOT first.
            from sgr.transfer import FirstLift

            if not self.agents:
                self.episode += 1
            self.agents[index] = FirstLift(self.model, self.mode == "world")
            self.chunks[index] = deque()
        agent = self.agents[index]
        chunk = self.chunks[index]
        agent.observe(obs)
        if agent.event and agent.event["step"] == agent.step:
            if self.mode == "refresh" and agent.event["carry"] < 0.5:
                agent.event.update(decision="refresh", discarded=len(chunk))
                chunk.clear()
            self._record(index, dict(attempt=1, **agent.event))
        if agent.switched:
            chunk.clear()
        elif not chunk:
            self.reference.update_obs(obs)
            chunk.extend(self.reference.get_action())
        n = len(agent.sgr.decisions)
        action = agent.act(obs, None if agent.switched else chunk.popleft())
        if len(agent.sgr.decisions) > n:
            self._record(index, agent.sgr.decisions[-1])
        return [action]
