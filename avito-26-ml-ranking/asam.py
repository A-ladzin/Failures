import torch

class ASAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.5, eta=0.01, **kwargs):
        assert rho >= 0.0
        self.base_optimizer = base_optimizer(params, **kwargs)
        super().__init__(self.base_optimizer.param_groups, self.base_optimizer.defaults)
        self.param_groups = self.base_optimizer.param_groups
        self.state = self.base_optimizer.state          # share state for checkpointing
        self.rho, self.eta = rho, eta
        self._old_p = {}

    def _t(self, p):
        return p.abs() + self.eta                       # T_w = |w| + eta

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        if self._old_p:
            raise RuntimeError(
                "Previous ASAM perturbation has not been restored"
            )

        entries = []
        norms = []

        try:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue

                    # Calculate everything in FP32.
                    grad = p.grad.detach().float()
                    t = p.detach().abs().float().add(self.eta)

                    norm = torch.linalg.vector_norm(t * grad)

                    entries.append((p, t, grad))
                    norms.append(norm)

            if not norms:
                return False

            grad_norm = torch.linalg.vector_norm(torch.stack(norms))

            # Skip perturbation if gradients are zero or non-finite.
            if not torch.isfinite(grad_norm).item() or grad_norm.item() <= 0:
                return False

            scale = self.rho / grad_norm

            for p, t, grad in entries:
                self._old_p[p] = p.detach().clone()

                perturbation = t.square() * grad * scale
                p.add_(perturbation.to(dtype=p.dtype))

            return True

        finally:
            if zero_grad:
                self.zero_grad(set_to_none=True)


    @torch.no_grad()
    def restore(self):
        for p, old in self._old_p.items():
            p.copy_(old)

        self._old_p.clear()


    @torch.no_grad()
    def step(self, *args, **kwargs):
        self.restore()
        return self.base_optimizer.step(*args, **kwargs)