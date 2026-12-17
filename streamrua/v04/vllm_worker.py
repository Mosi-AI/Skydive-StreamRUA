"""GPU admission at the last step before vLLM 0.18 initializes its assigned device."""

from vllm.v1.worker.gpu_worker import Worker

from .contexts import attest
from .devices import confirm_worker_slot


class CheckedWorker(Worker):
    def init_device(self):
        uid = confirm_worker_slot(
            self.local_rank, self.parallel_config.tensor_parallel_size
        )
        attest(uid, self.local_rank)
        return super().init_device()
