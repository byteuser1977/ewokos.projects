"""vLLM-compatible serving subset for EwokOS on KUDA + the torch subset.

Promise surface: LLM / SamplingParams / RequestOutput offline inference
with paged KV blocks, continuous batching, prefix caching and parallel
sampling; GGUF / HF safetensors / npz model loading.  See
projects/vLLM/README.md for the full promise/deviation table.
"""

from .config import ModelConfig, CacheConfig, SchedulerConfig
from .sampling_params import SamplingParams
from .outputs import RequestOutput, CompletionOutput
from .engine.llm_engine import LLMEngine
from .model_executor.loader import load_model
from .model_executor.llama import LlamaModel
from .tokenizer import get_tokenizer

__version__ = "0.1.0+ewokos"


class LLM:
    """Offline inference entrypoint (vllm.LLM-compatible subset).

    model: path to a .gguf file, an HF directory (config.json +
    model.safetensors + tokenizer.json) or a .npz fixture with a
    config.json sidecar.  device: "cpu" or "kuda" ("cuda" aliases kuda).
    """

    def __init__(self, model, device="cpu", block_size=16, num_blocks=None,
                 mem_budget_mb=256, enable_prefix_caching=False,
                 max_num_seqs=8, max_num_batched_tokens=512, seed=None,
                 **kwargs):
        if kwargs:
            raise TypeError("unsupported LLM fields: %s"
                            % ", ".join(sorted(kwargs)))
        if device == "cuda":
            device = "kuda"
        cfg, weights = load_model(model, device)
        self.cfg = cfg
        self.model = LlamaModel(cfg, weights, device)
        self.tokenizer = get_tokenizer(model, cfg.arch)
        self.llm_engine = LLMEngine(
            self.model, self.tokenizer,
            CacheConfig(block_size=block_size, num_blocks=num_blocks,
                        mem_budget_mb=mem_budget_mb,
                        enable_prefix_caching=enable_prefix_caching),
            SchedulerConfig(max_num_seqs=max_num_seqs,
                            max_num_batched_tokens=max_num_batched_tokens))
        self._seed = seed

    def get_tokenizer(self):
        return self.tokenizer

    def _params(self, sampling_params):
        if sampling_params is None:
            sampling_params = SamplingParams()
        if self._seed is not None and sampling_params.seed is None:
            sampling_params.seed = self._seed
        return sampling_params

    def generate(self, prompts, sampling_params=None, use_tqdm=False):
        """prompts: str or list[str] (or token-id lists with
        prompt_token_ids).  Returns list[RequestOutput]."""
        params = self._params(sampling_params)
        if isinstance(prompts, str):
            prompts = [prompts]
        texts = []
        id_lists = []
        for p in prompts:
            if isinstance(p, str):
                texts.append(p)
                id_lists.append(self.tokenizer.encode(
                    p, add_bos=self.tokenizer.bos_id is not None))
            else:
                texts.append(None)
                id_lists.append(list(p))
        engine = self.llm_engine
        rids = []
        for i, ids in enumerate(id_lists):
            rid = "cmpl-%d" % engine._next_seq_id
            engine.add_request(rid, ids, params, prompt_text=texts[i])
            rids.append(rid)
        finals = {}
        while engine.has_unfinished_requests():
            for out in engine.step():
                finals[out.request_id] = out
        results = []
        for rid in rids:
            out = finals.get(rid)
            if out is None:
                out = engine._output(engine.requests[rid])
            results.append(out)
            del engine.requests[rid]
        return results

    def chat(self, messages, sampling_params=None, use_tqdm=False):
        """messages: list of {role, content} (or a list of conversations).
        Returns list[RequestOutput] with the assistant continuation."""
        if messages and isinstance(messages[0], dict):
            messages = [messages]
        prompts = [self.tokenizer.chat(m, add_generation_prompt=True)
                   for m in messages]
        return self.generate(prompts, sampling_params, use_tqdm)