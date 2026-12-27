"""Engine — the offline SGLang entrypoint (sglang.Engine-compatible subset).

Single process, single engine thread (the torch subset and KUDA contexts
are not thread safe); the HTTP entrypoint serializes engine calls with a
lock.  The model forward, loaders, tokenizer, sampler and Sequence state
come from the vLLM subset (projects/vLLM); what SGLang adds lives here
and in mem_cache/managers: RadixAttention prefix reuse, the cache-aware
LPM scheduler and the dict-shaped generate result with meta_info.
"""

from vllm.config import CacheConfig, SchedulerConfig
from vllm.outputs import CompletionOutput
from vllm.sampling import sample
from vllm.engine.sequence import Sequence
from vllm.model_executor.loader import load_model
from vllm.model_executor.llama import LlamaModel
from vllm.tokenizer import get_tokenizer

from ..managers.scheduler import Scheduler
from ..mem_cache.radix_cache import RadixCache
from ..sampling_params import params_from_dict


class _Request:
    def __init__(self, request_id, prompt_text, prompt_ids, params):
        self.request_id = request_id
        self.prompt_text = prompt_text
        self.prompt_ids = list(prompt_ids)
        self.params = params
        self.seq = None


class Engine:
    """sglang.Engine(model_path=..., ...) — offline inference.

    model_path: a .gguf file, an HF directory (config.json +
    model.safetensors + tokenizer.json) or a .npz fixture with a
    config.json sidecar.  device: "cpu" or "kuda" ("cuda" aliases kuda).
    """

    def __init__(self, model_path, device="cpu", page_size=16,
                 num_pages=None, mem_budget_mb=256,
                 disable_radix_cache=False, schedule_policy="lpm",
                 max_running_requests=8, chunked_prefill_size=512,
                 random_seed=None, **kwargs):
        if kwargs:
            raise TypeError("unsupported Engine fields: %s"
                            % ", ".join(sorted(kwargs)))
        if device == "cuda":
            device = "kuda"
        cfg, weights = load_model(model_path, device)
        self.cfg = cfg
        self.model_path = model_path
        self.device = device
        self.model = LlamaModel(cfg, weights, device)
        self.tokenizer = get_tokenizer(model_path, cfg.arch)
        num_pages = CacheConfig(block_size=page_size, num_blocks=num_pages,
                                mem_budget_mb=mem_budget_mb) \
            .resolve_num_blocks(cfg)
        self.model.init_kv(num_pages, page_size)
        self.cache_capacity = num_pages * page_size
        self.cache = RadixCache(num_pages, page_size,
                                disable=disable_radix_cache)
        self.scheduler = Scheduler(
            self.cache,
            SchedulerConfig(max_num_seqs=max_running_requests,
                            max_num_batched_tokens=chunked_prefill_size),
            policy=schedule_policy)
        self.requests = {}
        self._next_seq_id = 0
        self._seed = random_seed

    def get_tokenizer(self):
        return self.tokenizer

    # -- request intake ------------------------------------------------------

    def add_request(self, request_id, prompt_ids, params, prompt_text=None):
        if request_id in self.requests:
            raise ValueError("duplicate request id %r" % request_id)
        if not prompt_ids:
            raise ValueError("empty prompt")
        if len(prompt_ids) > self.cfg.ctx_len:
            raise ValueError("prompt longer than model context")
        if len(prompt_ids) > self.cache_capacity:
            raise ValueError("prompt longer than the KV cache capacity "
                             "(%d tokens)" % self.cache_capacity)
        params = params_from_dict(params)
        if self._seed is not None and params.seed is None:
            params.seed = self._seed
        req = _Request(request_id, prompt_text, prompt_ids, params)
        self._next_seq_id += 1
        seq = Sequence(self._next_seq_id, request_id, prompt_ids, params)
        seq.locked_nodes = []       # RadixCache tree holds
        seq.cached_tokens = 0       # tokens skipped through cache hits
        req.seq = seq
        self.scheduler.add_sequence(seq)
        self.requests[request_id] = req
        return request_id

    def abort_request(self, request_id):
        req = self.requests.pop(request_id, None)
        if req is None:
            return
        if not req.seq.is_finished():
            self.scheduler.finish(req.seq, "abort")

    def has_unfinished_requests(self):
        return self.scheduler.has_unfinished()

    # -- one iteration -------------------------------------------------------

    def step(self):
        entries = self.scheduler.schedule()
        if not entries:
            if self.scheduler.has_unfinished():
                raise RuntimeError("scheduler stalled: requests pending "
                                   "but nothing schedulable")
            return []
        logits = self.model.execute(entries)
        touched = {}
        for i, e in enumerate(entries):
            seq = e.seq
            seq.num_computed_tokens += len(e.token_ids)
            self.cache.cache_unfinished_req(seq)
            if seq.num_computed_tokens < seq.prompt_len:
                continue            # chunked prefill still in flight
            tok = sample(logits.select(0, i), seq)
            seq.tokens.append(tok)
            touched[seq.request_id] = self.requests[seq.request_id]
            self._check_finish(seq)
        return [self._output(req) for req in touched.values()]

    def _check_finish(self, seq):
        p = seq.params
        out_ids = seq.output_ids
        reason = None
        tok = out_ids[-1]
        if self.tokenizer.eos_id is not None and tok == self.tokenizer.eos_id \
                and not p.ignore_eos:
            reason = "stop"
        elif len(out_ids) >= p.max_tokens:
            reason = "length"
        elif len(seq.tokens) >= self.cache_capacity:
            # the whole pool is this sequence's: cap instead of swapping
            reason = "length"
        elif p.stop:
            text = self.tokenizer.decode(out_ids)
            if any(s in text for s in p.stop if s):
                reason = "stop"
        if reason is not None:
            self.scheduler.finish(seq, reason)

    # -- result shaping --------------------------------------------------------

    def _completion(self, seq):
        """vLLM-shaped CompletionOutput (the OpenAI entrypoint reuses it)."""
        p = seq.params
        out_ids = seq.output_ids
        text = self.tokenizer.decode(out_ids)
        if seq.finish_reason == "stop" and p.stop:
            cut = len(text)
            for s in p.stop:
                idx = text.find(s) if s else -1
                if idx >= 0:
                    cut = min(cut, idx)
            text = text[:cut]
        if seq.finish_reason == "stop" and self.tokenizer.eos_id is not None \
                and out_ids and out_ids[-1] == self.tokenizer.eos_id:
            text = self.tokenizer.decode(out_ids[:-1])
        return CompletionOutput(seq.index, text, out_ids, seq.finish_reason)

    def _output(self, req):
        """Native /generate result: text + output_ids + meta_info."""
        seq = req.seq
        comp = self._completion(seq)
        reason = seq.finish_reason
        return {
            "text": comp.text,
            "output_ids": comp.token_ids,
            "meta_info": {
                "id": req.request_id,
                "finish_reason": {"type": reason} if reason else None,
                "prompt_tokens": len(req.prompt_ids),
                "completion_tokens": len(comp.token_ids),
                "cached_tokens": seq.cached_tokens,
            },
        }

    # -- offline convenience ---------------------------------------------------

    def generate(self, prompt=None, sampling_params=None, *, input_ids=None):
        """prompt: str or list[str]; input_ids: id list or list of id lists.
        Returns one result dict (single prompt) or a list of them."""
        single = True
        if input_ids is not None:
            if prompt is not None:
                raise ValueError("pass prompt or input_ids, not both")
            if input_ids and isinstance(input_ids[0], int):
                id_lists = [list(input_ids)]
            else:
                id_lists = [list(x) for x in input_ids]
                single = False
            texts = [None] * len(id_lists)
        else:
            if isinstance(prompt, str):
                prompts = [prompt]
            elif isinstance(prompt, (list, tuple)) and prompt:
                prompts = list(prompt)
                single = False
            else:
                raise ValueError("prompt must be a string or list of strings")
            texts = prompts
            id_lists = [self.tokenizer.encode(
                p, add_bos=self.tokenizer.bos_id is not None)
                for p in prompts]
        params = params_from_dict(sampling_params)
        rids = []
        for i, ids in enumerate(id_lists):
            rid = "gen-%d" % self._next_seq_id
            self.add_request(rid, ids, params, prompt_text=texts[i])
            rids.append(rid)
        finals = {}
        while self.has_unfinished_requests():
            for out in self.step():
                finals[out["meta_info"]["id"]] = out
        results = []
        for rid in rids:
            out = finals.get(rid)
            if out is None:
                out = self._output(self.requests[rid])
            results.append(out)
            del self.requests[rid]
        return results[0] if single else results

    def chat(self, messages, sampling_params=None):
        """messages: list of {role, content}; assistant continuation."""
        prompt = self.tokenizer.chat(messages, add_generation_prompt=True)
        return self.generate(prompt, sampling_params)

    # -- introspection ---------------------------------------------------------

    def flush_cache(self):
        return self.cache.flush()

    def get_server_info(self):
        return {
            "model_path": self.model_path,
            "device": self.device,
            "page_size": self.cache.page_size,
            "num_pages": self.cache.num_pages,
            "num_free_pages": self.cache.num_free(),
            "num_evictable_pages": self.cache.num_evictable(),
            "num_waiting_reqs": len(self.scheduler.waiting),
            "num_running_reqs": len(self.scheduler.running),
            "disable_radix_cache": self.cache.disable,
            "schedule_policy": self.scheduler.policy,
        }